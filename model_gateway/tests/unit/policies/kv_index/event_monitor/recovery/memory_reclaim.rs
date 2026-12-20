use std::{
    collections::{HashMap, VecDeque},
    iter,
    mem::size_of,
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use dashmap::DashMap;
use kv_index::{salt::namespace_seed, ChainIndexStats, ContentHash};
use parking_lot::Mutex;
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvEventBatch, KvSnapshotChunk,
};
use smg_worker::{
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    identity::basic::{ConnectionMode, Worker},
    kv_events::{
        apply::convert_kv_block,
        batch_facts, batch_rank,
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    test_support::{no_health_check, BasicWorkerBuilder, Script, ScriptedEngine},
    worker::{ProfileOptions, RuntimeType, WorkerLoadResponse, WorkerType},
};
use tokio::{
    sync::Notify,
    time::{timeout, Instant as VirtualInstant},
};
use tonic::{Status, Streaming};

use super::super::super::index_sink::{IndexSink, OpenRow, RowId};
use crate::policies::kv_index::index_backend::KvIndex;

const WAVE_BRANCHES: u32 = 6;
const BRANCH_LEN: u32 = 10;
const WAVE_RUNS: usize = 1 + WAVE_BRANCHES as usize;
const WAVE_BLOCKS: usize = 2 + (WAVE_BRANCHES * BRANCH_LEN) as usize;
const PARTITION_DURATION: Duration = Duration::from_secs(60);
const VIRTUAL_WAIT_LIMIT: Duration = Duration::from_secs(600);

fn kv_block(id: u32) -> KvBlock {
    KvBlock {
        block_hash: i64::from(id),
        token_ids: (0..4_u32).map(|offset| id * 16 + offset).collect(),
        block_size: 4,
        ..Default::default()
    }
}

fn content_hash(id: u32) -> ContentHash {
    convert_kv_block(&kv_block(id), namespace_seed(None, None)).content_hash
}

fn stored_event(parent: Option<u32>, ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: ids.iter().map(|&id| kv_block(id)).collect(),
            parent_block_hash: parent.map(i64::from),
            ..Default::default()
        })),
    }
}

fn removed_event(ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: ids.iter().map(|&id| i64::from(id)).collect(),
            ..Default::default()
        })),
    }
}

fn cleared_event() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    }
}

fn event_batch(sequence: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        events,
        ..Default::default()
    }
}

/// One root anchor run plus `WAVE_BRANCHES` child runs hanging off its non-root child table, so
/// each wave touches a single root shard regardless of hash-seed placement.
struct Wave {
    root: [u32; 2],
    branches: Vec<Vec<u32>>,
}

impl Wave {
    fn new(wave_id: u32) -> Self {
        let base = (wave_id + 1) * 1_000;
        let branches = (0..WAVE_BRANCHES)
            .map(|branch| {
                (0..BRANCH_LEN)
                    .map(|step| base + 10 + branch * 20 + step)
                    .collect()
            })
            .collect();
        Self {
            root: [base, base + 1],
            branches,
        }
    }

    fn first_half_stores(&self) -> Vec<KvCacheEvent> {
        let mut events = Vec::with_capacity(4);
        events.push(stored_event(None, &self.root));
        for branch in &self.branches[..3] {
            events.push(stored_event(Some(self.root[0]), branch));
        }
        events
    }

    fn second_half_stores(&self) -> Vec<KvCacheEvent> {
        self.branches[3..]
            .iter()
            .map(|branch| stored_event(Some(self.root[0]), branch))
            .collect()
    }

    fn all_block_ids(&self) -> Vec<u32> {
        let mut ids = Vec::with_capacity(WAVE_BLOCKS);
        ids.extend_from_slice(&self.root);
        for branch in &self.branches {
            ids.extend_from_slice(branch);
        }
        ids
    }

    fn branch_query(&self, branch: usize) -> Vec<ContentHash> {
        let mut hashes = Vec::with_capacity(1 + BRANCH_LEN as usize);
        hashes.push(content_hash(self.root[0]));
        hashes.extend(self.branches[branch].iter().map(|&id| content_hash(id)));
        hashes
    }

    fn snapshot_chunks(&self, through: u64, include_clear: bool) -> Vec<KvEventBatch> {
        let mut chunk0_events = Vec::new();
        if include_clear {
            chunk0_events.push(cleared_event());
        }
        chunk0_events.extend(self.first_half_stores());
        let chunk1_events = self.second_half_stores();
        [chunk0_events, chunk1_events]
            .into_iter()
            .enumerate()
            .map(|(index, events)| KvEventBatch {
                sequence_number: through - 1 + index as u64,
                events,
                snapshot: Some(KvSnapshotChunk {
                    index: u32::try_from(index).expect("chunk index fits u32"),
                    count: 2,
                    blocks: WAVE_BLOCKS as u64,
                    unknown_before: 0,
                }),
                ..Default::default()
            })
            .collect()
    }
}

fn chain_stats(index: &KvIndex) -> ChainIndexStats {
    index.chain_stats().expect("chain index reports stats")
}

fn live_words(stats: &ChainIndexStats, baseline_bytes: usize) -> usize {
    let live_bytes = stats
        .arena_bytes
        .checked_sub(stats.arena_free_bytes)
        .expect("free arena bytes cannot exceed allocated arena bytes");
    live_bytes
        .checked_sub(baseline_bytes)
        .expect("live arena bytes cannot fall below empty baseline")
        / size_of::<u64>()
}

fn stats_fields(stats: &ChainIndexStats) -> [usize; 22] {
    let ChainIndexStats {
        runs_allocated,
        runs_free,
        runs_live,
        blocks_live,
        arena_bytes,
        arena_free_bytes,
        arena_chunk_bytes,
        header_bytes,
        slab_bytes,
        engine_conflicts,
        cap_refusals,
        landing_mismatches,
        moved_hashes,
        splits_by_branch,
        splits_by_hole,
        splits_by_mid_run_store,
        splits_by_prefix_holders,
        runs_died,
        partial_entries,
        max_partials,
        child_entries,
        child_tombstones,
    } = *stats;
    [
        runs_allocated,
        runs_free,
        runs_live,
        blocks_live,
        arena_bytes,
        arena_free_bytes,
        arena_chunk_bytes,
        header_bytes,
        slab_bytes,
        engine_conflicts,
        cap_refusals,
        landing_mismatches,
        moved_hashes,
        splits_by_branch,
        splits_by_hole,
        splits_by_mid_run_store,
        splits_by_prefix_holders,
        runs_died,
        partial_entries,
        max_partials,
        child_entries,
        child_tombstones,
    ]
}

fn assert_stats_identical(before: &ChainIndexStats, after: &ChainIndexStats) {
    assert_eq!(
        stats_fields(before),
        stats_fields(after),
        "ChainIndexStats changed: before={before:?}, after={after:?}"
    );
}

fn open_row(worker_url: &str) -> (Arc<KvIndex>, Arc<IndexSink>, Arc<OpenRow>, RowId, u32) {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let row = sink
        .open(Arc::clone(&index), "m", worker_url, None, None)
        .expect("worker interned");
    let worker_id = index.worker_id(worker_url).expect("worker id present");
    let (feed, id) = row.into_feed();
    (index, sink, feed, id, worker_id)
}

fn admit(sink: &IndexSink, id: RowId, batch: &KvEventBatch) -> BatchOutcome {
    let rank = batch_rank(batch).expect("valid rank");
    sink.admit(id, rank, batch_facts(batch), batch)
}

fn assert_reclaimed(stats: &ChainIndexStats, baseline_bytes: usize, expected_arena_bytes: usize) {
    assert_eq!(stats.runs_live, 0, "all live runs must be reclaimed");
    assert_eq!(stats.blocks_live, 0, "all live blocks must be reclaimed");
    assert_eq!(
        live_words(stats, baseline_bytes),
        0,
        "all allocated arena words must return to free lists"
    );
    assert!(
        stats.arena_free_bytes > 0,
        "reclaimed arena words must sit in free lists"
    );
    assert_eq!(
        stats.arena_bytes, expected_arena_bytes,
        "arena_bytes must stay at steady state during reclamation"
    );
}

fn assert_steady_live(
    stats: &ChainIndexStats,
    baseline_bytes: usize,
    expected_live_words: usize,
    expected_arena_bytes: usize,
    expected_runs_allocated: usize,
) {
    assert_eq!(stats.runs_live, WAVE_RUNS);
    assert_eq!(stats.blocks_live, WAVE_BLOCKS);
    assert_eq!(live_words(stats, baseline_bytes), expected_live_words);
    assert_eq!(
        stats.arena_bytes, expected_arena_bytes,
        "subsequent equal-shape wave must reuse freed arena memory"
    );
    assert_eq!(
        stats.runs_allocated, expected_runs_allocated,
        "subsequent equal-shape wave must reuse freed run headers"
    );
}

/// Evictions delivered via gap replay reclaim runs and arena words, and equal-length replacement
/// waves reuse the freed arena without growing `arena_bytes`.
#[test]
fn gap_replay_evictions_reclaim_runs_and_reuse_arena_memory() {
    let (index, sink, _feed, id, worker_id) = open_row("grpc://reclaim-gap:9000");
    let baseline = chain_stats(&index).arena_bytes;

    let wave0 = Wave::new(0);
    assert_eq!(
        admit(&sink, id, &event_batch(1, wave0.first_half_stores())),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &event_batch(2, wave0.second_half_stores())),
        BatchOutcome::Applied
    );
    let initial = chain_stats(&index);
    let steady_arena_bytes = initial.arena_bytes;
    let steady_runs_allocated = initial.runs_allocated;
    let steady_live_words = live_words(&initial, baseline);
    assert_eq!(initial.runs_live, WAVE_RUNS);
    assert_eq!(initial.blocks_live, WAVE_BLOCKS);
    assert!(steady_live_words > 0);

    for cycle in 1_u32..=2 {
        let prev = Wave::new(cycle - 1);
        let next = Wave::new(cycle);
        let gap_seq = u64::from(cycle) * 3;

        let post_gap_batch = event_batch(gap_seq + 1, next.first_half_stores());
        assert_eq!(
            admit(&sink, id, &post_gap_batch),
            BatchOutcome::Gap {
                expected: gap_seq,
                received: gap_seq + 1,
            }
        );
        assert_eq!(
            sink.cursor(id, 0),
            Some(KvCursor {
                applied: gap_seq - 1,
                replay_pending: true,
                degraded: false,
            })
        );

        sink.reconnected(id);
        let replay_evict = event_batch(gap_seq, vec![removed_event(&prev.all_block_ids())]);
        assert_eq!(admit(&sink, id, &replay_evict), BatchOutcome::Applied);

        let reclaimed = chain_stats(&index);
        assert_reclaimed(&reclaimed, baseline, steady_arena_bytes);
        assert!(index
            .find_matches(&prev.branch_query(0), false)
            .scores
            .is_empty());

        assert_eq!(admit(&sink, id, &post_gap_batch), BatchOutcome::Applied);
        assert_eq!(
            admit(
                &sink,
                id,
                &event_batch(gap_seq + 2, next.second_half_stores()),
            ),
            BatchOutcome::Applied
        );

        let live = chain_stats(&index);
        assert_steady_live(
            &live,
            baseline,
            steady_live_words,
            steady_arena_bytes,
            steady_runs_allocated,
        );
        assert_eq!(
            index
                .find_matches(&next.branch_query(0), false)
                .scores
                .get(&worker_id),
            Some(&(1 + BRANCH_LEN))
        );
    }
}

/// Replaying duplicate store and eviction batches at already-applied sequences leaves every
/// `ChainIndexStats` counter strictly identical.
#[test]
fn duplicate_batches_leave_arena_and_run_counts_unchanged() {
    let (index, sink, _feed, id, _worker_id) = open_row("grpc://reclaim-dup:9000");
    let baseline = chain_stats(&index).arena_bytes;
    let wave = Wave::new(0);

    // Sequences start at 10 so replayed batches stay above the low-sequence restart heuristic.
    let b10 = event_batch(10, wave.first_half_stores());
    let b11 = event_batch(11, wave.second_half_stores());
    let b12 = event_batch(12, vec![removed_event(&wave.branches[5])]);
    let b13 = event_batch(13, vec![removed_event(&wave.branches[4])]);

    for batch in [&b10, &b11, &b12, &b13] {
        assert_eq!(admit(&sink, id, batch), BatchOutcome::Applied);
    }

    let before = chain_stats(&index);
    assert_eq!(before.runs_live, WAVE_RUNS - 2);
    assert_eq!(before.blocks_live, WAVE_BLOCKS - 2 * BRANCH_LEN as usize);
    assert_eq!(before.child_tombstones, 2);
    assert!(before.arena_free_bytes > 0);
    assert!(live_words(&before, baseline) > 0);

    let duplicates = [&b10, &b11, &b12, &b13];
    for round in 0..50 {
        assert_eq!(
            admit(&sink, id, duplicates[round % duplicates.len()]),
            BatchOutcome::Skipped
        );
    }

    let after = chain_stats(&index);
    assert_eq!(live_words(&after, baseline), live_words(&before, baseline));
    assert_stats_identical(&before, &after);
    assert_eq!(
        sink.cursor(id, 0),
        Some(KvCursor {
            applied: 13,
            replay_pending: false,
            degraded: false,
        })
    );
}

/// Repeated `OutOfRange` resyncs and multi-chunk replacement snapshots reclaim pre-resync runs and
/// arena words, keeping `arena_bytes` constant across restart cycles.
#[test]
fn snapshot_resync_reclaims_pre_resync_memory_across_repeated_restarts() {
    let (index, sink, _feed, id, worker_id) = open_row("grpc://reclaim-snapshot:9000");
    let baseline = chain_stats(&index).arena_bytes;

    let wave0 = Wave::new(0);
    assert_eq!(
        admit(&sink, id, &event_batch(1, wave0.first_half_stores())),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &event_batch(2, wave0.second_half_stores())),
        BatchOutcome::Applied
    );
    let initial = chain_stats(&index);
    let steady_arena_bytes = initial.arena_bytes;
    let steady_runs_allocated = initial.runs_allocated;
    let steady_live_words = live_words(&initial, baseline);

    for cycle in 1_u32..=4 {
        let prev = Wave::new(cycle - 1);
        let next = Wave::new(cycle);
        let through = u64::from(cycle) * 10;

        // Cycle 2 delivers a replacement snapshot directly over live state without a prior clear.
        let chunks = if cycle == 2 {
            sink.reconnected(id);
            assert_eq!(chain_stats(&index).runs_live, WAVE_RUNS);
            next.snapshot_chunks(through, false)
        } else {
            sink.resync(id, None, ResyncReason::OutOfRange);
            let cleared = chain_stats(&index);
            assert_reclaimed(&cleared, baseline, steady_arena_bytes);
            assert!(index
                .find_matches(&prev.branch_query(0), false)
                .scores
                .is_empty());
            sink.reconnected(id);
            next.snapshot_chunks(through, true)
        };

        for chunk in &chunks {
            assert_eq!(admit(&sink, id, chunk), BatchOutcome::Applied);
        }

        let live = chain_stats(&index);
        assert_steady_live(
            &live,
            baseline,
            steady_live_words,
            steady_arena_bytes,
            steady_runs_allocated,
        );
        assert!(index
            .find_matches(&prev.branch_query(0), false)
            .scores
            .is_empty());
        assert_eq!(
            index
                .find_matches(&next.branch_query(0), false)
                .scores
                .get(&worker_id),
            Some(&(1 + BRANCH_LEN))
        );
        assert_eq!(
            sink.cursor(id, 0),
            Some(KvCursor {
                applied: through,
                replay_pending: false,
                degraded: false,
            })
        );
    }
}

type AppliedSample = (u64, ChainIndexStats, VirtualInstant);
type ResyncSample = (ResyncReason, ChainIndexStats, VirtualInstant);

struct RecordingRow {
    inner: Arc<OpenRow>,
    index: Arc<KvIndex>,
    applied: Arc<Mutex<Vec<AppliedSample>>>,
    resyncs: Arc<Mutex<Vec<ResyncSample>>>,
    updated: Arc<Notify>,
}

impl KvEventSink for RecordingRow {
    type Batch = KvEventBatch;
    type Id = RowId;

    fn admit(&self, id: RowId, rank: u16, facts: BatchFacts, batch: &KvEventBatch) -> BatchOutcome {
        let outcome = self.inner.admit(id, rank, facts, batch);
        if outcome == BatchOutcome::Applied {
            self.applied.lock().push((
                facts.sequence,
                chain_stats(&self.index),
                VirtualInstant::now(),
            ));
        }
        self.updated.notify_waiters();
        outcome
    }

    fn reconnected(&self, id: RowId) {
        self.inner.reconnected(id);
        self.updated.notify_waiters();
    }

    fn resync(&self, id: RowId, rank: Option<u16>, reason: ResyncReason) {
        self.inner.resync(id, rank, reason);
        self.resyncs
            .lock()
            .push((reason, chain_stats(&self.index), VirtualInstant::now()));
        self.updated.notify_waiters();
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        self.inner.cursor(id, rank)
    }

    fn removed(&self, id: RowId) {
        self.inner.removed(id);
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.inner.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.inner.set_block_size(model, size);
    }
}

struct RecordingHost {
    index: Arc<KvIndex>,
    sink: Arc<IndexSink>,
    row_id: Mutex<Option<RowId>>,
    applied: Arc<Mutex<Vec<AppliedSample>>>,
    resyncs: Arc<Mutex<Vec<ResyncSample>>>,
    updated: Arc<Notify>,
}

impl RecordingHost {
    fn new() -> Self {
        Self {
            index: Arc::new(KvIndex::chain()),
            sink: Arc::new(IndexSink::new(Arc::new(DashMap::new()))),
            row_id: Mutex::new(None),
            applied: Arc::new(Mutex::new(Vec::new())),
            resyncs: Arc::new(Mutex::new(Vec::new())),
            updated: Arc::new(Notify::new()),
        }
    }

    fn cursor(&self, rank: u16) -> Option<KvCursor> {
        self.sink.cursor((*self.row_id.lock())?, rank)
    }

    fn sample_at(&self, seq: u64) -> (ChainIndexStats, VirtualInstant) {
        self.applied
            .lock()
            .iter()
            .find(|(recorded, _, _)| *recorded == seq)
            .map(|(_, stats, at)| (*stats, *at))
            .unwrap_or_else(|| panic!("no recorded stats for sequence {seq}"))
    }

    async fn wait_for(&self, what: &str, mut condition: impl FnMut(&Self) -> bool) {
        timeout(VIRTUAL_WAIT_LIMIT, async {
            loop {
                let notified = self.updated.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if condition(self) {
                    return;
                }
                notified.await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
    }
}

impl KvEventHost for RecordingHost {
    type Sink = RecordingRow;
    type Ticket = Arc<KvIndex>;

    fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) -> Arc<KvIndex> {
        Arc::clone(&self.index)
    }

    fn open(
        &self,
        ticket: Arc<KvIndex>,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<RecordingRow>> {
        let row = self
            .sink
            .open(ticket, model, worker.url(), worker.dp_rank(), None)
            .ok()?;
        let (inner, id) = row.into_feed();
        *self.row_id.lock() = Some(id);
        self.updated.notify_waiters();
        let feed = Arc::new(RecordingRow {
            inner,
            index: Arc::clone(&self.index),
            applied: Arc::clone(&self.applied),
            resyncs: Arc::clone(&self.resyncs),
            updated: Arc::clone(&self.updated),
        });
        Some((feed, id))
    }
}

#[derive(Debug)]
enum EngineStep {
    Serve(Script),
    Partition {
        duration: Duration,
        started_at: Option<VirtualInstant>,
        refusals: usize,
        expired_message: &'static str,
    },
}

impl EngineStep {
    fn partition(duration: Duration, expired_message: &'static str) -> Self {
        Self::Partition {
            duration,
            started_at: None,
            refusals: 0,
            expired_message,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PartitionRecord {
    refusals: usize,
    elapsed: Duration,
}

#[derive(Debug)]
struct PartitionState {
    steps: VecDeque<EngineStep>,
    cursors: Vec<u64>,
    partitions: Vec<PartitionRecord>,
}

#[derive(Clone, Debug)]
struct PartitionEngine(Arc<Mutex<PartitionState>>);

impl PartitionEngine {
    fn new(steps: Vec<EngineStep>) -> Self {
        Self(Arc::new(Mutex::new(PartitionState {
            steps: steps.into(),
            cursors: Vec::new(),
            partitions: Vec::new(),
        })))
    }

    fn worker(&self, url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .build(),
        )
    }

    fn cursors(&self) -> Vec<u64> {
        self.0.lock().cursors.clone()
    }

    fn partitions(&self) -> Vec<PartitionRecord> {
        self.0.lock().partitions.clone()
    }

    fn next_action(&self, start_seq: u64) -> Result<Script, Status> {
        let mut state = self.0.lock();
        state.cursors.push(start_seq);
        let now = VirtualInstant::now();
        match state.steps.pop_front() {
            Some(EngineStep::Serve(script)) => Ok(script),
            Some(EngineStep::Partition {
                duration,
                started_at,
                mut refusals,
                expired_message,
            }) => {
                let start = started_at.unwrap_or(now);
                let elapsed = now.saturating_duration_since(start);
                if elapsed < duration {
                    refusals += 1;
                    state.steps.push_front(EngineStep::Partition {
                        duration,
                        started_at: Some(start),
                        refusals,
                        expired_message,
                    });
                    Err(Status::unavailable("partition"))
                } else {
                    state.partitions.push(PartitionRecord { refusals, elapsed });
                    Err(Status::out_of_range(expired_message))
                }
            }
            None => Err(Status::internal("unexpected subscribe after script end")),
        }
    }
}

#[async_trait]
impl EngineConnection for PartitionEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        let script = self.next_action(start_seq)?;
        ScriptedEngine::new(script)
            .subscribe_kv_events(start_seq)
            .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        Err(Status::unimplemented("unused"))
    }
}

#[async_trait]
impl EngineConnector for PartitionEngine {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// Across a transport drop with replay eviction and two 60 s virtual-clock partitions ending in
/// `OutOfRange` replacement snapshots, `KvEventCollector` reclaims runs and keeps `arena_bytes`
/// bounded at steady state.
#[tokio::test(start_paused = true)]
async fn transport_reset_and_partition_resync_reclaim_memory_without_leaking() {
    let wave0 = Wave::new(0);
    let wave1 = Wave::new(1);
    let wave2 = Wave::new(2);
    let wave3 = Wave::new(3);

    let snap1 = wave2.snapshot_chunks(21, true);
    let snap2 = wave3.snapshot_chunks(31, true);

    let engine = PartitionEngine::new(vec![
        EngineStep::Serve(Script::Stream(vec![
            Ok(event_batch(1, wave0.first_half_stores())),
            Ok(event_batch(2, wave0.second_half_stores())),
            Err(Status::unavailable("transport reset")),
        ])),
        EngineStep::Serve(Script::Stream(vec![
            Ok(event_batch(3, vec![removed_event(&wave0.all_block_ids())])),
            Ok(event_batch(4, wave1.first_half_stores())),
            Ok(event_batch(5, wave1.second_half_stores())),
            Err(Status::unavailable("partition began")),
        ])),
        EngineStep::partition(PARTITION_DURATION, "replay cursor expired"),
        EngineStep::Serve(Script::Stream(vec![
            Ok(snap1[0].clone()),
            Ok(snap1[1].clone()),
            Err(Status::unavailable("second partition began")),
        ])),
        EngineStep::partition(PARTITION_DURATION, "second replay cursor expired"),
        EngineStep::Serve(Script::StreamOpen(vec![
            Ok(snap2[0].clone()),
            Ok(snap2[1].clone()),
        ])),
    ]);
    let worker_url = "grpc://reclaim-partition:9000";
    let worker = engine.worker(worker_url);

    let host = Arc::new(RecordingHost::new());
    let baseline = chain_stats(&host.index).arena_bytes;
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("second replacement snapshot at seq 31", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 31)
    })
    .await;

    let (stats_seq2, at_seq2) = host.sample_at(2);
    let steady_arena_bytes = stats_seq2.arena_bytes;
    let steady_runs_allocated = stats_seq2.runs_allocated;
    let steady_live_words = live_words(&stats_seq2, baseline);
    assert_eq!(stats_seq2.runs_live, WAVE_RUNS);
    assert_eq!(stats_seq2.blocks_live, WAVE_BLOCKS);
    assert!(steady_live_words > 0);

    let (stats_seq3, at_seq3) = host.sample_at(3);
    assert!(
        at_seq3.duration_since(at_seq2) > Duration::ZERO,
        "transport drop must back off on virtual time before replay"
    );
    assert_reclaimed(&stats_seq3, baseline, steady_arena_bytes);

    let (stats_seq5, at_seq5) = host.sample_at(5);
    assert_steady_live(
        &stats_seq5,
        baseline,
        steady_live_words,
        steady_arena_bytes,
        steady_runs_allocated,
    );

    let resyncs = host.resyncs.lock().clone();
    let reasons: Vec<ResyncReason> = resyncs.iter().map(|(reason, _, _)| *reason).collect();
    assert_eq!(
        reasons,
        [
            ResyncReason::OutOfRange,
            ResyncReason::Snapshot,
            ResyncReason::OutOfRange,
            ResyncReason::Snapshot,
        ]
    );

    assert!(
        resyncs[0].2.duration_since(at_seq5) >= PARTITION_DURATION,
        "first partition must span at least 60 s of virtual time"
    );
    assert_reclaimed(&resyncs[0].1, baseline, steady_arena_bytes);

    let (stats_seq21, at_seq21) = host.sample_at(21);
    assert_steady_live(
        &stats_seq21,
        baseline,
        steady_live_words,
        steady_arena_bytes,
        steady_runs_allocated,
    );

    assert!(
        resyncs[2].2.duration_since(at_seq21) >= PARTITION_DURATION,
        "second partition must span at least 60 s of virtual time"
    );
    assert_reclaimed(&resyncs[2].1, baseline, steady_arena_bytes);

    let final_stats = chain_stats(&host.index);
    assert_steady_live(
        &final_stats,
        baseline,
        steady_live_words,
        steady_arena_bytes,
        steady_runs_allocated,
    );

    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    for stale in [&wave0, &wave1, &wave2] {
        assert!(host
            .index
            .find_matches(&stale.branch_query(0), false)
            .scores
            .is_empty());
    }
    assert_eq!(
        host.index
            .find_matches(&wave3.branch_query(0), false)
            .scores
            .get(&worker_id),
        Some(&(1 + BRANCH_LEN))
    );

    let partitions = engine.partitions();
    assert_eq!(partitions.len(), 2);
    for (index, partition) in partitions.iter().enumerate() {
        assert!(
            partition.refusals >= 1,
            "partition {index} must refuse at least one subscribe attempt"
        );
        assert!(
            partition.elapsed >= PARTITION_DURATION,
            "partition {index} must span at least 60 s of virtual time, got {:?}",
            partition.elapsed
        );
    }

    let mut expected_cursors = vec![0, 2];
    expected_cursors.extend(iter::repeat_n(5, partitions[0].refusals + 1));
    expected_cursors.push(0);
    expected_cursors.extend(iter::repeat_n(21, partitions[1].refusals + 1));
    expected_cursors.push(0);
    assert_eq!(engine.cursors(), expected_cursors);

    collector.on_worker_removed(worker_url).await;
    let removed_stats = chain_stats(&host.index);
    assert_reclaimed(&removed_stats, baseline, steady_arena_bytes);
}
