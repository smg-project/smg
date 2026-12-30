use std::{collections::BTreeMap, sync::Arc, time::Duration};

use dashmap::DashMap;
use kv_index::{salt::namespace_seed, ContentHash, ReferenceIndexer, SequenceHash, StoredBlock};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use parking_lot::Mutex;
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvEventBatch, KvSnapshotChunk,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        apply::convert_kv_block,
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    test_support::{Script, ScriptedEngine},
};
use tokio::{
    sync::Notify,
    time::{timeout, Instant as VirtualInstant},
};
use tonic::Status;

use super::{series_value, IndexSink, KvIndex, OpenRow, RowId};

const VIRTUAL_WAIT_LIMIT: Duration = Duration::from_secs(30);

pub(super) fn kv_block(id: u32) -> KvBlock {
    KvBlock {
        block_hash: i64::from(id),
        token_ids: (0..4_u32).map(|offset| id * 16 + offset).collect(),
        block_size: 4,
        ..Default::default()
    }
}

pub(super) fn content_hash(id: u32) -> ContentHash {
    convert_kv_block(&kv_block(id), namespace_seed(None, None)).content_hash
}

pub(super) fn stored_event(parent: Option<u32>, ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: ids.iter().map(|&id| kv_block(id)).collect(),
            parent_block_hash: parent.map(i64::from),
            ..Default::default()
        })),
    }
}

pub(super) fn removed_event(ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: ids.iter().map(|&id| i64::from(id)).collect(),
            ..Default::default()
        })),
    }
}

pub(super) fn cleared_event() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    }
}

pub(super) fn event_batch(sequence: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        events,
        ..Default::default()
    }
}

pub(super) async fn wait_for(
    updated: &Notify,
    limit: Duration,
    what: &str,
    mut condition: impl FnMut() -> bool,
) {
    timeout(limit, async {
        loop {
            let notified = updated.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if condition() {
                return;
            }
            notified.await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

pub(super) fn snapshot_chunks(
    through: u64,
    stores_per_chunk: &[Vec<KvCacheEvent>],
    blocks: u64,
    unknown_before: u64,
) -> Vec<KvEventBatch> {
    let count = u32::try_from(stores_per_chunk.len()).expect("chunk count fits u32");
    stores_per_chunk
        .iter()
        .enumerate()
        .map(|(index, stores)| {
            let chunk_index = u32::try_from(index).expect("chunk index fits u32");
            let mut events = Vec::new();
            if chunk_index == 0 {
                events.push(cleared_event());
            }
            events.extend(stores.iter().cloned());
            KvEventBatch {
                sequence_number: through + 1 - u64::from(count) + u64::from(chunk_index),
                events,
                snapshot: Some(KvSnapshotChunk {
                    index: chunk_index,
                    count,
                    blocks,
                    unknown_before,
                }),
                ..Default::default()
            }
        })
        .collect()
}

pub(super) fn apply_to_reference(
    reference: &mut ReferenceIndexer,
    worker: u32,
    batch: &KvEventBatch,
) {
    let seed = namespace_seed(None, None);
    for event in &batch.events {
        match event.data.as_ref().expect("event carries payload") {
            kv_cache_event::Data::Stored(stored) => {
                let blocks: Vec<StoredBlock> = stored
                    .blocks
                    .iter()
                    .map(|block| convert_kv_block(block, seed))
                    .collect();
                let parent = stored.parent_block_hash.map(SequenceHash::from);
                reference
                    .apply_stored(worker, &blocks, parent)
                    .expect("test store chains have valid parents");
            }
            kv_cache_event::Data::Removed(removed) => {
                let hashes: Vec<SequenceHash> = removed
                    .block_hashes
                    .iter()
                    .map(|&hash| SequenceHash::from(hash))
                    .collect();
                reference.apply_removed(worker, &hashes);
            }
            kv_cache_event::Data::Cleared(_) => reference.apply_cleared(worker),
        }
    }
}

pub(super) fn assert_matches_reference(
    index: &KvIndex,
    reference: &ReferenceIndexer,
    worker: u32,
    queries: &[Vec<ContentHash>],
) {
    assert_eq!(index.debug_blocks(), reference.blocks(), "index blocks");
    assert_eq!(
        index.worker_block_count(worker),
        reference.worker_block_count(worker),
        "worker block count"
    );
    for query in queries {
        let got: BTreeMap<u32, u32> = index
            .find_matches(query, false)
            .scores
            .into_iter()
            .collect();
        let want: BTreeMap<u32, u32> = reference
            .find_matches(query)
            .into_iter()
            .filter(|(_, score)| *score > 0)
            .collect();
        assert_eq!(got, want, "find_matches scores for {query:?}");
    }
}

#[derive(Clone, Copy)]
struct AppliedRecord {
    sequence: u64,
    blocks: usize,
    cursor: Option<u64>,
    gauge: Option<f64>,
    at: VirtualInstant,
}

pub(super) type ResyncRecord = (ResyncReason, usize, Option<KvCursor>, Option<f64>);
pub(super) type ResyncSnapshot = (ResyncReason, usize, usize, Option<KvCursor>, Option<f64>);

pub(super) struct NotifyingRow {
    inner: OpenRow,
    index: Arc<KvIndex>,
    handle: Arc<PrometheusHandle>,
    worker_label: String,
    applied: Arc<Mutex<Vec<AppliedRecord>>>,
    resyncs: Arc<Mutex<Vec<ResyncSnapshot>>>,
    updated: Arc<Notify>,
}

impl NotifyingRow {
    fn blocks_gauge(&self) -> Option<f64> {
        series_value(&self.handle, "smg_kv_index_blocks", &[&self.worker_label])
    }
}

impl KvEventSink for NotifyingRow {
    type Batch = KvEventBatch;
    type Id = RowId;

    fn admit(&self, id: RowId, rank: u16, facts: BatchFacts, batch: &KvEventBatch) -> BatchOutcome {
        let outcome = self.inner.admit(id, rank, facts, batch);
        if outcome == BatchOutcome::Applied {
            self.applied.lock().push(AppliedRecord {
                sequence: facts.sequence,
                blocks: self.index.current_size(),
                cursor: self.inner.cursor(id, 0).map(|cursor| cursor.applied),
                gauge: self.blocks_gauge(),
                at: VirtualInstant::now(),
            });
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
        let runs_live = self
            .index
            .chain_stats()
            .expect("chain index stats")
            .runs_live;
        self.resyncs.lock().push((
            reason,
            self.index.current_size(),
            runs_live,
            self.inner.cursor(id, 0),
            self.blocks_gauge(),
        ));
        self.updated.notify_waiters();
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        self.inner.cursor(id, rank)
    }

    fn removed(&self, id: RowId) {
        self.inner.removed(id);
        self.updated.notify_waiters();
    }

    fn removed_count(&self, id: RowId) -> usize {
        let count = self.inner.removed_count(id);
        self.updated.notify_waiters();
        count
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.inner.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.inner.set_block_size(model, size);
    }
}

pub(super) struct TestHost {
    index: Arc<KvIndex>,
    sink: Arc<IndexSink>,
    handle: Arc<PrometheusHandle>,
    worker_label: String,
    row_id: Mutex<Option<RowId>>,
    applied: Arc<Mutex<Vec<AppliedRecord>>>,
    resyncs: Arc<Mutex<Vec<ResyncSnapshot>>>,
    updated: Arc<Notify>,
}

impl TestHost {
    pub(super) fn new(handle: Arc<PrometheusHandle>, worker_label: String) -> Self {
        Self {
            index: Arc::new(KvIndex::chain()),
            sink: Arc::new(IndexSink::new(Arc::new(DashMap::new()))),
            handle,
            worker_label,
            row_id: Mutex::new(None),
            applied: Arc::new(Mutex::new(Vec::new())),
            resyncs: Arc::new(Mutex::new(Vec::new())),
            updated: Arc::new(Notify::new()),
        }
    }

    pub(super) fn index(&self) -> &KvIndex {
        &self.index
    }

    fn row_id(&self) -> Option<RowId> {
        *self.row_id.lock()
    }

    pub(super) fn cursor(&self, rank: u16) -> Option<KvCursor> {
        self.sink.cursor(self.row_id()?, rank)
    }

    pub(super) fn degraded_ranks(&self) -> usize {
        let id = self.row_id().expect("row opened");
        self.sink
            .row(id)
            .expect("row active")
            .state
            .lock()
            .degraded_ranks()
    }

    pub(super) fn is_rank_degraded(&self, rank: i32) -> bool {
        let id = self.row_id().expect("row opened");
        self.sink
            .row(id)
            .expect("row active")
            .state
            .lock()
            .ranks
            .get(&rank)
            .is_some_and(|cursor| cursor.is_degraded())
    }

    pub(super) fn applied_at(&self, seq: u64) -> (usize, Option<u64>, Option<f64>) {
        let record = self.applied_record(seq);
        (record.blocks, record.cursor, record.gauge)
    }

    pub(super) fn applied_instant(&self, seq: u64) -> VirtualInstant {
        self.applied_record(seq).at
    }

    fn applied_record(&self, seq: u64) -> AppliedRecord {
        self.applied
            .lock()
            .iter()
            .copied()
            .find(|record| record.sequence == seq)
            .unwrap_or_else(|| panic!("no applied record for sequence {seq}"))
    }

    pub(super) fn resyncs(&self) -> Vec<ResyncRecord> {
        self.resyncs
            .lock()
            .iter()
            .map(|&(reason, blocks, _, cursor, gauge)| (reason, blocks, cursor, gauge))
            .collect()
    }

    pub(super) fn resync_snapshots(&self) -> Vec<ResyncSnapshot> {
        self.resyncs.lock().clone()
    }

    pub(super) async fn wait_for(&self, what: &str, condition: impl FnMut(&Self) -> bool) {
        self.wait_for_within(VIRTUAL_WAIT_LIMIT, what, condition)
            .await;
    }

    pub(super) async fn wait_for_within(
        &self,
        limit: Duration,
        what: &str,
        mut condition: impl FnMut(&Self) -> bool,
    ) {
        wait_for(&self.updated, limit, what, || condition(self)).await;
    }
}

impl KvEventHost for TestHost {
    type Sink = NotifyingRow;
    type Ticket = Arc<KvIndex>;

    fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) -> Arc<KvIndex> {
        Arc::clone(&self.index)
    }

    fn open(
        &self,
        ticket: Arc<KvIndex>,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<NotifyingRow>> {
        let row = self
            .sink
            .open(ticket, model, worker.url(), worker.dp_rank(), None)
            .ok()?;
        let id = row.id;
        *self.row_id.lock() = Some(id);
        self.updated.notify_waiters();
        let feed = Arc::new(NotifyingRow {
            inner: row,
            index: Arc::clone(&self.index),
            handle: Arc::clone(&self.handle),
            worker_label: self.worker_label.clone(),
            applied: Arc::clone(&self.applied),
            resyncs: Arc::clone(&self.resyncs),
            updated: Arc::clone(&self.updated),
        });
        Some((feed, id))
    }
}

pub(super) fn replay_batches() -> [KvEventBatch; 6] {
    [
        event_batch(
            1,
            vec![
                stored_event(None, &[1, 2, 3]),
                stored_event(None, &[10, 11]),
            ],
        ),
        event_batch(2, vec![stored_event(Some(3), &[4])]),
        event_batch(3, vec![removed_event(&[4])]),
        event_batch(4, vec![removed_event(&[3, 11])]),
        event_batch(5, vec![stored_event(Some(2), &[5, 6])]),
        event_batch(6, vec![stored_event(Some(10), &[12])]),
    ]
}

pub(super) fn assert_replay_recovered(
    host: &TestHost,
    worker_url: &str,
    batches: &[KvEventBatch; 6],
) {
    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in batches {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let evicted_chain_a = vec![
        content_hash(1),
        content_hash(2),
        content_hash(3),
        content_hash(4),
    ];
    let evicted_chain_b = vec![content_hash(10), content_hash(11)];
    let live_chain_a = vec![
        content_hash(1),
        content_hash(2),
        content_hash(5),
        content_hash(6),
    ];
    let live_chain_b = vec![content_hash(10), content_hash(12)];
    let unstored = vec![content_hash(99)];

    assert_eq!(
        reference.find_matches(&evicted_chain_a).get(&worker_id),
        Some(&2)
    );
    assert_eq!(
        reference.find_matches(&evicted_chain_b).get(&worker_id),
        Some(&1)
    );
    assert_eq!(
        reference.find_matches(&live_chain_a).get(&worker_id),
        Some(&4)
    );
    assert_eq!(
        reference.find_matches(&live_chain_b).get(&worker_id),
        Some(&2)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[
            evicted_chain_a,
            evicted_chain_b,
            live_chain_a,
            live_chain_b,
            unstored,
        ],
    );

    assert_eq!(host.index.entry_count(), 6);
    let stats = host.index.chain_stats().expect("chain index stats");
    assert_eq!(stats.blocks_live, 9);
    assert_eq!(stats.runs_live, 4);
    assert_eq!(stats.runs_died, 0);

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 6,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(
            &host.handle,
            "smg_kv_event_degraded_ranks",
            &[&host.worker_label],
        ),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &host.handle,
            "smg_kv_event_stream_errors_total",
            &[&host.worker_label, "error=\"unavailable\""],
        ),
        Some(1.0)
    );
}

/// After a transport reset mid-stream, the collector backs off, resumes from the last
/// applied cursor, applies missed evictions and stores so the index matches the
/// reference with no phantom or missing blocks, and leaves the rank undegraded.
#[tokio::test(start_paused = true)]
async fn reconnecting_after_transport_drop_replays_evictions_and_stores_without_degrading() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let batches = replay_batches();

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![
            Ok(batches[0].clone()),
            Ok(batches[1].clone()),
            Ok(batches[2].clone()),
            Err(Status::unavailable("connection reset")),
        ]),
        Script::StreamOpen(vec![
            Ok(batches[3].clone()),
            Ok(batches[4].clone()),
            Ok(batches[5].clone()),
        ]),
    ]));

    let worker_url = "grpc://connection-reset-replay:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    let began = VirtualInstant::now();
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("stream 2 to apply seq 6", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 6)
    })
    .await;

    assert!(
        began.elapsed() > Duration::ZERO,
        "reconnect must wait out backoff on virtual time"
    );
    let cursors: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors, [0, 3], "reconnect must resume from seq 3");

    assert_replay_recovered(&host, worker_url, &batches);

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index.current_size(), 0);
}

/// When the engine rejects the post-reset cursor as out of range, pre-drop blocks are
/// cleared immediately and a partial snapshot (`unknown_before > 0`) marks the rank
/// degraded in state and metrics. A second `OutOfRange` resync clears `degraded`
/// alongside the blocks, and the subsequent complete snapshot (`unknown_before == 0`)
/// replaces the partial snapshot's blocks while keeping the rank undegraded.
#[tokio::test(start_paused = true)]
async fn expired_cursor_after_transport_drop_clears_blocks_and_marks_partial_snapshot_degraded() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let b1 = event_batch(1, vec![stored_event(None, &[1, 2, 3])]);
    let b2 = event_batch(2, vec![stored_event(Some(3), &[4])]);
    let b3 = event_batch(3, vec![removed_event(&[4])]);

    let partial_snapshot = snapshot_chunks(
        10,
        &[
            vec![stored_event(None, &[20])],
            vec![stored_event(Some(20), &[21])],
        ],
        2,
        4,
    );
    let b11 = event_batch(11, vec![stored_event(Some(21), &[22])]);

    let complete_snapshot = snapshot_chunks(
        14,
        &[
            vec![stored_event(None, &[30])],
            vec![stored_event(Some(30), &[31])],
        ],
        2,
        0,
    );
    let b15 = event_batch(
        15,
        vec![removed_event(&[31]), stored_event(Some(30), &[32])],
    );

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![
            Ok(b1),
            Ok(b2),
            Ok(b3),
            Err(Status::unavailable("connection reset")),
        ]),
        Script::Refuse(Status::out_of_range("replay cursor expired")),
        Script::Stream(vec![
            Ok(partial_snapshot[0].clone()),
            Ok(partial_snapshot[1].clone()),
            Ok(b11.clone()),
            Err(Status::unavailable("connection reset")),
        ]),
        Script::Refuse(Status::out_of_range("replay cursor expired")),
        Script::StreamOpen(vec![
            Ok(complete_snapshot[0].clone()),
            Ok(complete_snapshot[1].clone()),
            Ok(b15.clone()),
        ]),
    ]));

    let worker_url = "grpc://connection-reset-expired:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("partial snapshot and live seq 11", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 11)
    })
    .await;

    let cursors_phase1: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors_phase1, [0, 3, 0]);
    assert_eq!(host.applied_at(2), (4, Some(2), Some(4.0)));
    assert_eq!(host.applied_at(3), (3, Some(3), Some(3.0)));
    assert_eq!(host.applied_at(9), (1, Some(9), Some(1.0)));
    assert_eq!(host.applied_at(10), (2, Some(10), Some(2.0)));
    assert_eq!(host.applied_at(11), (3, Some(11), Some(3.0)));
    assert!(
        host.resyncs().contains(&(
            ResyncReason::OutOfRange,
            0,
            Some(KvCursor::default()),
            Some(0.0),
        )),
        "out-of-range resync must clear pre-drop blocks and reset cursor before snapshot arrives"
    );

    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&partial_snapshot[0], &partial_snapshot[1], &b11] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let pre_drop_chain = vec![content_hash(1), content_hash(2), content_hash(3)];
    let partial_chain = vec![content_hash(20), content_hash(21), content_hash(22)];
    assert!(reference.find_matches(&pre_drop_chain).is_empty());
    assert_eq!(
        reference.find_matches(&partial_chain).get(&worker_id),
        Some(&3)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[pre_drop_chain.clone(), partial_chain.clone()],
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 11,
            replay_pending: false,
            degraded: true,
            publisher_incarnation: 0,
        })
    );
    assert!(host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 1);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(3.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(1.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"out_of_range\""],
        ),
        Some(1.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(1.0)
    );

    host.wait_for("complete snapshot and live seq 15", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 15)
    })
    .await;

    let cursors_phase2: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors_phase2, [0, 3, 0, 11, 0]);
    assert_eq!(host.applied_at(13), (1, Some(13), Some(1.0)));
    assert_eq!(host.applied_at(14), (2, Some(14), Some(2.0)));
    assert_eq!(host.applied_at(15), (2, Some(15), Some(2.0)));
    assert_eq!(
        host.resyncs()
            .iter()
            .filter(|r| {
                **r == (
                    ResyncReason::OutOfRange,
                    0,
                    Some(KvCursor::default()),
                    Some(0.0),
                )
            })
            .count(),
        2
    );

    for batch in [&complete_snapshot[0], &complete_snapshot[1], &b15] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let evicted_snapshot_chain = vec![content_hash(30), content_hash(31)];
    let recovered_chain = vec![content_hash(30), content_hash(32)];
    assert_eq!(
        reference
            .find_matches(&evicted_snapshot_chain)
            .get(&worker_id),
        Some(&1)
    );
    assert_eq!(
        reference.find_matches(&recovered_chain).get(&worker_id),
        Some(&2)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[
            pre_drop_chain,
            partial_chain,
            evicted_snapshot_chain,
            recovered_chain,
        ],
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 15,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(2.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"out_of_range\""],
        ),
        Some(2.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(2.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_stream_errors_total",
            &[&worker_label, "error=\"unavailable\""],
        ),
        Some(2.0)
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index.current_size(), 0);
}
