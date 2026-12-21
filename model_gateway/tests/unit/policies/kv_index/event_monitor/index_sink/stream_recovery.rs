use std::{collections::BTreeMap, sync::Arc, time::Duration};

use dashmap::DashMap;
use kv_index::{salt::namespace_seed, ContentHash, ReferenceIndexer, SequenceHash, StoredBlock};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use parking_lot::Mutex;
use smg_grpc_client::common_proto::{kv_cache_event, KvCacheEvent, KvEventBatch, KvSnapshotChunk};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        apply::convert_kv_block,
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    test_support::{Script, ScriptedEngine},
};
use tokio::{sync::Notify, time::Instant as VirtualInstant};
use tonic::Status;

use super::{
    connection_reset::{
        cleared_event, content_hash, event_batch, removed_event, stored_event, wait_for,
    },
    series_value, IndexSink, KvIndex, OpenRow, RowId,
};

const VIRTUAL_WAIT_LIMIT: Duration = Duration::from_secs(30);

fn snapshot_chunks(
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

fn apply_to_reference(reference: &mut ReferenceIndexer, worker: u32, batch: &KvEventBatch) {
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

fn assert_matches_reference(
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

type AppliedRecord = (u64, usize, Option<u64>, Option<f64>);
type ResyncRecord = (ResyncReason, usize, Option<KvCursor>, Option<f64>);

struct NotifyingRow {
    inner: OpenRow,
    index: Arc<KvIndex>,
    handle: Arc<PrometheusHandle>,
    worker_label: String,
    applied: Arc<Mutex<Vec<AppliedRecord>>>,
    resyncs: Arc<Mutex<Vec<ResyncRecord>>>,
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
            self.applied.lock().push((
                facts.sequence,
                self.index.current_size(),
                self.inner.cursor(id, 0).map(|cursor| cursor.applied),
                self.blocks_gauge(),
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
        self.resyncs.lock().push((
            reason,
            self.index.current_size(),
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
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.inner.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.inner.set_block_size(model, size);
    }
}

struct TestHost {
    index: Arc<KvIndex>,
    sink: Arc<IndexSink>,
    handle: Arc<PrometheusHandle>,
    worker_label: String,
    row_id: Mutex<Option<RowId>>,
    applied: Arc<Mutex<Vec<AppliedRecord>>>,
    resyncs: Arc<Mutex<Vec<ResyncRecord>>>,
    updated: Arc<Notify>,
}

impl TestHost {
    fn new(handle: Arc<PrometheusHandle>, worker_label: String) -> Self {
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

    fn row_id(&self) -> Option<RowId> {
        *self.row_id.lock()
    }

    fn cursor(&self, rank: u16) -> Option<KvCursor> {
        self.sink.cursor(self.row_id()?, rank)
    }

    fn degraded_ranks(&self) -> usize {
        let id = self.row_id().expect("row opened");
        self.sink
            .row(id)
            .expect("row active")
            .state
            .lock()
            .degraded_ranks()
    }

    fn is_rank_degraded(&self, rank: i32) -> bool {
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

    fn applied_at(&self, seq: u64) -> (usize, Option<u64>, Option<f64>) {
        self.applied
            .lock()
            .iter()
            .find(|(recorded, _, _, _)| *recorded == seq)
            .map(|&(_, blocks, cursor, gauge)| (blocks, cursor, gauge))
            .unwrap_or_else(|| panic!("no applied record for sequence {seq}"))
    }

    fn resyncs(&self) -> Vec<ResyncRecord> {
        self.resyncs.lock().clone()
    }

    async fn wait_for(&self, what: &str, mut condition: impl FnMut(&Self) -> bool) {
        wait_for(&self.updated, VIRTUAL_WAIT_LIMIT, what, || condition(self)).await;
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

/// When a lagged subscriber receives `DATA_LOSS`, the sink clears stale blocks and resets
/// its cursor immediately, reconnects from sequence 0, and rebuilds exact index state from
/// the replacement snapshot and subsequent live batch without degrading the rank.
#[tokio::test(start_paused = true)]
async fn slow_subscriber_data_loss_rebuilds_index_from_snapshot() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let b1 = event_batch(1, vec![stored_event(None, &[1, 2])]);
    let b2 = event_batch(2, vec![stored_event(None, &[10, 11])]);
    let b3 = event_batch(3, vec![stored_event(Some(2), &[3])]);

    let snapshot = snapshot_chunks(
        49,
        &[
            vec![stored_event(None, &[10, 11])],
            vec![stored_event(None, &[20, 21])],
        ],
        4,
        0,
    );
    let b50 = event_batch(50, vec![stored_event(Some(21), &[22, 23])]);

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![
            Ok(b1),
            Ok(b2),
            Ok(b3),
            Err(Status::data_loss("subscriber fell behind")),
        ]),
        Script::StreamOpen(vec![
            Ok(snapshot[0].clone()),
            Ok(snapshot[1].clone()),
            Ok(b50.clone()),
        ]),
    ]));

    let worker_url = "grpc://stream-recovery-data-loss:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("snapshot rebuild and live seq 50", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 50)
    })
    .await;

    let cursors: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors, [0, 0], "data loss must reconnect from sequence 0");
    assert_eq!(host.applied_at(3), (5, Some(3), Some(5.0)));
    assert_eq!(host.applied_at(48), (2, Some(48), Some(2.0)));
    assert_eq!(host.applied_at(49), (4, Some(49), Some(4.0)));
    assert_eq!(host.applied_at(50), (6, Some(50), Some(6.0)));
    assert!(
        host.resyncs().contains(&(
            ResyncReason::DataLoss,
            0,
            Some(KvCursor::default()),
            Some(0.0),
        )),
        "data-loss resync must clear stale pre-gap blocks and reset cursor immediately"
    );

    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&snapshot[0], &snapshot[1], &b50] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let evicted_chain_a = vec![content_hash(1), content_hash(2), content_hash(3)];
    let retained_chain_b = vec![content_hash(10), content_hash(11)];
    let rebuilt_chain_cd = vec![
        content_hash(20),
        content_hash(21),
        content_hash(22),
        content_hash(23),
    ];
    let unstored = vec![content_hash(99)];

    assert!(reference.find_matches(&evicted_chain_a).is_empty());
    assert_eq!(
        reference.find_matches(&retained_chain_b).get(&worker_id),
        Some(&2)
    );
    assert_eq!(
        reference.find_matches(&rebuilt_chain_cd).get(&worker_id),
        Some(&4)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[
            evicted_chain_a,
            retained_chain_b,
            rebuilt_chain_cd,
            unstored,
        ],
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 50,
            replay_pending: false,
            degraded: false,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(6.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_stream_errors_total",
            &[&worker_label, "error=\"data_loss\""],
        ),
        Some(1.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"data_loss\""],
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

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index.current_size(), 0);
}

/// Both an EOF mid-snapshot and an out-of-order chunk abandon the incomplete snapshot,
/// reset the cursor to reconnect at sequence 0, reclaim partial runs on the next complete
/// snapshot, and converge to exact reference state.
#[tokio::test(start_paused = true)]
async fn abandoned_snapshot_reclaims_partial_blocks_and_recovers_on_retry() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let eof_snapshot = snapshot_chunks(
        10,
        &[vec![stored_event(None, &[1, 2])], vec![], vec![]],
        6,
        0,
    );
    let malformed_snapshot = snapshot_chunks(
        20,
        &[
            vec![stored_event(None, &[3, 4, 5])],
            vec![stored_event(Some(5), &[6])],
            vec![stored_event(Some(6), &[7])],
        ],
        5,
        0,
    );
    let complete_snapshot = snapshot_chunks(
        30,
        &[
            vec![stored_event(None, &[10, 11, 12, 13])],
            vec![stored_event(Some(13), &[14])],
        ],
        5,
        0,
    );
    let b31 = event_batch(31, vec![stored_event(Some(14), &[15])]);

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![Ok(eof_snapshot[0].clone())]),
        Script::Stream(vec![
            Ok(malformed_snapshot[0].clone()),
            Ok(malformed_snapshot[2].clone()),
        ]),
        Script::StreamOpen(vec![
            Ok(complete_snapshot[0].clone()),
            Ok(complete_snapshot[1].clone()),
            Ok(b31.clone()),
        ]),
    ]));

    let worker_url = "grpc://stream-recovery-abandoned-snapshot:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let baseline_arena_bytes = host.index.chain_stats().expect("chain stats").arena_bytes;
    let collector = KvEventCollector::new(Arc::clone(&host));
    let began = VirtualInstant::now();
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("complete snapshot and live seq 31", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 31)
    })
    .await;

    assert!(
        began.elapsed() > Duration::ZERO,
        "abandoned snapshot retries must back off on virtual time"
    );
    let cursors: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(
        cursors,
        [0, 0, 0],
        "each abandoned snapshot must reconnect from sequence 0"
    );
    assert_eq!(host.applied_at(8), (2, Some(8), Some(2.0)));
    assert_eq!(host.applied_at(18), (3, Some(18), Some(3.0)));
    assert_eq!(host.applied_at(29), (4, Some(29), Some(4.0)));
    assert_eq!(host.applied_at(30), (5, Some(30), Some(5.0)));
    assert_eq!(host.applied_at(31), (6, Some(31), Some(6.0)));
    let abandoned: Vec<(usize, Option<KvCursor>, Option<f64>)> = host
        .resyncs()
        .into_iter()
        .filter(|(reason, _, _, _)| *reason == ResyncReason::SnapshotAbandoned)
        .map(|(_, blocks, cursor, gauge)| (blocks, cursor, gauge))
        .collect();
    assert_eq!(
        abandoned,
        vec![
            (2, Some(KvCursor::default()), Some(2.0)),
            (3, Some(KvCursor::default()), Some(3.0)),
        ],
        "mid-snapshot EOF and malformed chunk must each abandon and reset cursor"
    );

    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&complete_snapshot[0], &complete_snapshot[1], &b31] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let abandoned_eof_chain = vec![content_hash(1), content_hash(2)];
    let abandoned_malformed_chain = vec![content_hash(3), content_hash(4), content_hash(5)];
    let rejected_chunk_block = vec![content_hash(7)];
    let recovered_chain = vec![
        content_hash(10),
        content_hash(11),
        content_hash(12),
        content_hash(13),
        content_hash(14),
        content_hash(15),
    ];

    assert!(reference.find_matches(&abandoned_eof_chain).is_empty());
    assert!(reference
        .find_matches(&abandoned_malformed_chain)
        .is_empty());
    assert!(reference.find_matches(&rejected_chunk_block).is_empty());
    assert_eq!(
        reference.find_matches(&recovered_chain).get(&worker_id),
        Some(&6)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[
            abandoned_eof_chain,
            abandoned_malformed_chain,
            rejected_chunk_block,
            recovered_chain,
        ],
    );

    let stats = host.index.chain_stats().expect("chain stats");
    assert_eq!(stats.blocks_live, 6);
    assert_eq!(
        stats.runs_live, 1,
        "only the recovered chain's run may remain live: {stats:?}"
    );
    assert_eq!(
        stats.runs_died, 2,
        "runs from both abandoned snapshots must be reclaimed: {stats:?}"
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 31,
            replay_pending: false,
            degraded: false,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(6.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(3.0)
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index.current_size(), 0);
    let after_removal = host.index.chain_stats().expect("chain stats");
    assert_eq!(after_removal.runs_live, 0);
    assert_eq!(after_removal.blocks_live, 0);
    assert_eq!(after_removal.runs_died, stats.runs_died + stats.runs_live);
    assert_eq!(after_removal.runs_allocated, stats.runs_allocated);
    assert_eq!(after_removal.runs_free, stats.runs_free + stats.runs_live);
    assert!(after_removal.arena_free_bytes > 0);
    assert_eq!(
        after_removal
            .arena_bytes
            .checked_sub(after_removal.arena_free_bytes),
        Some(baseline_arena_bytes),
        "all allocated arena words must return to free lists: {after_removal:?}"
    );
}

/// After a relay restart rejects the resume cursor as `OUT_OF_RANGE`, stale blocks clear
/// immediately; a late-joined snapshot (`unknown_before > 0`) keeps the rank degraded until
/// a subsequent `OUT_OF_RANGE` and primed snapshot (`unknown_before == 0`) replace it cleanly.
#[tokio::test(start_paused = true)]
async fn relay_restart_out_of_range_recovers_from_partial_and_clean_snapshots() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let b1 = event_batch(1, vec![stored_event(None, &[1])]);
    let b2 = event_batch(2, vec![stored_event(Some(1), &[2])]);
    let b3 = event_batch(3, vec![stored_event(Some(2), &[3])]);
    let b4 = event_batch(4, vec![stored_event(Some(3), &[90])]);
    let b5 = event_batch(5, vec![removed_event(&[90])]);

    let partial_snapshot = snapshot_chunks(9, &[vec![stored_event(None, &[4])], vec![]], 1, 4);
    let b10 = event_batch(10, vec![stored_event(Some(4), &[5])]);

    let primed_snapshot = snapshot_chunks(
        19,
        &[
            vec![stored_event(None, &[2, 6])],
            vec![stored_event(Some(6), &[7, 8])],
        ],
        4,
        0,
    );
    let b20 = event_batch(20, vec![stored_event(Some(8), &[9])]);

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![
            Ok(b1),
            Ok(b2),
            Ok(b3),
            Ok(b4),
            Ok(b5),
            Err(Status::unavailable("relay restarted")),
        ]),
        Script::Refuse(Status::out_of_range("cursor expired")),
        Script::Stream(vec![
            Ok(partial_snapshot[0].clone()),
            Ok(partial_snapshot[1].clone()),
            Ok(b10.clone()),
            Err(Status::unavailable("relay restarted")),
        ]),
        Script::Refuse(Status::out_of_range("cursor expired")),
        Script::StreamOpen(vec![
            Ok(primed_snapshot[0].clone()),
            Ok(primed_snapshot[1].clone()),
            Ok(b20.clone()),
        ]),
    ]));

    let worker_url = "grpc://stream-recovery-relay-restart:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("late-joined partial snapshot and live seq 10", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 10)
    })
    .await;

    let cursors_phase1: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors_phase1, [0, 5, 0]);
    assert_eq!(host.applied_at(5), (3, Some(5), Some(3.0)));
    assert_eq!(host.applied_at(9), (1, Some(9), Some(1.0)));
    assert_eq!(host.applied_at(10), (2, Some(10), Some(2.0)));
    assert!(
        host.resyncs().contains(&(
            ResyncReason::OutOfRange,
            0,
            Some(KvCursor::default()),
            Some(0.0),
        )),
        "out-of-range resync must clear pre-restart blocks immediately"
    );

    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&partial_snapshot[0], &partial_snapshot[1], &b10] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let pre_restart_chain = vec![content_hash(1), content_hash(2), content_hash(3)];
    let partial_chain = vec![content_hash(4), content_hash(5)];
    assert!(reference.find_matches(&pre_restart_chain).is_empty());
    assert_eq!(
        reference.find_matches(&partial_chain).get(&worker_id),
        Some(&2)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[pre_restart_chain.clone(), partial_chain.clone()],
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 10,
            replay_pending: false,
            degraded: true,
        })
    );
    assert!(host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 1);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(2.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(1.0)
    );

    host.wait_for("primed snapshot and live seq 20", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 20)
    })
    .await;

    let cursors_phase2: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors_phase2, [0, 5, 0, 10, 0]);
    assert_eq!(host.applied_at(19), (4, Some(19), Some(4.0)));
    assert_eq!(host.applied_at(20), (5, Some(20), Some(5.0)));
    assert_eq!(
        host.resyncs()
            .iter()
            .filter(|record| {
                **record
                    == (
                        ResyncReason::OutOfRange,
                        0,
                        Some(KvCursor::default()),
                        Some(0.0),
                    )
            })
            .count(),
        2
    );

    for batch in [&primed_snapshot[0], &primed_snapshot[1], &b20] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let primed_chain = vec![
        content_hash(2),
        content_hash(6),
        content_hash(7),
        content_hash(8),
        content_hash(9),
    ];
    assert!(reference.find_matches(&pre_restart_chain).is_empty());
    assert!(reference.find_matches(&partial_chain).is_empty());
    assert_eq!(
        reference.find_matches(&primed_chain).get(&worker_id),
        Some(&5)
    );
    assert_matches_reference(
        &host.index,
        &reference,
        worker_id,
        &[pre_restart_chain, partial_chain, primed_chain],
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 20,
            replay_pending: false,
            degraded: false,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(5.0)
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
