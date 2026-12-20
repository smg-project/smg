use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use kv_index::salt::{content_hash_with_seed, namespace_seed};
use parking_lot::Mutex;
use smg_worker::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared,
        KvCacheEvent, KvEventBatch, KvSnapshotChunk,
    },
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    kv_events::port::{KvCursor, ResyncReason},
    registry::WorkerRegistry,
    test_support::{Script, ScriptedEngine},
    worker::{ProfileOptions, RuntimeType, WorkerLoadResponse},
};
use tokio::{sync::oneshot, time::timeout};
use tonic::{Status, Streaming};

use super::KvFeed;
use crate::{
    engine::view::{WireModes, WorkerId},
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{kv_tables::KvSummary, KvTables, Members, Objects},
};

const MODEL: &str = "m";
const WORKER_URL: &str = "grpc://w1:9000";
const BLOCK_SIZE: i32 = 4;
const VIRTUAL_WAIT_LIMIT: Duration = Duration::from_secs(60);

#[derive(Debug)]
struct CallPause {
    arrived: oneshot::Sender<u64>,
    release: oneshot::Receiver<()>,
}

struct PauseHandle {
    arrived: oneshot::Receiver<u64>,
    release: oneshot::Sender<()>,
}

impl PauseHandle {
    /// Send the release before awaiting anything else: an idle paused clock lets the collector's
    /// subscribe deadline, or its contact grace after a `Round::Again`, abandon the held call.
    async fn wait_arrived(self) -> Result<(u64, oneshot::Sender<()>), &'static str> {
        let start_seq = timeout(VIRTUAL_WAIT_LIMIT, self.arrived)
            .await
            .map_err(|_| "collector did not reconnect within virtual timeout")?
            .map_err(|_| "pause sender dropped before reconnect")?;
        Ok((start_seq, self.release))
    }
}

#[derive(Clone, Debug)]
struct PausedEngine {
    inner: ScriptedEngine,
    pauses: Arc<Mutex<HashMap<usize, CallPause>>>,
    next_call: Arc<AtomicUsize>,
}

impl PausedEngine {
    fn new(scripts: Vec<Script>) -> Self {
        Self {
            inner: ScriptedEngine::new(Script::Sequence(scripts)),
            pauses: Arc::new(Mutex::new(HashMap::new())),
            next_call: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn pause_call(&self, call_index: usize) -> PauseHandle {
        let (arrived_tx, arrived_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        self.pauses.lock().insert(
            call_index,
            CallPause {
                arrived: arrived_tx,
                release: release_rx,
            },
        );
        PauseHandle {
            arrived: arrived_rx,
            release: release_tx,
        }
    }

    fn start_sequences(&self) -> Vec<u64> {
        self.inner
            .calls()
            .into_iter()
            .map(|(req, _)| req.start_sequence_number)
            .collect()
    }
}

#[async_trait]
impl EngineConnection for PausedEngine {
    fn carries_admin_calls(&self) -> bool {
        self.inner.carries_admin_calls()
    }

    fn is_alive(&self) -> bool {
        self.inner.is_alive()
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        self.inner.health_answer().await
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        self.inner.get_loads().await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, Status> {
        self.inner.flush_cache(timeout_s).await
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        self.inner.start_profile(options).await
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        self.inner.stop_profile().await
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        self.inner.model_labels().await
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        self.inner.server_labels().await
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        let call_index = self.next_call.fetch_add(1, Ordering::SeqCst);
        let pause = self.pauses.lock().remove(&call_index);
        if let Some(pause) = pause {
            let _ = pause.arrived.send(start_seq);
            let _ = pause.release.await;
        }
        self.inner.subscribe_kv_events(start_seq).await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.inner.subscribe_load_records().await
    }
}

#[async_trait]
impl EngineConnector for PausedEngine {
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

struct RecoveryBed {
    _store: MemoryStore,
    tables: Arc<KvTables>,
    feed: KvFeed<Members>,
    row: WorkerId,
    engine: PausedEngine,
}

impl RecoveryBed {
    async fn start(engine: PausedEngine) -> Result<Self, &'static str> {
        let store = MemoryStore::new();
        let tables = Arc::new(KvTables::default());
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let objects = Arc::new(
            Objects::new(Arc::clone(&registry))
                .with_kv_tables(Arc::clone(&tables))
                .with_connector(Arc::new(engine.clone())),
        );
        let row = objects
            .upsert(
                &store,
                WorkerFacts {
                    key: WORKER_URL.to_owned(),
                    engine: WORKER_URL.to_owned(),
                    incarnation: 1,
                    wire_modes: WireModes::GRPC,
                    models: vec![MODEL.to_owned()],
                    dp_size: 1,
                    signals: Signals {
                        events: true,
                        ..Signals::default()
                    },
                    ..WorkerFacts::default()
                },
                Registrant::Control,
            )
            .ok_or("store rejected worker row")?
            .id();
        let feed = KvFeed::new(Arc::clone(&objects));
        let worker_id = registry
            .get_id_by_url(WORKER_URL)
            .ok_or("missing worker id")?;
        let worker = registry
            .get_by_url(WORKER_URL)
            .ok_or("missing worker object")?;
        feed.tell(&worker_id, &worker).await;
        Ok(Self {
            _store: store,
            tables,
            feed,
            row,
            engine,
        })
    }

    async fn wait_applied(&self, target_seq: u64) {
        // After the active stream opens, in-process tonic items drain without timer waits.
        for _ in 0..1_024 {
            if self.tables.cursor(self.row, 0).map(|cursor| cursor.applied) == Some(target_seq) {
                return;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(
            self.tables.cursor(self.row, 0).map(|cursor| cursor.applied),
            Some(target_seq),
            "cursor never reached sequence {target_seq}"
        );
    }

    fn assert_root_blocks(&self, expected: &[u32], absent: &[u32]) {
        assert_eq!(
            self.tables.indexed_blocks(self.row, 0),
            expected.len(),
            "indexed block count must match expected set {expected:?}"
        );
        for &id in expected {
            assert_eq!(
                self.tables.overlaps(MODEL, &[content_hash(id)]),
                vec![(self.row, 1)],
                "expected block {id} to be present"
            );
        }
        for &id in absent {
            assert_eq!(
                self.tables.overlaps(MODEL, &[content_hash(id)]),
                Vec::new(),
                "expected block {id} to be absent"
            );
        }
    }

    fn assert_live_status(&self, applied: u64, blocks: usize, degraded: bool) {
        assert_eq!(
            self.tables.cursor(self.row, 0),
            Some(KvCursor {
                applied,
                replay_pending: false,
                degraded,
            })
        );
        assert_eq!(
            self.tables.lane_metrics().get(&self.row),
            Some(&(blocks, degraded))
        );
        let (live, resyncing) = if degraded { (0, 1) } else { (1, 0) };
        let expected_blocks = u64::try_from(blocks).unwrap_or(u64::MAX);
        assert_eq!(
            self.tables.summary(&[]),
            KvSummary {
                blocks: expected_blocks,
                lanes: 1,
                live,
                resyncing,
                indexes: 1,
            }
        );
    }

    async fn stop(self) {
        self.feed.collector().stop().await;
    }
}

fn block_tokens(id: u32) -> [u32; 4] {
    [id, id + 1_000, id + 2_000, id + 3_000]
}

fn content_hash(id: u32) -> u64 {
    let seed = namespace_seed(None, None);
    content_hash_with_seed(&block_tokens(id), seed).0
}

fn kv_block(id: u32) -> KvBlock {
    KvBlock {
        block_hash: i64::from(id),
        token_ids: block_tokens(id).to_vec(),
        block_size: BLOCK_SIZE,
        ..KvBlock::default()
    }
}

fn stored_event(parent: Option<u32>, ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Stored(KvBlocksStored {
            parent_block_hash: parent.map(i64::from),
            blocks: ids.iter().copied().map(kv_block).collect(),
            ..KvBlocksStored::default()
        })),
        ..KvCacheEvent::default()
    }
}

fn removed_event(ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Removed(KvBlocksRemoved {
            block_hashes: ids.iter().copied().map(i64::from).collect(),
            ..KvBlocksRemoved::default()
        })),
        ..KvCacheEvent::default()
    }
}

fn live_batch(sequence_number: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number,
        events,
        ..KvEventBatch::default()
    }
}

fn snapshot_batch(
    sequence_number: u64,
    chunk: KvSnapshotChunk,
    stored_events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    let mut events = Vec::with_capacity(stored_events.len() + usize::from(chunk.index == 0));
    if chunk.index == 0 {
        events.push(KvCacheEvent {
            event_id: 0,
            data: Some(Data::Cleared(KvCacheCleared::default())),
        });
    }
    events.extend(stored_events);
    KvEventBatch {
        sequence_number,
        events,
        snapshot: Some(chunk),
        ..KvEventBatch::default()
    }
}

fn relay_restart_stream_1() -> Script {
    Script::Stream(vec![
        Ok(live_batch(1, vec![stored_event(None, &[1])])),
        Ok(live_batch(2, vec![stored_event(None, &[2])])),
        Ok(live_batch(3, vec![stored_event(None, &[3])])),
        Ok(live_batch(4, vec![stored_event(None, &[9])])),
        Ok(live_batch(5, vec![removed_event(&[9])])),
        Err(Status::unavailable("relay restart")),
    ])
}

#[tokio::test(start_paused = true)]
async fn connection_reset_resumes_from_last_applied_sequence_and_replays_missed_batches() {
    let engine = PausedEngine::new(vec![
        Script::Stream(vec![
            Ok(live_batch(
                1,
                vec![stored_event(None, &[1]), stored_event(None, &[2])],
            )),
            Ok(live_batch(
                2,
                vec![stored_event(None, &[3]), stored_event(None, &[4])],
            )),
            Ok(live_batch(3, vec![removed_event(&[4])])),
            Err(Status::unavailable("connection reset")),
        ]),
        Script::StreamOpen(vec![
            Ok(live_batch(4, vec![removed_event(&[2])])),
            Ok(live_batch(5, vec![stored_event(Some(1), &[5])])),
            Ok(live_batch(6, vec![stored_event(None, &[6])])),
        ]),
    ]);
    let reconnect = engine.pause_call(1);
    let bed = RecoveryBed::start(engine)
        .await
        .expect("start recovery bed");

    let (resume_seq, release) = reconnect
        .wait_arrived()
        .await
        .expect("collector reconnects after reset");
    assert_eq!(resume_seq, 3);
    bed.assert_root_blocks(&[1, 2, 3], &[4]);
    release
        .send(())
        .expect("collector awaiting reconnect release");

    bed.wait_applied(6).await;
    assert_eq!(bed.engine.start_sequences(), vec![0, 3]);
    assert_eq!(bed.tables.indexed_blocks(bed.row, 0), 4);
    assert_eq!(
        bed.tables
            .overlaps(MODEL, &[content_hash(1), content_hash(5)]),
        vec![(bed.row, 2)]
    );
    assert_eq!(
        bed.tables.overlaps(MODEL, &[content_hash(3)]),
        vec![(bed.row, 1)]
    );
    assert_eq!(
        bed.tables.overlaps(MODEL, &[content_hash(6)]),
        vec![(bed.row, 1)]
    );
    for evicted in [2, 4] {
        assert_eq!(
            bed.tables.overlaps(MODEL, &[content_hash(evicted)]),
            Vec::new(),
            "evicted block {evicted} must remain absent"
        );
    }
    bed.assert_live_status(6, 4, false);
    assert_eq!(bed.tables.resyncs(ResyncReason::DataLoss), 0);
    assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 0);
    assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 0);
    bed.stop().await;
}

#[tokio::test(start_paused = true)]
async fn data_loss_clears_stale_blocks_before_snapshot_and_rebuilds_live_state() {
    const A: u32 = 10;
    const B: u32 = 20;
    const C: u32 = 30;
    const D: u32 = 40;
    const EVICTED: u32 = 99;

    let engine = PausedEngine::new(vec![
        Script::Stream(vec![
            Ok(live_batch(1, vec![stored_event(None, &[A])])),
            Ok(live_batch(2, vec![stored_event(None, &[EVICTED])])),
            Ok(live_batch(
                3,
                vec![stored_event(None, &[B]), removed_event(&[EVICTED])],
            )),
            Err(Status::data_loss("subscriber lagged")),
        ]),
        Script::StreamOpen(vec![
            Ok(snapshot_batch(
                9,
                KvSnapshotChunk {
                    index: 0,
                    count: 2,
                    blocks: 2,
                    unknown_before: 0,
                },
                vec![stored_event(None, &[B])],
            )),
            Ok(snapshot_batch(
                10,
                KvSnapshotChunk {
                    index: 1,
                    count: 2,
                    blocks: 2,
                    unknown_before: 0,
                },
                vec![stored_event(None, &[C])],
            )),
            Ok(live_batch(11, vec![stored_event(None, &[D])])),
        ]),
    ]);
    let before_snapshot = engine.pause_call(1);
    let bed = RecoveryBed::start(engine)
        .await
        .expect("start recovery bed");

    let (resubscribe_seq, release) = before_snapshot
        .wait_arrived()
        .await
        .expect("collector resubscribes after data loss");
    assert_eq!(resubscribe_seq, 0);
    assert_eq!(bed.tables.resyncs(ResyncReason::DataLoss), 1);
    bed.assert_root_blocks(&[], &[A, B, EVICTED]);
    assert_eq!(bed.tables.cursor(bed.row, 0), Some(KvCursor::default()));
    release
        .send(())
        .expect("collector awaiting snapshot release");

    bed.wait_applied(11).await;
    assert_eq!(bed.engine.start_sequences(), vec![0, 0]);
    bed.assert_root_blocks(&[B, C, D], &[A, EVICTED]);
    bed.assert_live_status(11, 3, false);
    assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 1);
    bed.stop().await;
}

#[tokio::test(start_paused = true)]
async fn out_of_range_after_relay_restart_distinguishes_primed_and_late_joined_snapshots() {
    // Primed snapshot (unknown_before == 0) restores clean live status.
    let primed_engine = PausedEngine::new(vec![
        relay_restart_stream_1(),
        Script::Refuse(Status::out_of_range("cursor expired after relay restart")),
        Script::StreamOpen(vec![Ok(snapshot_batch(
            10,
            KvSnapshotChunk {
                index: 0,
                count: 1,
                blocks: 2,
                unknown_before: 0,
            },
            vec![stored_event(None, &[2]), stored_event(None, &[4])],
        ))]),
    ]);
    let before_primed = primed_engine.pause_call(2);
    let primed = RecoveryBed::start(primed_engine)
        .await
        .expect("start primed recovery bed");

    let (resubscribe_seq, release) = before_primed
        .wait_arrived()
        .await
        .expect("collector resubscribes after out-of-range");
    assert_eq!(resubscribe_seq, 0);
    assert_eq!(primed.engine.start_sequences(), vec![0, 5]);
    assert_eq!(primed.tables.resyncs(ResyncReason::OutOfRange), 1);
    primed.assert_root_blocks(&[], &[1, 2, 3, 9]);
    release
        .send(())
        .expect("collector awaiting primed snapshot");

    primed.wait_applied(10).await;
    assert_eq!(primed.engine.start_sequences(), vec![0, 5, 0]);
    primed.assert_root_blocks(&[2, 4], &[1, 3, 9]);
    primed.assert_live_status(10, 2, false);
    primed.stop().await;

    // Late-joined snapshot (unknown_before > 0) stays degraded across live batches until the
    // `OutOfRange` at cursor 11 clears the lane; the retry from 0 then brings a clean snapshot.
    let late_engine = PausedEngine::new(vec![
        relay_restart_stream_1(),
        Script::Refuse(Status::out_of_range("cursor expired after relay restart")),
        Script::Stream(vec![
            Ok(snapshot_batch(
                10,
                KvSnapshotChunk {
                    index: 0,
                    count: 1,
                    blocks: 1,
                    unknown_before: 4,
                },
                vec![stored_event(None, &[4])],
            )),
            Ok(live_batch(11, vec![stored_event(None, &[6])])),
        ]),
        Script::Refuse(Status::out_of_range("cursor expired before clean snapshot")),
        Script::StreamOpen(vec![Ok(snapshot_batch(
            12,
            KvSnapshotChunk {
                index: 0,
                count: 1,
                blocks: 2,
                unknown_before: 0,
            },
            vec![stored_event(None, &[4]), stored_event(None, &[5])],
        ))]),
    ]);
    let before_late = late_engine.pause_call(2);
    let after_late = late_engine.pause_call(3);
    let before_clean = late_engine.pause_call(4);
    let late = RecoveryBed::start(late_engine)
        .await
        .expect("start late-joined recovery bed");

    let (resubscribe_seq, release_late) = before_late
        .wait_arrived()
        .await
        .expect("collector resubscribes after out-of-range");
    assert_eq!(resubscribe_seq, 0);
    assert_eq!(late.engine.start_sequences(), vec![0, 5]);
    assert_eq!(late.tables.resyncs(ResyncReason::OutOfRange), 1);
    late.assert_root_blocks(&[], &[1, 2, 3, 9]);
    release_late
        .send(())
        .expect("collector awaiting late-joined snapshot");

    let (reconnect_seq, release_out_of_range) = after_late
        .wait_arrived()
        .await
        .expect("collector reconnects after late-joined snapshot");
    assert_eq!(reconnect_seq, 11);
    late.assert_root_blocks(&[4, 6], &[1, 2, 3, 9]);
    late.assert_live_status(11, 2, true);
    release_out_of_range
        .send(())
        .expect("collector awaiting out-of-range retry");

    let (clean_resubscribe_seq, release_clean) = before_clean
        .wait_arrived()
        .await
        .expect("collector retries from 0 after out-of-range");
    assert_eq!(clean_resubscribe_seq, 0);
    assert_eq!(late.tables.resyncs(ResyncReason::OutOfRange), 2);
    late.assert_root_blocks(&[], &[1, 2, 3, 4, 6, 9]);
    assert_eq!(late.tables.cursor(late.row, 0), Some(KvCursor::default()));
    late.assert_live_status(0, 0, false);
    release_clean
        .send(())
        .expect("collector awaiting clean snapshot");

    late.wait_applied(12).await;
    assert_eq!(late.engine.start_sequences(), vec![0, 5, 0, 11, 0]);
    late.assert_root_blocks(&[4, 5], &[1, 2, 3, 6, 9]);
    late.assert_live_status(12, 2, false);
    late.stop().await;
}

#[tokio::test(start_paused = true)]
async fn abandoned_and_malformed_snapshots_replace_partial_blocks_on_next_full_snapshot() {
    struct SnapshotCase {
        label: &'static str,
        partial_stream: Script,
        kept_partial: &'static [u32],
        absent_at_pause: &'static [u32],
        stale_blocks: &'static [u32],
    }

    let cases = [
        SnapshotCase {
            label: "eof_mid_snapshot",
            partial_stream: Script::Stream(vec![Ok(snapshot_batch(
                8,
                KvSnapshotChunk {
                    index: 0,
                    count: 3,
                    blocks: 4,
                    unknown_before: 0,
                },
                vec![stored_event(None, &[1]), stored_event(None, &[2])],
            ))]),
            kept_partial: &[1, 2],
            absent_at_pause: &[],
            stale_blocks: &[1, 2],
        },
        SnapshotCase {
            label: "malformed_repeated_chunk",
            partial_stream: Script::StreamOpen(vec![
                Ok(snapshot_batch(
                    8,
                    KvSnapshotChunk {
                        index: 0,
                        count: 3,
                        blocks: 4,
                        unknown_before: 0,
                    },
                    vec![stored_event(None, &[1]), stored_event(None, &[2])],
                )),
                Ok(snapshot_batch(
                    9,
                    KvSnapshotChunk {
                        index: 1,
                        count: 3,
                        blocks: 4,
                        unknown_before: 0,
                    },
                    vec![stored_event(None, &[3])],
                )),
                Ok(snapshot_batch(
                    10,
                    KvSnapshotChunk {
                        index: 1,
                        count: 3,
                        blocks: 4,
                        unknown_before: 0,
                    },
                    vec![stored_event(None, &[4])],
                )),
            ]),
            kept_partial: &[1, 2, 3],
            absent_at_pause: &[4],
            stale_blocks: &[1, 2, 3, 4],
        },
    ];

    for SnapshotCase {
        label,
        partial_stream,
        kept_partial,
        absent_at_pause,
        stale_blocks,
    } in cases
    {
        let engine = PausedEngine::new(vec![
            partial_stream,
            Script::StreamOpen(vec![
                Ok(snapshot_batch(
                    19,
                    KvSnapshotChunk {
                        index: 0,
                        count: 2,
                        blocks: 3,
                        unknown_before: 0,
                    },
                    vec![stored_event(None, &[7]), stored_event(None, &[8])],
                )),
                Ok(snapshot_batch(
                    20,
                    KvSnapshotChunk {
                        index: 1,
                        count: 2,
                        blocks: 3,
                        unknown_before: 0,
                    },
                    vec![stored_event(None, &[9])],
                )),
                Ok(live_batch(21, vec![stored_event(None, &[10])])),
            ]),
        ]);
        let before_replacement = engine.pause_call(1);
        let bed = RecoveryBed::start(engine)
            .await
            .expect("start snapshot recovery bed");

        let (resubscribe_seq, release) = before_replacement
            .wait_arrived()
            .await
            .expect("collector reconnects after abandoned snapshot");
        assert_eq!(resubscribe_seq, 0, "{label}: must restart from sequence 0");
        assert_eq!(
            bed.tables.resyncs(ResyncReason::SnapshotAbandoned),
            1,
            "{label}: must record SnapshotAbandoned"
        );
        assert_eq!(
            bed.tables.resyncs(ResyncReason::Snapshot),
            1,
            "{label}: first snapshot opened once"
        );
        bed.assert_root_blocks(kept_partial, absent_at_pause);
        assert_eq!(
            bed.tables.cursor(bed.row, 0),
            Some(KvCursor::default()),
            "{label}"
        );
        release
            .send(())
            .expect("collector awaiting replacement snapshot");

        bed.wait_applied(21).await;
        assert_eq!(bed.engine.start_sequences(), vec![0, 0], "{label}");
        bed.assert_root_blocks(&[7, 8, 9, 10], stale_blocks);
        bed.assert_live_status(21, 4, false);
        assert_eq!(
            bed.tables.resyncs(ResyncReason::SnapshotAbandoned),
            1,
            "{label}"
        );
        assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 2, "{label}");
        bed.stop().await;
    }
}
