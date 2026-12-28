use std::{sync::Arc, time::Duration};

use smg_worker::{
    common_proto::{KvEventBatch, KvSnapshotChunk},
    kv_events::port::{KvCursor, ResyncReason},
    registry::WorkerRegistry,
};
use tokio::{
    sync::{mpsc, watch},
    time::timeout,
};

use super::{
    content_hash, kv_block, live_batch,
    partitions::{FakeEngine, PendingSubscribe},
    snapshot_batch, stored_event, KvFeed,
};
use crate::{
    engine::view::{WireModes, WorkerId},
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{KvTables, Members, Objects},
};

const MODEL: &str = "m";
const ENGINE: &str = "grpc://127.0.0.1:41010";
const RANK0_URL: &str = "grpc://127.0.0.1:41010#0";
const RANK1_URL: &str = "grpc://127.0.0.1:41010#1";
const RANK2_URL: &str = "grpc://127.0.0.1:41010#2";
const WAIT_BOUND: Duration = Duration::from_secs(5);

struct LateRankBed {
    store: MemoryStore,
    tables: Arc<KvTables>,
    objects: Arc<Objects<Members>>,
    subscribes: mpsc::UnboundedReceiver<PendingSubscribe>,
}

impl LateRankBed {
    fn new() -> (KvFeed<Members>, Self) {
        let store = MemoryStore::new();
        let tables = Arc::new(KvTables::default());
        let (engine, subscribes) = FakeEngine::channel();
        let registry = Arc::new(WorkerRegistry::new());
        let objects = Arc::new(
            Objects::new(registry)
                .with_connector(Arc::new(engine))
                .with_host_local_unchecked()
                .with_kv_tables(Arc::clone(&tables)),
        );
        let feed = KvFeed::new(Arc::clone(&objects));
        (
            feed,
            Self {
                store,
                tables,
                objects,
                subscribes,
            },
        )
    }

    fn upsert_rank(&self, key: &str, dp_rank: u16, dp_size: u16) -> Option<WorkerId> {
        Some(
            self.objects
                .upsert(
                    &self.store,
                    WorkerFacts {
                        key: key.to_owned(),
                        engine: ENGINE.to_owned(),
                        incarnation: 1,
                        models: vec![MODEL.to_owned()],
                        wire_modes: WireModes::GRPC,
                        dp_rank,
                        dp_size,
                        signals: Signals {
                            events: true,
                            ..Signals::default()
                        },
                        ..WorkerFacts::default()
                    },
                    Registrant::Control,
                )?
                .id(),
        )
    }

    async fn next_subscribe(&mut self) -> Result<PendingSubscribe, &'static str> {
        timeout(WAIT_BOUND, self.subscribes.recv())
            .await
            .map_err(|_| "timed out waiting for SubscribeKvEvents")?
            .ok_or("subscribe channel closed")
    }

    async fn wait_cursor(&self, row: WorkerId, rank: u16, target_seq: u64) {
        for _ in 0..1_024 {
            if self.tables.cursor(row, rank).map(|c| c.applied) == Some(target_seq) {
                return;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(
            self.tables.cursor(row, rank).map(|c| c.applied),
            Some(target_seq),
            "rank {rank} cursor never reached sequence {target_seq}"
        );
    }

    fn assert_blocks(&self, row: WorkerId, rank: u16, expected_ids: &[u32]) {
        assert_eq!(
            self.tables.indexed_blocks(row, rank),
            expected_ids.len(),
            "rank {rank} indexed block count mismatch for expected {expected_ids:?}"
        );
        for &id in expected_ids {
            assert!(
                self.tables
                    .overlaps(MODEL, &[content_hash(id).0])
                    .contains(&(row, 1)),
                "expected block {id} on rank {rank}"
            );
        }
    }
}

fn ranked_snapshot(dp_rank: u16, seq: u64, index: u32, count: u32, blocks: &[u32]) -> KvEventBatch {
    let mut batch = snapshot_batch(
        seq,
        KvSnapshotChunk {
            index,
            count,
            blocks: u64::try_from(blocks.len()).unwrap_or(u64::MAX),
            unknown_before: 0,
        },
        blocks
            .iter()
            .map(|&id| stored_event(None, vec![kv_block(i64::from(id), id)]))
            .collect(),
    );
    batch.dp_rank = Some(i32::from(dp_rank));
    batch
}

fn ranked_delta(dp_rank: u16, seq: u64, id: u32) -> KvEventBatch {
    let mut batch = live_batch(
        seq,
        vec![stored_event(None, vec![kv_block(i64::from(id), id)])],
    );
    batch.dp_rank = Some(i32::from(dp_rank));
    batch
}

#[tokio::test(start_paused = true)]
async fn late_upper_rank_registration_requests_fresh_snapshot_and_restores_preexisting_blocks() {
    let (feed, mut bed) = LateRankBed::new();
    let rank0 = bed.upsert_rank(RANK0_URL, 0, 2).expect("rank 0 row");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        // Deliver rank 1's snapshot chunk ahead of rank 0's so rank 0 reaching seq 10 proves
        // rank 1's chunk was already processed and skipped while rank 1 was absent.
        tx1.send(Ok(ranked_snapshot(1, 10, 0, 2, &[1, 2])))
            .expect("send rank 1 initial snapshot chunk");
        tx1.send(Ok(ranked_snapshot(0, 10, 1, 2, &[3])))
            .expect("send rank 0 initial snapshot chunk");
        bed.wait_cursor(rank0, 0, 10).await;
        bed.assert_blocks(rank0, 0, &[3]);

        // Register upper rank 1 after the rank-0 stream already processed the initial snapshot.
        let rank1 = bed.upsert_rank(RANK1_URL, 1, 2).expect("rank 1 row");
        let _ = tx1.send(Ok(ranked_delta(1, 11, 4)));

        let resync = bed
            .next_subscribe()
            .await
            .expect("fresh snapshot after late upper-rank registration");
        assert_eq!(
            resync.start_seq, 0,
            "late upper-rank registration must reconnect from sequence 0 for a fresh snapshot"
        );
        let tx2 = resync.open_stream();

        tx2.send(Ok(ranked_snapshot(0, 11, 0, 2, &[3])))
            .expect("send rank 0 fresh snapshot chunk");
        tx2.send(Ok(ranked_snapshot(1, 11, 1, 2, &[1, 2])))
            .expect("send rank 1 fresh snapshot chunk");
        tx2.send(Ok(ranked_delta(1, 12, 4)))
            .expect("send rank 1 post-snapshot delta");
        bed.wait_cursor(rank0, 0, 11).await;
        bed.wait_cursor(rank1, 1, 12).await;

        bed.assert_blocks(rank0, 0, &[3]);
        bed.assert_blocks(rank1, 1, &[1, 2, 4]);
        assert_eq!(
            bed.tables.cursor(rank1, 1),
            Some(KvCursor {
                applied: 12,
                replay_pending: false,
                degraded: false,
                publisher_incarnation: 0,
            })
        );
        let rank0_worker = bed
            .objects
            .registry()
            .get_by_url(RANK0_URL)
            .expect("rank 0 worker");
        assert_eq!(
            rank0_worker
                .runtime_state()
                .and_then(|s| s.kv_event_totals())
                .map(|t| t.member_joined_resyncs),
            Some(1)
        );
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 0);
        assert!(
            bed.subscribes.try_recv().is_err(),
            "no third subscribe should follow the fresh snapshot"
        );

        stop.send_replace(true);
        drop(tx2);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}

#[tokio::test(start_paused = true)]
async fn late_upper_rank_registration_requests_fresh_snapshot_without_waiting_for_delta() {
    let (feed, mut bed) = LateRankBed::new();
    let rank0 = bed.upsert_rank(RANK0_URL, 0, 2).expect("rank 0 row");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        tx1.send(Ok(ranked_snapshot(1, 10, 0, 2, &[1, 2])))
            .expect("send rank 1 initial snapshot chunk");
        tx1.send(Ok(ranked_snapshot(0, 10, 1, 2, &[3])))
            .expect("send rank 0 initial snapshot chunk");
        bed.wait_cursor(rank0, 0, 10).await;

        let rank1 = bed.upsert_rank(RANK1_URL, 1, 2).expect("rank 1 row");

        let resync = bed
            .next_subscribe()
            .await
            .expect("fresh snapshot on idle stream after late upper-rank registration");
        assert_eq!(resync.start_seq, 0);
        let tx2 = resync.open_stream();

        tx2.send(Ok(ranked_snapshot(0, 10, 0, 2, &[3])))
            .expect("send rank 0 fresh snapshot chunk");
        tx2.send(Ok(ranked_snapshot(1, 10, 1, 2, &[1, 2])))
            .expect("send rank 1 fresh snapshot chunk");
        bed.wait_cursor(rank1, 1, 10).await;
        bed.assert_blocks(rank0, 0, &[3]);
        bed.assert_blocks(rank1, 1, &[1, 2]);

        stop.send_replace(true);
        drop(tx2);
        drop(tx1);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}

#[tokio::test(start_paused = true)]
async fn simultaneous_upper_rank_registration_triggers_no_spurious_resync() {
    // Case 1: both ranks registered before the stream starts.
    let (feed, mut bed) = LateRankBed::new();
    let rank0 = bed.upsert_rank(RANK0_URL, 0, 2).expect("rank 0 row");
    let rank1 = bed.upsert_rank(RANK1_URL, 1, 2).expect("rank 1 row");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        tx1.send(Ok(ranked_snapshot(0, 10, 0, 2, &[3])))
            .expect("send rank 0 snapshot");
        tx1.send(Ok(ranked_snapshot(1, 10, 1, 2, &[1, 2])))
            .expect("send rank 1 snapshot");
        tx1.send(Ok(ranked_delta(0, 11, 5)))
            .expect("send rank 0 delta");
        tx1.send(Ok(ranked_delta(1, 11, 4)))
            .expect("send rank 1 delta");
        bed.wait_cursor(rank0, 0, 11).await;
        bed.wait_cursor(rank1, 1, 11).await;

        // Re-upserting rank 1 in place (relabel) must also not trigger a resync.
        let mut relabeled = bed.objects.read_row(rank1).expect("rank 1 row").facts;
        relabeled.labels.insert("zone".into(), "a".into());
        assert!(bed
            .objects
            .upsert(&bed.store, relabeled, Registrant::Control)
            .is_some());

        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(
            bed.subscribes.try_recv().is_err(),
            "simultaneous registration must not trigger a spurious resync"
        );
        bed.assert_blocks(rank0, 0, &[3, 5]);
        bed.assert_blocks(rank1, 1, &[1, 2, 4]);
        let rank0_worker = bed
            .objects
            .registry()
            .get_by_url(RANK0_URL)
            .expect("rank 0 worker");
        assert_eq!(
            rank0_worker
                .runtime_state()
                .and_then(|s| s.kv_event_totals())
                .map(|t| t.member_joined_resyncs),
            Some(0)
        );

        stop.send_replace(true);
        drop(tx1);
    };

    tokio::join!(biased; feed.run(stopped), driver);

    // Case 2: rank 1 registers after rank 0's stream opens, before the initial snapshot arrives.
    let (feed, mut bed) = LateRankBed::new();
    let rank0 = bed.upsert_rank(RANK0_URL, 0, 2).expect("rank 0 row");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        let rank1 = bed.upsert_rank(RANK1_URL, 1, 2).expect("rank 1 row");
        tx1.send(Ok(ranked_snapshot(0, 10, 0, 2, &[3])))
            .expect("send rank 0 snapshot");
        tx1.send(Ok(ranked_snapshot(1, 10, 1, 2, &[1, 2])))
            .expect("send rank 1 snapshot");
        bed.wait_cursor(rank0, 0, 10).await;
        bed.wait_cursor(rank1, 1, 10).await;

        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(
            bed.subscribes.try_recv().is_err(),
            "upper rank registered before initial snapshot must not trigger a spurious resync"
        );
        bed.assert_blocks(rank0, 0, &[3]);
        bed.assert_blocks(rank1, 1, &[1, 2]);

        stop.send_replace(true);
        drop(tx1);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}

#[tokio::test]
async fn live_only_late_upper_rank_keeps_healthy_blocks_and_marks_late_rank_degraded() {
    let (feed, mut bed) = LateRankBed::new();
    let rank0 = bed.upsert_rank(RANK0_URL, 0, 2).expect("rank 0 row");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        tx1.send(Ok(ranked_delta(1, 1, 1)))
            .expect("send rank 1 live delta before registration");
        tx1.send(Ok(ranked_delta(0, 1, 3)))
            .expect("send rank 0 live delta");
        bed.wait_cursor(rank0, 0, 1).await;
        bed.assert_blocks(rank0, 0, &[3]);

        let rank1 = bed.upsert_rank(RANK1_URL, 1, 2).expect("rank 1 row");
        assert!(
            bed.subscribes.try_recv().is_err(),
            "a stream that served no snapshot is not reconnected for a late rank"
        );
        bed.assert_blocks(rank0, 0, &[3]);
        assert_eq!(
            bed.tables.lane_metrics().get(&rank1),
            Some(&(0, true)),
            "late upper rank on live-only relay must be marked degraded immediately"
        );

        tx1.send(Ok(ranked_delta(0, 2, 5)))
            .expect("send rank 0 follow-up delta on retained stream");
        tx1.send(Ok(ranked_delta(1, 2, 4)))
            .expect("send rank 1 follow-up delta on retained stream");
        bed.wait_cursor(rank0, 0, 2).await;
        bed.wait_cursor(rank1, 1, 2).await;

        bed.assert_blocks(rank0, 0, &[3, 5]);
        bed.assert_blocks(rank1, 1, &[4]);
        assert_eq!(
            bed.tables.cursor(rank0, 0),
            Some(KvCursor {
                applied: 2,
                replay_pending: false,
                degraded: false,
                publisher_incarnation: 0,
            })
        );
        assert_eq!(
            bed.tables.cursor(rank1, 1),
            Some(KvCursor {
                applied: 2,
                replay_pending: false,
                degraded: true,
                publisher_incarnation: 0,
            }),
            "late rank on live-only stream must remain degraded until an authoritative rebuild"
        );
        assert_eq!(bed.tables.lane_metrics().get(&rank1), Some(&(1, true)));
        let rank0_worker = bed
            .objects
            .registry()
            .get_by_url(RANK0_URL)
            .expect("rank 0 worker");
        assert_eq!(
            rank0_worker
                .runtime_state()
                .and_then(|s| s.kv_event_totals())
                .map(|t| t.member_joined_resyncs),
            Some(0)
        );
        assert!(bed.subscribes.try_recv().is_err());

        stop.send_replace(true);
        drop(tx1);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}

#[tokio::test]
async fn late_rank_resync_with_silent_rank_zero_preserves_incarnation_across_publisher_restart() {
    let (feed, mut bed) = LateRankBed::new();
    let rank0 = bed.upsert_rank(RANK0_URL, 0, 3).expect("rank 0 row");
    let rank1 = bed.upsert_rank(RANK1_URL, 1, 3).expect("rank 1 row");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!((initial.start_seq, initial.publisher_incarnation), (0, 0));
        let tx1 = initial.open_stream();

        let mut chunk1 = ranked_snapshot(1, 10, 0, 2, &[1]);
        chunk1.publisher_incarnation = 77;
        let mut chunk2 = ranked_snapshot(2, 10, 1, 2, &[2]);
        chunk2.publisher_incarnation = 77;
        tx1.send(Ok(chunk1)).expect("send rank 1 snapshot chunk");
        tx1.send(Ok(chunk2))
            .expect("send rank 2 snapshot chunk before registration");
        bed.wait_cursor(rank1, 1, 10).await;
        bed.assert_blocks(rank1, 1, &[1]);
        assert_eq!(bed.tables.cursor(rank0, 0), None, "rank 0 stays silent");

        let rank2 = bed.upsert_rank(RANK2_URL, 2, 3).expect("rank 2 row");
        let reconnect = bed
            .next_subscribe()
            .await
            .expect("late rank 2 must trigger a reconnect");
        assert_eq!(
            (reconnect.start_seq, reconnect.publisher_incarnation),
            (0, 77),
            "block-retaining resync must carry observed publisher incarnation when rank 0 is silent"
        );
        // Simulate a restarted relay with a new incarnation that has not relayed anything yet.
        reconnect.refuse(tonic::Status::out_of_range("publisher restarted"));

        let fresh = bed
            .next_subscribe()
            .await
            .expect("OutOfRange must retry from (0, 0)");
        assert_eq!((fresh.start_seq, fresh.publisher_incarnation), (0, 0));
        let tx3 = fresh.open_stream();

        let mut live_rank2 = ranked_delta(2, 1, 9);
        live_rank2.publisher_incarnation = 99;
        tx3.send(Ok(live_rank2))
            .expect("send rank 2 live delta on new incarnation");
        bed.wait_cursor(rank2, 2, 1).await;
        bed.assert_blocks(rank1, 1, &[]);
        bed.assert_blocks(rank2, 2, &[9]);

        stop.send_replace(true);
        drop((tx1, tx3));
    };

    tokio::join!(biased; feed.run(stopped), driver);
}
