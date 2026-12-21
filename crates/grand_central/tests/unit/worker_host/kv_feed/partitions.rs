use std::{
    collections::HashMap,
    convert::Infallible,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use async_trait::async_trait;
use kv_index::{
    salt::{content_hash_with_seed, namespace_seed},
    ContentHash, ReferenceIndexer, SequenceHash, StoredBlock,
};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use smg_worker::{
    common_proto::{
        kv_cache_event::Data, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared,
        KvCacheEvent, KvEventBatch, KvSnapshotChunk, SubscribeKvEventsRequest,
    },
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    kv_events::{
        port::{KvCursor, ResyncReason},
        KV_RESYNC_REASONS,
    },
    registry::WorkerRegistry,
    worker::{ProfileOptions, RuntimeType, WorkerLoadResponse},
};
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::{timeout, Instant},
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{
    body::Body,
    codegen::{http, BoxFuture, Service},
    server::ServerStreamingService,
    Request, Response, Status, Streaming,
};
use tonic_prost::ProstCodec;

use super::KvFeed;
use crate::{
    engine::{
        view::{WireModes, WorkerId},
        CacheIndexes as _,
    },
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{kv_tables::KvSummary, EventIndexes, KvTables, Members, Objects, SentTrees},
};

const MODEL: &str = "m";
const WORKER_URL: &str = "grpc://127.0.0.1:41001";
const BLOCK_SIZE: u32 = 4;
const MAX_BACKOFF_WITH_JITTER: Duration = Duration::from_millis(7_500);
const WAIT_BOUND: Duration = Duration::from_secs(120);

type BatchTx = mpsc::UnboundedSender<Result<KvEventBatch, Status>>;
type BatchStream = UnboundedReceiverStream<Result<KvEventBatch, Status>>;

#[derive(Clone, Copy, Debug)]
struct SubscribeCall {
    start_seq: u64,
    at: Instant,
}

enum EngineResponse {
    Stream(BatchStream),
    Refuse(Status),
}

struct PendingSubscribe {
    start_seq: u64,
    reply: oneshot::Sender<EngineResponse>,
}

impl PendingSubscribe {
    fn open_stream(self) -> BatchTx {
        let (tx, rx) = mpsc::unbounded_channel();
        let _ = self
            .reply
            .send(EngineResponse::Stream(UnboundedReceiverStream::new(rx)));
        tx
    }

    fn refuse(self, status: Status) {
        let _ = self.reply.send(EngineResponse::Refuse(status));
    }
}

#[derive(Clone, Debug)]
struct FakeEngine {
    subscribes: mpsc::UnboundedSender<PendingSubscribe>,
}

impl FakeEngine {
    fn channel() -> (Self, mpsc::UnboundedReceiver<PendingSubscribe>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { subscribes: tx }, rx)
    }

    async fn subscribe(
        &self,
        request: SubscribeKvEventsRequest,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        let path = http::uri::PathAndQuery::from_static("/fake.Engine/SubscribeKvEvents");
        let codec = ProstCodec::<SubscribeKvEventsRequest, KvEventBatch>::default();
        tonic::client::Grpc::new(Joined(self.clone()))
            .server_streaming(Request::new(request), path, codec)
            .await
            .map(Response::into_inner)
    }
}

#[derive(Clone)]
struct Joined(FakeEngine);

impl Service<http::Request<Body>> for Joined {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<Body>) -> Self::Future {
        let answer = Answer(self.0.clone());
        Box::pin(async move {
            let codec = ProstCodec::<KvEventBatch, SubscribeKvEventsRequest>::default();
            Ok(tonic::server::Grpc::new(codec)
                .server_streaming(answer, request)
                .await)
        })
    }
}

struct Answer(FakeEngine);

impl ServerStreamingService<SubscribeKvEventsRequest> for Answer {
    type Response = KvEventBatch;
    type ResponseStream = BatchStream;
    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;

    fn call(&mut self, request: Request<SubscribeKvEventsRequest>) -> Self::Future {
        let engine = self.0.clone();
        Box::pin(async move {
            let start_seq = request.into_inner().start_sequence_number;
            let (reply_tx, reply_rx) = oneshot::channel();
            if engine
                .subscribes
                .send(PendingSubscribe {
                    start_seq,
                    reply: reply_tx,
                })
                .is_err()
            {
                return Err(Status::unavailable("partition harness closed"));
            }
            match reply_rx.await {
                Ok(EngineResponse::Stream(stream)) => Ok(Response::new(stream)),
                Ok(EngineResponse::Refuse(status)) => Err(status),
                Err(_) => Err(Status::unavailable("partition harness cancelled subscribe")),
            }
        })
    }
}

#[async_trait]
impl EngineConnection for FakeEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Err(Status::unavailable("unused in feed test"))
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe(SubscribeKvEventsRequest {
            start_sequence_number: start_seq,
            ..Default::default()
        })
        .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        Err(Status::unimplemented("load stream unused"))
    }
}

#[async_trait]
impl EngineConnector for FakeEngine {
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

struct PartitionBed {
    tables: Arc<KvTables>,
    objects: Arc<Objects<Members>>,
    indexes: EventIndexes<Members>,
    subscribes: mpsc::UnboundedReceiver<PendingSubscribe>,
    row: WorkerId,
}

impl PartitionBed {
    fn new() -> Option<(KvFeed<Members>, Self)> {
        let store = MemoryStore::new();
        let tables = Arc::new(KvTables::default());
        let trees = Arc::new(SentTrees::default());
        let (engine, subscribes) = FakeEngine::channel();
        let registry = Arc::new(WorkerRegistry::new());
        let objects = Arc::new(
            Objects::new(registry)
                .with_connector(Arc::new(engine))
                .with_host_local_unchecked()
                .with_kv_tables(Arc::clone(&tables))
                .with_sent_trees(Arc::clone(&trees)),
        );
        let indexes = EventIndexes::new(Arc::clone(&tables), &objects, trees);
        let feed = KvFeed::new(Arc::clone(&objects));
        let row = objects
            .upsert(
                &store,
                WorkerFacts {
                    key: WORKER_URL.to_owned(),
                    engine: WORKER_URL.to_owned(),
                    incarnation: 1,
                    models: vec![MODEL.to_owned()],
                    wire_modes: WireModes::GRPC,
                    dp_size: 1,
                    signals: Signals {
                        events: true,
                        ..Signals::default()
                    },
                    ..WorkerFacts::default()
                },
                Registrant::Control,
            )?
            .id();
        Some((
            feed,
            Self {
                tables,
                objects,
                indexes,
                subscribes,
                row,
            },
        ))
    }

    async fn next_subscribe(&mut self) -> Result<PendingSubscribe, &'static str> {
        timeout(WAIT_BOUND, self.subscribes.recv())
            .await
            .map_err(|_| "collector did not subscribe within virtual wait bound")?
            .ok_or("subscribe channel closed unexpectedly")
    }

    async fn wait_applied(&self, expected_seq: u64) {
        for _ in 0..1_024 {
            if self
                .tables
                .cursor(self.row, 0)
                .is_some_and(|cursor| cursor.applied == expected_seq)
            {
                return;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(
            self.tables.cursor(self.row, 0).map(|cursor| cursor.applied),
            Some(expected_seq),
            "cursor did not reach sequence {expected_seq}"
        );
    }

    fn routing_depth(&self, hashes: &[u64]) -> u32 {
        let Some(index) = self.indexes.index(MODEL) else {
            return 0;
        };
        let Some(worker) = index.worker_number(WORKER_URL) else {
            return 0;
        };
        let mut kept = Vec::new();
        index.deepest_into(
            hashes,
            BLOCK_SIZE,
            &[1_u64 << worker],
            1,
            &mut |_| 0,
            &mut kept,
        );
        kept.first().map_or(0, |&(_, depth)| depth)
    }

    fn assert_matches_reference(&self, reference: &ReferenceIndexer, probes: &[&[u32]]) {
        let expected_blocks = reference.worker_block_count(0);
        assert_eq!(self.tables.indexed_blocks(self.row, 0), expected_blocks);
        assert_eq!(
            self.tables.index_entries(),
            [(MODEL.into(), expected_blocks)]
        );
        for probe in probes {
            let content_hashes: Vec<ContentHash> =
                probe.iter().map(|&id| content_hash_for(id)).collect();
            let raw_hashes: Vec<u64> = content_hashes.iter().map(|hash| hash.0).collect();
            let expected_depth = reference
                .find_matches(&content_hashes)
                .get(&0)
                .copied()
                .unwrap_or(0);
            let expected_overlaps = if expected_depth > 0 {
                vec![(self.row, expected_depth)]
            } else {
                Vec::new()
            };
            assert_eq!(
                self.tables.overlaps(MODEL, &raw_hashes),
                expected_overlaps,
                "KvTables::overlaps mismatch for probe {probe:?}"
            );
            assert_eq!(
                self.routing_depth(&raw_hashes),
                expected_depth,
                "EventIndexes routing_depth mismatch for probe {probe:?}"
            );
        }
    }

    fn assert_lane_state(&self, applied: u64, blocks: usize, degraded: bool) {
        let (live, resyncing) = if degraded { (0, 1) } else { (1, 0) };
        let expected_blocks = u64::try_from(blocks).unwrap_or(u64::MAX);
        assert_eq!(
            self.tables.cursor(self.row, 0),
            Some(KvCursor {
                applied,
                replay_pending: false,
                degraded,
            })
        );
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
        assert_eq!(
            self.tables.lane_metrics().get(&self.row),
            Some(&(blocks, degraded))
        );
    }
}

fn tokens_for(id: u32) -> [u32; BLOCK_SIZE as usize] {
    [id * 10, id * 10 + 1, id * 10 + 2, id * 10 + 3]
}

fn content_hash_for(id: u32) -> ContentHash {
    content_hash_with_seed(&tokens_for(id), namespace_seed(None, None))
}

fn kv_block(block_hash: i64, id: u32) -> KvBlock {
    KvBlock {
        block_hash,
        block_size: BLOCK_SIZE as i32,
        token_ids: tokens_for(id).to_vec(),
        ..KvBlock::default()
    }
}

fn stored_event(parent: Option<i64>, blocks: Vec<KvBlock>) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Stored(KvBlocksStored {
            parent_block_hash: parent,
            blocks,
            ..KvBlocksStored::default()
        })),
        ..KvCacheEvent::default()
    }
}

fn removed_event(block_hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Removed(KvBlocksRemoved {
            block_hashes: block_hashes.to_vec(),
            ..KvBlocksRemoved::default()
        })),
        ..KvCacheEvent::default()
    }
}

fn cleared_event() -> KvCacheEvent {
    KvCacheEvent {
        data: Some(Data::Cleared(KvCacheCleared::default())),
        ..KvCacheEvent::default()
    }
}

fn live_batch(sequence_number: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number,
        dp_rank: Some(0),
        events,
        ..KvEventBatch::default()
    }
}

fn snapshot_batch(
    sequence_number: u64,
    index: u32,
    count: u32,
    blocks: u64,
    unknown_before: u64,
    events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    KvEventBatch {
        sequence_number,
        dp_rank: Some(0),
        events,
        snapshot: Some(KvSnapshotChunk {
            index,
            count,
            blocks,
            unknown_before,
        }),
        ..KvEventBatch::default()
    }
}

fn send_and_mirror(
    tx: &BatchTx,
    reference: &mut ReferenceIndexer,
    batch: KvEventBatch,
) -> Result<(), &'static str> {
    let seed = namespace_seed(None, None);
    for event in &batch.events {
        match event.data.as_ref() {
            Some(Data::Stored(stored)) => {
                let blocks: Vec<StoredBlock> = stored
                    .blocks
                    .iter()
                    .map(|block| StoredBlock {
                        seq_hash: SequenceHash::from(block.block_hash),
                        content_hash: content_hash_with_seed(&block.token_ids, seed),
                    })
                    .collect();
                let parent = stored.parent_block_hash.map(SequenceHash::from);
                reference
                    .apply_stored(0, &blocks, parent)
                    .map_err(|_| "reference store failed")?;
            }
            Some(Data::Removed(removed)) => {
                let hashes: Vec<SequenceHash> = removed
                    .block_hashes
                    .iter()
                    .copied()
                    .map(SequenceHash::from)
                    .collect();
                reference.apply_removed(0, &hashes);
            }
            Some(Data::Cleared(_)) => reference.apply_cleared(0),
            None => {}
        }
    }
    tx.send(Ok(batch)).map_err(|_| "send batch failed")
}

fn metric_value(handle: &PrometheusHandle, name: &str, labels: &[&str]) -> Option<f64> {
    let worker = format!("worker=\"{WORKER_URL}\"");
    let open = format!("{name}{{");
    handle.render().lines().find_map(|line| {
        let (series, value) = line.rsplit_once(' ')?;
        let matches = series.starts_with(&open)
            && series.contains(&worker)
            && labels.iter().all(|label| series.contains(label));
        matches.then(|| value.parse().ok()).flatten()
    })
}

fn runtime_resync_count(objects: &Objects<Members>, reason: ResyncReason) -> Option<u64> {
    let slot = KV_RESYNC_REASONS
        .iter()
        .position(|&candidate| candidate == reason)?;
    let worker = objects.registry().get_by_url(WORKER_URL)?;
    let totals = worker.runtime_state()?.kv_event_totals()?;
    Some(totals.resyncs[slot])
}

fn backoff_gaps(partition_start: Instant, calls: &[SubscribeCall]) -> Vec<Duration> {
    let mut prev = partition_start;
    calls
        .iter()
        .map(|call| {
            let gap = call.at.duration_since(prev);
            prev = call.at;
            gap
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn five_second_partition_recovers_replayed_blocks_without_phantoms_or_degradation() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let series = recorder.handle();
    let _recording = metrics::set_default_local_recorder(&recorder);

    let (feed, mut bed) = PartitionBed::new().expect("worker registration succeeds");
    let (stop, stopped) = watch::channel(false);
    let mut reference = ReferenceIndexer::new();
    let probes: &[&[u32]] = &[&[1, 2], &[3, 4], &[1], &[2], &[3], &[4], &[3, 5], &[6]];

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        send_and_mirror(
            &tx1,
            &mut reference,
            live_batch(
                1,
                vec![stored_event(None, vec![kv_block(101, 1), kv_block(102, 2)])],
            ),
        )
        .expect("send batch 1");
        send_and_mirror(
            &tx1,
            &mut reference,
            live_batch(
                2,
                vec![stored_event(None, vec![kv_block(201, 3), kv_block(202, 4)])],
            ),
        )
        .expect("send batch 2");
        send_and_mirror(
            &tx1,
            &mut reference,
            live_batch(3, vec![removed_event(&[202])]),
        )
        .expect("send batch 3");
        bed.wait_applied(3).await;
        bed.assert_matches_reference(&reference, probes);

        let partition_start = Instant::now();
        let partition_end = partition_start + Duration::from_secs(5);
        tx1.send(Err(Status::unavailable("stream broken during partition")))
            .expect("inject stream cut");

        let mut reconnects = Vec::new();
        let tx2 = loop {
            let call = bed.next_subscribe().await.expect("reconnect subscribe");
            let now = Instant::now();
            reconnects.push(SubscribeCall {
                start_seq: call.start_seq,
                at: now,
            });
            if now < partition_end {
                call.refuse(Status::unavailable("network partition"));
            } else {
                break call.open_stream();
            }
        };

        assert!(
            reconnects.len() >= 4,
            "expected repeated reconnect attempts across 5s partition, got {reconnects:?}"
        );
        assert!(reconnects.iter().all(|call| call.start_seq == 3));
        let gaps = backoff_gaps(partition_start, &reconnects);
        let max_gap = gaps.iter().copied().max().unwrap_or_default();
        assert!(
            gaps[0] < Duration::from_secs(1),
            "initial gap too large: {gaps:?}"
        );
        assert!(
            max_gap >= Duration::from_secs(1),
            "expected backoff growth during 5s partition, got {gaps:?}"
        );
        assert!(
            gaps.iter().all(|&gap| gap <= MAX_BACKOFF_WITH_JITTER),
            "backoff exceeded cap headroom: {gaps:?}"
        );
        let healed_after = reconnects
            .last()
            .expect("healed call")
            .at
            .duration_since(partition_start);
        assert!(healed_after >= Duration::from_secs(5));
        assert!(healed_after < Duration::from_secs(12));

        send_and_mirror(
            &tx2,
            &mut reference,
            live_batch(4, vec![removed_event(&[102])]),
        )
        .expect("send batch 4");
        send_and_mirror(
            &tx2,
            &mut reference,
            live_batch(5, vec![stored_event(Some(201), vec![kv_block(203, 5)])]),
        )
        .expect("send batch 5");
        send_and_mirror(
            &tx2,
            &mut reference,
            live_batch(6, vec![stored_event(None, vec![kv_block(301, 6)])]),
        )
        .expect("send batch 6");
        bed.wait_applied(6).await;

        bed.assert_matches_reference(&reference, probes);
        bed.assert_lane_state(6, 4, false);
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 0);
        assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 0);
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(4.0));
        assert_eq!(
            metric_value(
                &series,
                "smg_kv_event_stream_errors_total",
                &["error=\"unavailable\""],
            ),
            Some(1.0)
        );

        stop.send_replace(true);
        drop(tx2);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}

#[tokio::test(start_paused = true)]
async fn sixty_second_partition_resyncs_expired_cursor_from_degraded_partial_to_clean_snapshot() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let series = recorder.handle();
    let _recording = metrics::set_default_local_recorder(&recorder);

    let (feed, mut bed) = PartitionBed::new().expect("worker registration succeeds");
    let (stop, stopped) = watch::channel(false);
    let mut reference = ReferenceIndexer::new();
    let probes: &[&[u32]] = &[
        &[1, 2],
        &[3, 4],
        &[3, 5],
        &[6, 7],
        &[6],
        &[8, 9, 10],
        &[1],
        &[4],
        &[7],
        &[8],
    ];

    let driver = async {
        let initial = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!(initial.start_seq, 0);
        let tx1 = initial.open_stream();

        send_and_mirror(
            &tx1,
            &mut reference,
            live_batch(
                1,
                vec![stored_event(None, vec![kv_block(101, 1), kv_block(102, 2)])],
            ),
        )
        .expect("send batch 1");
        send_and_mirror(
            &tx1,
            &mut reference,
            live_batch(2, vec![stored_event(None, vec![kv_block(201, 3)])]),
        )
        .expect("send batch 2");
        send_and_mirror(
            &tx1,
            &mut reference,
            live_batch(3, vec![stored_event(Some(201), vec![kv_block(202, 4)])]),
        )
        .expect("send batch 3");
        bed.wait_applied(3).await;
        bed.assert_matches_reference(&reference, probes);

        let partition_start = Instant::now();
        let partition_end = partition_start + Duration::from_secs(60);
        tx1.send(Err(Status::unavailable("stream lost during partition")))
            .expect("inject stream cut");

        let mut partition_attempts = Vec::new();
        loop {
            let call = bed.next_subscribe().await.expect("partition subscribe");
            let now = Instant::now();
            partition_attempts.push(SubscribeCall {
                start_seq: call.start_seq,
                at: now,
            });
            if now < partition_end {
                call.refuse(Status::unavailable("network partition"));
            } else {
                call.refuse(Status::out_of_range("replay cursor expired"));
                break;
            }
        }

        let zero_call = bed.next_subscribe().await.expect("zero-cursor subscribe");
        assert_eq!(zero_call.start_seq, 0);
        assert!(partition_attempts.iter().all(|call| call.start_seq == 3));
        assert!(
            partition_attempts.len() >= 12,
            "expected continuous retries across 60s partition, got {partition_attempts:?}"
        );
        let gaps = backoff_gaps(partition_start, &partition_attempts);
        assert!(
            gaps[0] < Duration::from_secs(1),
            "initial gap too large: {gaps:?}"
        );
        assert!(
            gaps.iter().all(|&gap| gap <= MAX_BACKOFF_WITH_JITTER),
            "backoff exceeded cap headroom: {gaps:?}"
        );
        assert!(
            gaps.iter()
                .filter(|&&gap| gap >= Duration::from_secs(2))
                .count()
                >= 6,
            "expected steady capped backoff intervals across 60s partition, got {gaps:?}"
        );
        let healed_after = partition_attempts
            .last()
            .expect("healed call")
            .at
            .duration_since(partition_start);
        assert!(healed_after >= Duration::from_secs(60));
        assert!(healed_after < Duration::from_secs(70));

        // OutOfRange resync clears pre-partition blocks synchronously before the zero-cursor stream opens.
        reference.apply_cleared(0);
        bed.assert_matches_reference(&reference, probes);
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 1);
        assert_eq!(bed.tables.cursor(bed.row, 0), Some(KvCursor::default()));
        assert_eq!(
            metric_value(
                &series,
                "smg_kv_event_resyncs_total",
                &["reason=\"out_of_range\""],
            ),
            Some(1.0)
        );
        let tx2 = zero_call.open_stream();

        send_and_mirror(
            &tx2,
            &mut reference,
            snapshot_batch(
                499,
                0,
                2,
                3,
                12,
                vec![
                    cleared_event(),
                    stored_event(None, vec![kv_block(201, 3), kv_block(203, 5)]),
                ],
            ),
        )
        .expect("send partial snapshot chunk 0");
        send_and_mirror(
            &tx2,
            &mut reference,
            snapshot_batch(
                500,
                1,
                2,
                3,
                12,
                vec![stored_event(None, vec![kv_block(301, 6)])],
            ),
        )
        .expect("send partial snapshot chunk 1");
        send_and_mirror(
            &tx2,
            &mut reference,
            live_batch(501, vec![stored_event(Some(301), vec![kv_block(302, 7)])]),
        )
        .expect("send post-partial live batch");
        bed.wait_applied(501).await;

        bed.assert_matches_reference(&reference, probes);
        bed.assert_lane_state(501, 4, true);
        assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 1);
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(4.0));
        assert_eq!(
            metric_value(
                &series,
                "smg_kv_event_resyncs_total",
                &["reason=\"snapshot\""],
            ),
            Some(1.0)
        );
        assert_eq!(
            runtime_resync_count(&bed.objects, ResyncReason::OutOfRange),
            Some(1)
        );
        assert_eq!(
            runtime_resync_count(&bed.objects, ResyncReason::Snapshot),
            Some(1)
        );

        tx2.send(Err(Status::unavailable("relay restart for clean snapshot")))
            .expect("trigger second resync");
        let expired_call = bed.next_subscribe().await.expect("second reconnect");
        assert_eq!(expired_call.start_seq, 501);
        expired_call.refuse(Status::out_of_range("fresh snapshot required"));

        let clean_zero = bed
            .next_subscribe()
            .await
            .expect("clean zero-cursor subscribe");
        assert_eq!(clean_zero.start_seq, 0);
        reference.apply_cleared(0);
        bed.assert_matches_reference(&reference, probes);
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 2);
        let tx3 = clean_zero.open_stream();

        send_and_mirror(
            &tx3,
            &mut reference,
            snapshot_batch(
                899,
                0,
                2,
                3,
                0,
                vec![
                    cleared_event(),
                    stored_event(None, vec![kv_block(301, 6)]),
                    stored_event(None, vec![kv_block(401, 8)]),
                ],
            ),
        )
        .expect("send complete snapshot chunk 0");
        send_and_mirror(
            &tx3,
            &mut reference,
            snapshot_batch(
                900,
                1,
                2,
                3,
                0,
                vec![stored_event(Some(401), vec![kv_block(402, 9)])],
            ),
        )
        .expect("send complete snapshot chunk 1");
        send_and_mirror(
            &tx3,
            &mut reference,
            live_batch(901, vec![stored_event(Some(402), vec![kv_block(403, 10)])]),
        )
        .expect("send post-complete live batch");
        bed.wait_applied(901).await;

        bed.assert_matches_reference(&reference, probes);
        bed.assert_lane_state(901, 4, false);
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 2);
        assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 2);
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(4.0));
        assert_eq!(
            metric_value(
                &series,
                "smg_kv_event_resyncs_total",
                &["reason=\"out_of_range\""],
            ),
            Some(2.0)
        );
        assert_eq!(
            metric_value(
                &series,
                "smg_kv_event_resyncs_total",
                &["reason=\"snapshot\""],
            ),
            Some(2.0)
        );
        assert_eq!(
            runtime_resync_count(&bed.objects, ResyncReason::OutOfRange),
            Some(2)
        );
        assert_eq!(
            runtime_resync_count(&bed.objects, ResyncReason::Snapshot),
            Some(2)
        );
        assert_eq!(
            metric_value(
                &series,
                "smg_kv_event_stream_errors_total",
                &["error=\"unavailable\""],
            ),
            Some(2.0)
        );

        stop.send_replace(true);
        drop(tx3);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}
