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
    common_proto::{kv_cache_event::Data, KvEventBatch, KvSnapshotChunk, SubscribeKvEventsRequest},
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

use super::{
    assert_lane_state, content_hash, kv_block, live_batch, removed_event, snapshot_batch,
    stored_event, wait_applied, KvFeed, BLOCK_SIZE,
};
use crate::{
    engine::{
        view::{WireModes, WorkerId},
        CacheIndexes as _,
    },
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{EventIndexes, KvTables, Members, Objects, SentTrees},
};

const MODEL: &str = "m";
const WORKER_URL: &str = "grpc://127.0.0.1:41001";
const RECONNECT_INITIAL_STEP: Duration = Duration::from_millis(100);
const RECONNECT_FLOOR: Duration = Duration::from_millis(50);
const RECONNECT_CAP: Duration = Duration::from_secs(5);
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
    publisher_incarnation: u64,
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
            let req = request.into_inner();
            let (reply_tx, reply_rx) = oneshot::channel();
            if engine
                .subscribes
                .send(PendingSubscribe {
                    start_seq: req.start_sequence_number,
                    publisher_incarnation: req.publisher_incarnation,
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
        self.subscribe_kv_events_at(start_seq, 0).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe(SubscribeKvEventsRequest {
            start_sequence_number: start_seq,
            publisher_incarnation,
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
    ) -> Result<Arc<dyn EngineConnection>, smg_worker::worker::EngineConnectError> {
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
    store: MemoryStore,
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
                store,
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

    fn move_row(&self, url: &str) {
        let mut cut = self.objects.checkpoint(&self.store);
        for row in cut.rows.iter_mut().filter(|row| row.id == self.row) {
            url.clone_into(&mut row.facts.key);
            url.clone_into(&mut row.facts.engine);
        }
        assert!(self.objects.watch_from(&self.store, cut));
    }

    async fn tell(&self, feed: &KvFeed<Members>, url: &str) -> Option<()> {
        let registry = self.objects.registry();
        let (id, worker) = (registry.get_id_by_url(url)?, registry.get_by_url(url)?);
        feed.tell(&id, &worker).await;
        Some(())
    }

    async fn wait_applied(&self, expected_seq: u64) {
        wait_applied(&self.tables, self.row, expected_seq).await;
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
                probe.iter().map(|&id| content_hash(id)).collect();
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
        assert_lane_state(&self.tables, self.row, applied, blocks, degraded);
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

fn assert_jittered_backoff(gaps: &[Duration], min_attempts: usize, max_attempts: usize) {
    assert!(
        (min_attempts..=max_attempts).contains(&gaps.len()),
        "expected {min_attempts}..={max_attempts} reconnect attempts, got {}: {gaps:?}",
        gaps.len()
    );
    let mut step = RECONNECT_INITIAL_STEP;
    for (index, &gap) in gaps.iter().enumerate() {
        let floor = step / 2;
        assert!(
            gap >= floor && gap <= step,
            "reconnect gap {index} ({gap:?}) outside [{floor:?}, {step:?}]: {gaps:?}"
        );
        step = step.saturating_mul(2).min(RECONNECT_CAP);
    }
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
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(3.0));

        let partition_start = Instant::now();
        let partition_end = partition_start + Duration::from_secs(5);
        tx1.send(Err(Status::unavailable("stream broken during partition")))
            .expect("inject stream cut");

        let mut prev = partition_start;
        let mut reconnects = Vec::new();
        let tx2 = loop {
            let call = bed.next_subscribe().await.expect("reconnect subscribe");
            let now = Instant::now();
            assert!(
                now.duration_since(prev) >= RECONNECT_FLOOR,
                "reconnect attempt violated 50ms backoff floor: {:?}",
                now.duration_since(prev)
            );
            prev = now;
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

        assert!(reconnects.iter().all(|call| call.start_seq == 3));
        let gaps = backoff_gaps(partition_start, &reconnects);
        assert_jittered_backoff(&gaps, 6, 7);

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
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(4.0));

        let partition_start = Instant::now();
        let partition_end = partition_start + Duration::from_secs(60);
        tx1.send(Err(Status::unavailable("stream lost during partition")))
            .expect("inject stream cut");

        let mut prev = partition_start;
        let mut partition_attempts = Vec::new();
        let first_rejected_at = loop {
            let call = bed.next_subscribe().await.expect("partition subscribe");
            let now = Instant::now();
            assert!(
                now.duration_since(prev) >= RECONNECT_FLOOR,
                "partition reconnect violated 50ms backoff floor: {:?}",
                now.duration_since(prev)
            );
            prev = now;
            partition_attempts.push(SubscribeCall {
                start_seq: call.start_seq,
                at: now,
            });
            if now < partition_end {
                call.refuse(Status::unavailable("network partition"));
            } else {
                call.refuse(Status::out_of_range("replay cursor expired"));
                break now;
            }
        };

        let zero_call = bed.next_subscribe().await.expect("zero-cursor subscribe");
        let first_zero_cursor_at = Instant::now();
        assert_eq!(zero_call.start_seq, 0);
        assert_eq!(
            first_zero_cursor_at, first_rejected_at,
            "OutOfRange must resubscribe from cursor 0 immediately without backoff"
        );
        assert!(partition_attempts.iter().all(|call| call.start_seq == 3));
        let gaps = backoff_gaps(partition_start, &partition_attempts);
        assert_jittered_backoff(&gaps, 17, 29);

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
                KvSnapshotChunk {
                    index: 0,
                    count: 2,
                    blocks: 2,
                    unknown_before: 12,
                },
                vec![stored_event(None, vec![kv_block(201, 3)])],
            ),
        )
        .expect("send partial snapshot chunk 0");
        send_and_mirror(
            &tx2,
            &mut reference,
            snapshot_batch(
                500,
                KvSnapshotChunk {
                    index: 1,
                    count: 2,
                    blocks: 2,
                    unknown_before: 12,
                },
                vec![stored_event(None, vec![kv_block(301, 6)])],
            ),
        )
        .expect("send partial snapshot chunk 1");
        bed.wait_applied(500).await;
        bed.assert_matches_reference(&reference, probes);
        bed.assert_lane_state(500, 2, true);
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(2.0));

        send_and_mirror(
            &tx2,
            &mut reference,
            live_batch(501, vec![stored_event(Some(301), vec![kv_block(302, 7)])]),
        )
        .expect("send post-partial live batch");
        bed.wait_applied(501).await;

        bed.assert_matches_reference(&reference, probes);
        bed.assert_lane_state(501, 3, true);
        assert_eq!(bed.tables.resyncs(ResyncReason::Snapshot), 1);
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(3.0));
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
        let second_rejected_at = Instant::now();
        expired_call.refuse(Status::out_of_range("fresh snapshot required"));

        let clean_zero = bed
            .next_subscribe()
            .await
            .expect("clean zero-cursor subscribe");
        let second_zero_cursor_at = Instant::now();
        assert_eq!(clean_zero.start_seq, 0);
        assert_eq!(
            second_zero_cursor_at, second_rejected_at,
            "second OutOfRange must resubscribe from cursor 0 immediately without backoff"
        );
        reference.apply_cleared(0);
        bed.assert_matches_reference(&reference, probes);
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 2);
        let tx3 = clean_zero.open_stream();

        send_and_mirror(
            &tx3,
            &mut reference,
            snapshot_batch(
                899,
                KvSnapshotChunk {
                    index: 0,
                    count: 2,
                    blocks: 2,
                    unknown_before: 0,
                },
                vec![stored_event(None, vec![kv_block(301, 6)])],
            ),
        )
        .expect("send complete snapshot chunk 0");
        send_and_mirror(
            &tx3,
            &mut reference,
            snapshot_batch(
                900,
                KvSnapshotChunk {
                    index: 1,
                    count: 2,
                    blocks: 2,
                    unknown_before: 0,
                },
                vec![stored_event(None, vec![kv_block(401, 8)])],
            ),
        )
        .expect("send complete snapshot chunk 1");
        bed.wait_applied(900).await;
        bed.assert_matches_reference(&reference, probes);
        bed.assert_lane_state(900, 2, false);
        assert_eq!(metric_value(&series, "smg_kv_index_blocks", &[]), Some(2.0));

        send_and_mirror(
            &tx3,
            &mut reference,
            live_batch(
                901,
                vec![stored_event(
                    Some(401),
                    vec![kv_block(402, 9), kv_block(403, 10)],
                )],
            ),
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

#[tokio::test(start_paused = true)]
async fn publisher_incarnation_resumes_on_match_and_clears_old_life_on_restart() {
    let (feed, mut bed) = PartitionBed::new().expect("partition bed");
    let (stop, stopped) = watch::channel(false);

    let driver = async {
        // Life 1 (incarnation 101): store blocks 1..=3 across seq 1..=3.
        let sub1 = bed.next_subscribe().await.expect("initial subscribe");
        assert_eq!((sub1.start_seq, sub1.publisher_incarnation), (0, 0));
        let tx1 = sub1.open_stream();
        for seq in 1..=3_u64 {
            tx1.send(Ok(KvEventBatch {
                publisher_incarnation: 101,
                ..live_batch(
                    seq,
                    vec![stored_event(None, vec![kv_block(seq as i64, seq as u32)])],
                )
            }))
            .expect("send life 1 batch");
        }
        bed.wait_applied(3).await;
        assert_eq!(bed.tables.indexed_blocks(bed.row, 0), 3);

        // Drop stream without restart: reconnect echoes (3, 101) and resumes incrementally at 4.
        tx1.send(Err(Status::unavailable("blip"))).expect("drop");
        drop(tx1);
        tokio::time::advance(RECONNECT_CAP).await;

        let sub2 = bed.next_subscribe().await.expect("same-life reconnect");
        assert_eq!((sub2.start_seq, sub2.publisher_incarnation), (3, 101));
        let tx2 = sub2.open_stream();
        tx2.send(Ok(KvEventBatch {
            publisher_incarnation: 101,
            ..live_batch(4, vec![stored_event(None, vec![kv_block(4, 4)])])
        }))
        .expect("send resumed batch 4");
        bed.wait_applied(4).await;
        assert_eq!(bed.tables.indexed_blocks(bed.row, 0), 4);
        assert_eq!(bed.tables.resyncs(ResyncReason::OutOfRange), 0);
        assert_eq!(bed.tables.resyncs(ResyncReason::PublisherRestart), 0);

        // In-place restart (incarnation 202, already past cursor 4): server rejects (4, 101)
        // with OUT_OF_RANGE, collector clears all old-life blocks and resubscribes from (0, 0).
        tx2.send(Err(Status::unavailable("restarted in place")))
            .expect("drop for restart");
        drop(tx2);
        tokio::time::advance(RECONNECT_CAP).await;

        let sub3 = bed.next_subscribe().await.expect("post-restart reconnect");
        assert_eq!((sub3.start_seq, sub3.publisher_incarnation), (4, 101));
        sub3.refuse(Status::out_of_range("publisher incarnation mismatch"));

        let sub4 = bed.next_subscribe().await.expect("resubscribe from zero");
        assert_eq!((sub4.start_seq, sub4.publisher_incarnation), (0, 0));
        assert_eq!(
            bed.tables.indexed_blocks(bed.row, 0),
            0,
            "old-life blocks cleared before new-life snapshot arrives"
        );
        let tx4 = sub4.open_stream();
        tx4.send(Ok(KvEventBatch {
            publisher_incarnation: 202,
            ..snapshot_batch(
                10,
                KvSnapshotChunk {
                    index: 0,
                    count: 1,
                    blocks: 1,
                    unknown_before: 0,
                },
                vec![stored_event(None, vec![kv_block(200, 200)])],
            )
        }))
        .expect("send life 2 snapshot");
        bed.wait_applied(10).await;
        assert_eq!(bed.tables.indexed_blocks(bed.row, 0), 1);
        for old in 1..=4_u32 {
            assert_eq!(bed.routing_depth(&[content_hash(old).0]), 0);
        }
        assert_eq!(bed.routing_depth(&[content_hash(200).0]), 1);

        // Even if a server sends a contiguous batch of a third incarnation (303) without rejecting
        // first, RankCursor clears old blocks on incarnation mismatch.
        tx4.send(Ok(KvEventBatch {
            publisher_incarnation: 303,
            ..live_batch(11, vec![stored_event(None, vec![kv_block(300, 300)])])
        }))
        .expect("send life 3 batch");
        bed.wait_applied(11).await;
        assert_eq!(bed.tables.indexed_blocks(bed.row, 0), 1);
        assert_eq!(bed.routing_depth(&[content_hash(200).0]), 0);
        assert_eq!(bed.routing_depth(&[content_hash(300).0]), 1);
        assert_eq!(bed.tables.resyncs(ResyncReason::PublisherRestart), 1);
        assert_eq!(
            bed.tables.cursor(bed.row, 0),
            Some(KvCursor {
                applied: 11,
                publisher_incarnation: 303,
                replay_pending: false,
                degraded: false,
            })
        );

        stop.send_replace(true);
        drop(tx4);
    };

    tokio::join!(biased; feed.run(stopped), driver);
}

const MOVED_URL: &str = "grpc://127.0.0.1:41002";

#[tokio::test(start_paused = true)]
async fn an_engine_that_moves_inside_a_snapshot_is_asked_for_a_whole_one() {
    let (feed, mut bed) = PartitionBed::new().expect("partition bed");
    let sent = |index: u32| {
        let chunk = KvSnapshotChunk {
            index,
            count: 2,
            blocks: 2,
            unknown_before: 0,
        };
        let stored = stored_event(None, vec![kv_block(i64::from(index) + 1, index + 1)]);
        Ok(snapshot_batch(9 + u64::from(index), chunk, vec![stored]))
    };

    bed.tell(&feed, WORKER_URL).await.expect("the worker");
    let first = bed.next_subscribe().await.expect("the first stream");
    let old = first.open_stream();
    old.send(sent(0)).expect("send");
    bed.wait_applied(9).await;

    // The move empties the row; the old stream's last chunk is the first batch it gets.
    bed.move_row(MOVED_URL);
    old.send(sent(1)).expect("send");
    bed.wait_applied(10).await;
    bed.assert_lane_state(10, 1, false);

    bed.tell(&feed, MOVED_URL).await.expect("the moved worker");
    let second = bed.next_subscribe().await.expect("the second stream");
    assert_eq!((second.start_seq, second.publisher_incarnation), (0, 0));
    let new = second.open_stream();
    new.send(sent(0)).expect("send");
    new.send(sent(1)).expect("send");
    bed.wait_applied(10).await;
    bed.assert_lane_state(10, 2, false);
    feed.collector().stop().await;
}

#[tokio::test(start_paused = true)]
async fn an_engine_that_moved_keeps_its_new_streams_blocks_when_its_old_stream_fails() {
    let (feed, mut bed) = PartitionBed::new().expect("partition bed");
    let chunk = KvSnapshotChunk {
        index: 0,
        count: 1,
        blocks: 2,
        unknown_before: 0,
    };
    let stored = |id: u32| stored_event(None, vec![kv_block(i64::from(id), id)]);

    bed.tell(&feed, WORKER_URL).await.expect("the worker");
    let first = bed.next_subscribe().await.expect("the first stream");
    let old = first.open_stream();
    old.send(Ok(live_batch(1, vec![stored(1)]))).expect("send");
    bed.wait_applied(1).await;

    bed.move_row(MOVED_URL);
    // A feed that reconciles opens the new address before it ends the old one.
    bed.tell(&feed, MOVED_URL).await.expect("the moved worker");
    let refused = bed.next_subscribe().await.expect("the second stream");
    refused.refuse(Status::out_of_range("another publisher"));
    let second = bed.next_subscribe().await.expect("the second stream again");
    assert_eq!(second.start_seq, 0);
    let new = second.open_stream();
    let sent = snapshot_batch(10, chunk, vec![stored(2), stored(3)]);
    new.send(Ok(sent)).expect("send");
    bed.wait_applied(10).await;
    bed.assert_lane_state(10, 2, false);

    old.send(Err(Status::data_loss("fell behind")))
        .expect("send");
    let again = bed.next_subscribe().await.expect("the old stream again");
    assert_eq!((again.start_seq, again.publisher_incarnation), (0, 0));
    let old = again.open_stream();
    old.send(Ok(live_batch(11, vec![stored(4)]))).expect("send");
    new.send(Ok(live_batch(11, vec![stored(5)]))).expect("send");
    bed.wait_applied(11).await;
    bed.assert_lane_state(11, 3, false);
    assert_eq!(bed.tables.overlaps(MODEL, &[content_hash(4).0]), Vec::new());
    feed.collector().stop().await;
}

#[tokio::test(start_paused = true)]
async fn enabling_inference_on_upper_dp_rank_keeps_live_stream_and_sibling_prefixes() {
    use std::collections::{BTreeMap, HashSet};

    use smg_worker::common_proto::KvBlock;

    use crate::{engine::overlap::deepest_within_groups, store::WorkerPatch};

    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let trees = Arc::new(SentTrees::default());
    let (engine, mut subscribes) = FakeEngine::channel();
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Arc::new(
        Objects::new(Arc::clone(&registry))
            .with_connector(Arc::new(engine))
            .with_host_local_unchecked()
            .with_kv_tables(Arc::clone(&tables))
            .with_sent_trees(Arc::clone(&trees)),
    );
    let feed = KvFeed::new(Arc::clone(&objects));

    let cap2: BTreeMap<String, String> = [
        ("uses_mamba_radix_cache".to_owned(), "true".to_owned()),
        ("mamba_path_state_cap".to_owned(), "2".to_owned()),
    ]
    .into_iter()
    .collect();
    let cap1: BTreeMap<String, String> = [
        ("uses_mamba_radix_cache".to_owned(), "true".to_owned()),
        ("mamba_path_state_cap".to_owned(), "1".to_owned()),
    ]
    .into_iter()
    .collect();

    let r0 = objects
        .upsert(
            &store,
            WorkerFacts {
                key: WORKER_URL.to_owned(),
                engine: WORKER_URL.to_owned(),
                incarnation: 1,
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                dp_rank: 0,
                dp_size: 2,
                labels: cap2.clone(),
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("rank 0 upsert")
        .id();
    let r1_url = format!("{WORKER_URL}#1");
    let r1 = objects
        .upsert(
            &store,
            WorkerFacts {
                key: r1_url.clone(),
                engine: WORKER_URL.to_owned(),
                incarnation: 1,
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                dp_rank: 1,
                dp_size: 2,
                labels: cap2.clone(),
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("rank 1 upsert")
        .id();

    let (id0, w0) = (
        registry.get_id_by_url(WORKER_URL).expect("rank 0 id"),
        registry.get_by_url(WORKER_URL).expect("rank 0 worker"),
    );
    feed.tell(&id0, &w0).await;
    let first = timeout(WAIT_BOUND, subscribes.recv())
        .await
        .expect("initial subscribe")
        .expect("channel open");
    let tx = first.open_stream();

    let ranked = |seq: u64, rank: i32, blocks: Vec<KvBlock>| KvEventBatch {
        dp_rank: Some(rank),
        ..live_batch(seq, vec![stored_event(None, blocks)])
    };
    tx.send(Ok(ranked(
        1,
        0,
        vec![kv_block(10, 1), kv_block(11, 2), kv_block(12, 3)],
    )))
    .expect("rank 0 seq 1");
    tx.send(Ok(ranked(
        1,
        1,
        vec![kv_block(20, 1), kv_block(21, 2), kv_block(22, 3)],
    )))
    .expect("rank 1 seq 1");
    wait_applied(&tables, r0, 1).await;
    for _ in 0..1_024 {
        if tables.cursor(r1, 1).map(|c| c.applied) == Some(1) {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(tables.indexed_blocks(r0, 0), 3);
    assert_eq!(tables.indexed_blocks(r1, 1), 3);

    // Patch rank 1 to cap=1 and run KvFeed signal reconciliation (with an active signal watcher,
    // matching KvFeed::run).
    let _sig = objects.subscribe_event_signals();
    let mut told = HashSet::from([WORKER_URL.to_owned(), r1_url.clone()]);
    assert!(objects
        .patch(
            &store,
            r1,
            WorkerPatch {
                labels: Some(cap1),
                ..Default::default()
            },
            1,
        )
        .is_some());
    feed.reconcile_signals_for_test(&mut told).await;

    assert!(
        subscribes.try_recv().is_err(),
        "enabling inference on upper DP rank must not restart the shared carrier stream"
    );
    assert_eq!(
        tables.indexed_blocks(r0, 0),
        3,
        "sibling rank 0 must retain its indexed prefixes"
    );
    assert_eq!(
        tables.indexed_blocks(r1, 1),
        0,
        "patched rank 1 must invalidate its stale uncapped blocks"
    );

    // Live stream continues without restart: rank 0 keeps its prefixes and rank 1 recovers with
    // inferred checkpoints on subsequent live stores.
    tx.send(Ok(KvEventBatch {
        dp_rank: Some(0),
        ..live_batch(2, vec![stored_event(Some(12), vec![kv_block(13, 4)])])
    }))
    .expect("rank 0 seq 2");
    tx.send(Ok(ranked(
        2,
        1,
        vec![kv_block(30, 10), kv_block(31, 11), kv_block(32, 12)],
    )))
    .expect("rank 1 seq 2");
    wait_applied(&tables, r0, 2).await;
    for _ in 0..1_024 {
        if tables.cursor(r1, 1).map(|c| c.applied) == Some(2) {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(tables.indexed_blocks(r0, 0), 4);
    assert_eq!(tables.indexed_blocks(r1, 1), 3);

    // Verify rank 0 kept its uncapped [1, 2, 3, 4] overlap while rank 1 now caps interior [10, 11]
    // to 0 and keeps its leaf checkpoint [10, 11, 12] at 3.
    let lent = tables.lend(MODEL).expect("model index lent");
    let (chain, groups) = lent.chain();
    let (n0, n1) = (
        lent.number_of(r0).expect("rank 0 number"),
        lent.number_of(r1).expect("rank 1 number"),
    );
    let r0_probe = [
        content_hash(1).0,
        content_hash(2).0,
        content_hash(3).0,
        content_hash(4).0,
    ];
    let r1_interior = [content_hash(10).0, content_hash(11).0];
    let r1_full = [content_hash(10).0, content_hash(11).0, content_hash(12).0];
    let mut kept = Vec::new();
    let mask = [(1u64 << n0) | (1u64 << n1)];
    deepest_within_groups(
        chain,
        groups,
        &r0_probe,
        BLOCK_SIZE,
        &mask,
        2,
        &mut |_| 0,
        &mut kept,
    );
    assert_eq!(kept, vec![(n0, 4)]);
    deepest_within_groups(
        chain,
        groups,
        &r1_interior,
        BLOCK_SIZE,
        &mask,
        2,
        &mut |_| 0,
        &mut kept,
    );
    assert!(kept.is_empty(), "rank 1 interior must be capped to 0");
    deepest_within_groups(
        chain,
        groups,
        &r1_full,
        BLOCK_SIZE,
        &mask,
        2,
        &mut |_| 0,
        &mut kept,
    );
    assert_eq!(kept, vec![(n1, 3)]);

    feed.collector().stop().await;
    drop(tx);
}
