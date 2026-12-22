use std::{
    net::SocketAddr,
    pin::Pin,
    sync::Mutex,
    time::{Duration, Instant},
};

use dashmap::DashMap;
use futures::Stream;
use openai_protocol::{
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    UNKNOWN_MODEL_ID,
};
use smg_grpc_client::{
    common_proto::{self as common, kv_cache_event, KvEventBatch},
    tokenspeed_scheduler::tokenspeed_proto::{
        self as ts,
        token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
    },
};
use smg_worker::kv_events::stats::KvBatchDisposition;
use tokio::{
    sync::{mpsc, watch},
    task::JoinHandle,
};
use tonic::{transport::Server, Request, Response, Status};

use super::*;
use crate::routers::grpc::{backend_client::BasicWorkerBuilder, test_engine::serve_on_loopback};

impl KvEventMonitor {
    pub(crate) async fn slot_ids_for_test(&self, worker_url: &str) -> (Option<u64>, Option<u64>) {
        self.collector.slot_ids(worker_url).await
    }

    pub(crate) async fn hold_reservation(&self, worker_url: &str) -> watch::Sender<()> {
        self.collector.hold_reservation(worker_url).await
    }
}

async fn second_request(
    seen: &Mutex<Vec<common::SubscribeKvEventsRequest>>,
) -> common::SubscribeKvEventsRequest {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(request) = seen.lock().unwrap().get(1) {
            return *request;
        }
        assert!(
            Instant::now() < deadline,
            "the subscription never asked again"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn index_of(monitor: &KvEventMonitor, worker: &Arc<dyn Worker>) -> Arc<KvIndex> {
    monitor
        .get_indexer(worker.model_id())
        .or_else(|| monitor.get_indexer(UNKNOWN_MODEL_ID))
        .expect("the worker's model has its index")
}

fn stored_batch(blocks: &[(i64, usize)]) -> KvEventBatch {
    KvEventBatch {
        sequence_number: 1,
        events: blocks
            .iter()
            .map(|&(hash, block_size)| common::KvCacheEvent {
                event_id: hash as u64,
                data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                    blocks: vec![common::KvBlock {
                        block_hash: hash,
                        token_ids: (0..block_size as u32).collect(),
                        block_size: block_size as i32,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
            })
            .collect(),
        ..Default::default()
    }
}

fn learned(sizes: &DashMap<String, KvBlockSize>) -> Option<usize> {
    sizes.get("m").map(|size| size.tokens)
}

#[test]
fn a_partial_entry_never_sets_the_block_size_below_the_full_block() {
    let sizes: DashMap<String, KvBlockSize> = DashMap::new();
    KvEventMonitor::learn_block_size(&sizes, "m", &stored_batch(&[(1, 64), (2, 128)]));
    assert_eq!(learned(&sizes), Some(128));
    KvEventMonitor::learn_block_size(&sizes, "m", &stored_batch(&[(3, 64)]));
    assert_eq!(learned(&sizes), Some(128));
    KvEventMonitor::learn_block_size(&sizes, "m", &stored_batch(&[(4, 256)]));
    assert_eq!(learned(&sizes), Some(256));
}

#[test]
fn the_first_stored_block_replaces_a_provisional_seed() {
    let sizes: DashMap<String, KvBlockSize> = DashMap::new();
    sizes.insert(
        "m".to_string(),
        KvBlockSize {
            tokens: 1152,
            from_events: false,
        },
    );
    KvEventMonitor::learn_block_size(&sizes, "m", &stored_batch(&[(1, 128)]));
    assert_eq!(
        sizes.get("m").map(|size| *size),
        Some(KvBlockSize {
            tokens: 128,
            from_events: true,
        })
    );
    KvEventMonitor::learn_block_size(&sizes, "m", &stored_batch(&[(2, 0)]));
    KvEventMonitor::learn_block_size(&sizes, "m", &KvEventBatch::default());
    assert_eq!(learned(&sizes), Some(128));
}

#[test]
fn a_wider_non_main_group_does_not_overwrite_the_models_block_size() {
    use smg_worker::kv_events::{batch_facts, port::BatchOutcome};

    let main_flat = |seq: u64, hash: i64| KvEventBatch {
        sequence_number: seq,
        events: vec![common::KvCacheEvent {
            event_id: seq,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                block_hashes: vec![hash],
                content_hashes: vec![0x1111_2222_3333_4444],
                block_size: 16,
                tier: Some(common::KvCacheTier::Device as i32),
                group_idx: Some(0),
                kv_cache_spec_kind: Some("full_attention".to_string()),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    let mamba_flat = |seq: u64, hash: i64| KvEventBatch {
        sequence_number: seq,
        events: vec![common::KvCacheEvent {
            event_id: seq,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                block_hashes: vec![hash],
                block_size: 64,
                tier: Some(common::KvCacheTier::Device as i32),
                group_idx: Some(1),
                kv_cache_spec_kind: Some("mamba".to_string()),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    let mamba_tokenful = KvEventBatch {
        sequence_number: 3,
        events: vec![common::KvCacheEvent {
            event_id: 3,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                block_hashes: vec![2],
                content_hashes: vec![0x5555_6666_7777_8888],
                block_size: 64,
                tier: Some(common::KvCacheTier::Device as i32),
                group_idx: Some(1),
                kv_cache_spec_kind: Some("mamba".to_string()),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    let kindless_grouped = KvEventBatch {
        sequence_number: 4,
        events: vec![common::KvCacheEvent {
            event_id: 4,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                block_hashes: vec![3],
                content_hashes: vec![0x9999_aaaa_bbbb_cccc],
                block_size: 64,
                tier: Some(common::KvCacheTier::Device as i32),
                group_idx: Some(1),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };

    let sizes: DashMap<String, KvBlockSize> = DashMap::new();
    KvEventMonitor::learn_block_size(&sizes, "m", &main_flat(1, 1));
    KvEventMonitor::learn_block_size(&sizes, "m", &mamba_flat(2, 1));
    KvEventMonitor::learn_block_size(&sizes, "m", &mamba_tokenful);
    KvEventMonitor::learn_block_size(&sizes, "m", &kindless_grouped);
    assert_eq!(learned(&sizes), Some(16));

    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed, row_id) = sink
        .open(Arc::clone(&index), "m", "grpc://w1:9000", None, None)
        .expect("worker opens")
        .into_feed();
    for batch in [main_flat(1, 1), mamba_flat(2, 1), mamba_tokenful.clone()] {
        assert_eq!(
            feed.admit(row_id, 0, batch_facts(&batch), &batch),
            BatchOutcome::Applied
        );
    }
    assert_eq!(sink.block_size("m"), Some(16));
    let worker_id = index.worker_id("grpc://w1:9000").expect("worker interned");
    let view = index.groups().get(worker_id).expect("group view");
    assert_eq!(view.groups()[0].width, 64);

    let other_rank_sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (other_feed, other_row) = other_rank_sink
        .open(Arc::clone(&index), "m", "grpc://w2:9000", Some(1), None)
        .expect("rank-1 worker opens")
        .into_feed();
    for mut batch in [
        main_flat(1, 1),
        mamba_flat(2, 1),
        mamba_tokenful,
        kindless_grouped,
    ] {
        batch.dp_rank = Some(0);
        assert_eq!(
            other_feed.admit(other_row, 0, batch_facts(&batch), &batch),
            BatchOutcome::Applied
        );
    }
    assert_eq!(other_rank_sink.block_size("m"), Some(16));

    let window_sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (window_feed, window_row) = window_sink
        .open(Arc::clone(&index), "m", "grpc://w3:9000", Some(0), None)
        .expect("window-only worker opens")
        .into_feed();
    let window_only = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![common::KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                block_hashes: vec![10],
                content_hashes: vec![0xdead_beef_cafe_babe],
                block_size: 32,
                tier: Some(common::KvCacheTier::Device as i32),
                group_idx: Some(0),
                kv_cache_spec_kind: Some("sliding_window".to_string()),
                kv_cache_spec_sliding_window: Some(64),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    assert_eq!(
        window_feed.admit(window_row, 0, batch_facts(&window_only), &window_only),
        BatchOutcome::Applied
    );
    assert_eq!(window_sink.block_size("m"), Some(32));
}

#[test]
fn in_batch_clear_still_learns_pre_clear_admitted_main_width() {
    use smg_worker::kv_events::{batch_facts, port::BatchOutcome};

    let store_ev = |id: u64, h: i64, c: &[u64], sz: u32, g: Option<u32>, kind: Option<&str>| {
        common::KvCacheEvent {
            event_id: id,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                block_hashes: vec![h],
                content_hashes: c.to_vec(),
                block_size: sz,
                tier: Some(common::KvCacheTier::Device as i32),
                group_idx: g,
                kv_cache_spec_kind: kind.map(str::to_string),
                ..Default::default()
            })),
        }
    };
    let clear_ev = |id: u64| common::KvCacheEvent {
        event_id: id,
        data: Some(kv_cache_event::Data::Cleared(common::KvCacheCleared {
            ownership: None,
        })),
    };
    let mk = |seq: u64, events: Vec<common::KvCacheEvent>| KvEventBatch {
        sequence_number: seq,
        events,
        ..Default::default()
    };

    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    sink.set_block_size("m", 64);
    let (feed, row_id) = sink
        .open(Arc::clone(&index), "m", "grpc://w1:9000", None, None)
        .expect("worker opens")
        .into_feed();
    let b1 = mk(
        1,
        vec![
            store_ev(1, 1, &[0x11], 16, Some(0), Some("full_attention")),
            clear_ev(2),
            store_ev(3, 2, &[0x22], 0, Some(0), Some("full_attention")),
        ],
    );
    assert_eq!(
        feed.admit(row_id, 0, batch_facts(&b1), &b1),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(16));

    let b2 = mk(
        2,
        vec![
            store_ev(4, 3, &[0x33], 64, Some(1), Some("mamba")),
            clear_ev(5),
        ],
    );
    assert_eq!(
        feed.admit(row_id, 0, batch_facts(&b2), &b2),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(16));

    let b3 = mk(
        3,
        vec![
            store_ev(6, 4, &[0x44], 32, Some(0), Some("full_attention")),
            clear_ev(7),
            store_ev(8, 5, &[0x55], 16, Some(0), Some("full_attention")),
        ],
    );
    assert_eq!(
        feed.admit(row_id, 0, batch_facts(&b3), &b3),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(32));
}

type FeedStreams = Arc<Mutex<Vec<mpsc::UnboundedSender<Result<KvEventBatch, Status>>>>>;

enum Subscribe {
    Hang,
    Unimplemented,
    RecordRequest(Arc<Mutex<Option<common::SubscribeKvEventsRequest>>>),
    Once(
        Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>,
        Vec<Result<KvEventBatch, Status>>,
    ),
    StreamOpen(
        Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>,
        Vec<Result<KvEventBatch, Status>>,
    ),
    Feed(
        Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>,
        FeedStreams,
    ),
}

struct TestScheduler(Subscribe);

type ServerStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

#[tonic::async_trait]
impl TokenSpeedScheduler for TestScheduler {
    type GenerateStream = ServerStream<ts::GenerateResponse>;
    type SubscribeKvEventsStream = ServerStream<KvEventBatch>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;

    async fn generate(
        &self,
        _: Request<ts::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn health_check(
        &self,
        _: Request<ts::HealthCheckRequest>,
    ) -> Result<Response<ts::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn abort(
        &self,
        _: Request<ts::AbortRequest>,
    ) -> Result<Response<ts::AbortResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_model_info(
        &self,
        _: Request<ts::GetModelInfoRequest>,
    ) -> Result<Response<ts::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_server_info(
        &self,
        _: Request<ts::GetServerInfoRequest>,
    ) -> Result<Response<ts::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_loads(
        &self,
        _: Request<ts::GetLoadsRequest>,
    ) -> Result<Response<ts::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        match &self.0 {
            Subscribe::Hang => std::future::pending().await,
            Subscribe::RecordRequest(seen) => {
                *seen.lock().unwrap() = Some(request.into_inner());
                std::future::pending().await
            }
            Subscribe::Unimplemented => Err(Status::unimplemented("KV cache events not enabled")),
            Subscribe::Once(seen, script) => {
                let first = {
                    let mut seen = seen.lock().unwrap();
                    seen.push(request.into_inner());
                    seen.len() == 1
                };
                if first {
                    Ok(Response::new(Box::pin(futures::stream::iter(
                        script.clone(),
                    ))))
                } else {
                    std::future::pending().await
                }
            }
            Subscribe::StreamOpen(seen, script) => {
                seen.lock().unwrap().push(request.into_inner());
                use futures::StreamExt as _;
                Ok(Response::new(Box::pin(
                    futures::stream::iter(script.clone()).chain(futures::stream::pending()),
                )))
            }
            Subscribe::Feed(seen, streams) => {
                seen.lock().unwrap().push(request.into_inner());
                let (tx, rx) = mpsc::unbounded_channel();
                streams.lock().unwrap().push(tx);
                Ok(Response::new(Box::pin(futures::stream::unfold(
                    rx,
                    |mut rx| async move { rx.recv().await.map(|item| (item, rx)) },
                ))))
            }
        }
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }
}

fn grpc_worker(addr: SocketAddr) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn rank_worker(addr: SocketAddr, rank: usize, size: usize) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .dp_config(rank, size)
            .build(),
    )
}

async fn serve(behaviour: Subscribe) -> (SocketAddr, JoinHandle<()>) {
    let router =
        Server::builder().add_service(TokenSpeedSchedulerServer::new(TestScheduler(behaviour)));
    serve_on_loopback(router).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_loads_only_subscription_asks_for_records_alone_and_keeps_no_index() {
    let seen = Arc::new(Mutex::new(None));
    let (addr, server) = serve(Subscribe::RecordRequest(Arc::clone(&seen))).await;
    let worker = grpc_worker(addr);
    let monitor = KvEventMonitor::new();
    monitor
        .on_worker_added(&worker, SubscriptionKind::Loads)
        .await;
    let deadline = Instant::now() + Duration::from_secs(5);
    let request = loop {
        if let Some(request) = *seen.lock().unwrap() {
            break request;
        }
        assert!(
            Instant::now() < deadline,
            "the subscribe call never reached the scheduler"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(request.loads_only, "{request:?}");
    assert!(request.load_records_before_first_batch, "{request:?}");
    assert_eq!(request.start_sequence_number, 0);
    assert!(
        monitor.get_indexer(worker.model_id()).is_none()
            && monitor.get_indexer(UNKNOWN_MODEL_ID).is_none(),
        "a loads-only subscription builds no index"
    );
    tokio::time::timeout(
        Duration::from_secs(5),
        monitor.on_worker_removed(worker.url()),
    )
    .await
    .expect("removal returns while the subscribe call hangs");
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rank_worker_indexes_its_ranks_batches_only() {
    let ranked = |hash: i64, first_token: u32, sequence_number: u64, dp_rank: Option<i32>| {
        let mut batch = stored_batch(&[(hash, 16)]);
        if let Some(kv_cache_event::Data::Stored(stored)) = batch.events[0].data.as_mut() {
            stored.blocks[0].token_ids = (first_token..first_token + 16).collect();
        }
        batch.sequence_number = sequence_number;
        batch.dp_rank = dp_rank;
        batch
    };
    let batches = || {
        vec![
            Ok(ranked(42, 1_000, 1, Some(0))),
            Ok(ranked(43, 2_000, 1, Some(1))),
            Ok(ranked(44, 3_000, 2, None)),
        ]
    };
    // Shared rows map unranked batches (`dp_rank = None`) to rank 0, so a lone
    // rank-1 worker indexes only rank 1's batch.
    for (pinned, indexed) in [(Some(1), 1), (Some(0), 2), (None, 3)] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (addr, server) = serve(Subscribe::Once(Arc::clone(&seen), batches())).await;
        let worker = match pinned {
            Some(rank) => rank_worker(addr, rank, 2),
            None => grpc_worker(addr),
        };
        let monitor = KvEventMonitor::new();
        monitor
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let resumed = second_request(&seen).await;
        let indexer = index_of(&monitor, &worker);
        let worker_id = indexer.intern_worker(worker.url()).unwrap();
        assert_eq!(
            indexer.worker_block_count(worker_id),
            indexed,
            "pinned={pinned:?}"
        );
        assert_eq!(
            resumed.start_sequence_number, 2,
            "rank 0's cursor moved by rank 0's and the unranked batch, pinned={pinned:?}"
        );
        monitor.on_worker_removed(worker.url()).await;
        server.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn removal_ends_a_subscribe_call_that_never_answers() {
    let (addr, server) = serve(Subscribe::Hang).await;

    let worker = grpc_worker(addr);
    let monitor = KvEventMonitor::new();
    monitor
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    // Let the task park in the subscribe call; the pinger then restarts it inside its 2 s deadline.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let pinger = {
        let worker = Arc::clone(&worker);
        #[expect(
            clippy::disallowed_methods,
            reason = "the contact source is stopped at the end of the test"
        )]
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(100)).await;
                worker.runtime_state().unwrap().note_contact();
            }
        })
    };

    tokio::time::timeout(
        Duration::from_secs(5),
        monitor.on_worker_removed(worker.url()),
    )
    .await
    .expect("removal returns while the subscribe call hangs");

    pinger.abort();
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_subscription_asks_for_load_records_before_the_first_batch() {
    let seen = Arc::new(Mutex::new(None));
    let (addr, server) = serve(Subscribe::RecordRequest(Arc::clone(&seen))).await;
    let worker = grpc_worker(addr);
    let monitor = KvEventMonitor::new();
    monitor
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    let deadline = Instant::now() + Duration::from_secs(5);
    let request = loop {
        if let Some(request) = *seen.lock().unwrap() {
            break request;
        }
        assert!(
            Instant::now() < deadline,
            "the subscribe call never reached the scheduler"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(request.load_records_before_first_batch, "{request:?}");
    assert_eq!(request.start_sequence_number, 0);
    tokio::time::timeout(
        Duration::from_secs(5),
        monitor.on_worker_removed(worker.url()),
    )
    .await
    .expect("removal returns while the subscribe call hangs");
    server.abort();
}

#[test]
fn a_backend_without_kv_events_is_a_gauge_until_the_worker_leaves() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    fn gauge(handle: &PrometheusHandle, worker_url: &str) -> Option<f64> {
        let prefix = format!("smg_kv_events_unavailable{{worker=\"{worker_url}\"}}");
        handle
            .render()
            .lines()
            .find(|line| line.starts_with(&prefix))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    // The subscription task publishes from the runtime's thread, which
    // must be the one holding the local recorder.
    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (addr, server) = serve(Subscribe::Unimplemented).await;

            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://{addr}"))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new("hybrid-m"))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            );
            let monitor = KvEventMonitor::new();
            monitor
                .on_worker_added(&worker, SubscriptionKind::Events)
                .await;
            for _ in 0..500 {
                if gauge(&handle, worker.url()) == Some(1.0) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(
                gauge(&handle, worker.url()),
                Some(1.0),
                "the answer raises the gauge"
            );
            logs.assert(|lines: &[&str]| {
                let line = lines
                    .iter()
                    .find(|line| line.contains("does not implement SubscribeKvEvents"))
                    .ok_or_else(|| "no refusal line was logged".to_string())?;
                for wanted in [
                    "WARN",
                    "hybrid-m",
                    "KV cache events not enabled",
                    "approximate prefix tree only when no worker of it publishes events",
                ] {
                    if !line.contains(wanted) {
                        return Err(format!("the refusal line lacks {wanted:?}: {line}"));
                    }
                }
                Ok(())
            });

            assert!(
                monitor.get_indexer("hybrid-m").is_some(),
                "the add made the model's index"
            );
            monitor.on_worker_removed(worker.url()).await;
            assert_eq!(
                gauge(&handle, worker.url()),
                Some(0.0),
                "the worker's removal lowers it"
            );
            assert_eq!(
                monitor.slot_ids(worker.url()).await,
                (None, None),
                "the removal leaves no reservation"
            );
            assert!(
                monitor.get_indexer("hybrid-m").is_none(),
                "the model's last events subscription takes its index"
            );
            server.abort();
        });
    });
}

#[test]
fn a_connection_that_is_not_the_gateways_client_carries_no_event_stream() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::{connection::engine::EngineConnector, test_support::CountingConnector};

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    // The subscription task publishes from the runtime's thread, which
    // must be the one holding the local recorder.
    metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let connector = Arc::new(CountingConnector::default());
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://no-engine:9000")
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .model(ModelCard::new("m"))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                    .build(),
            );
            let prefix = format!("smg_kv_events_unavailable{{worker=\"{}\"}}", worker.url());
            let gauge = || {
                handle
                    .render()
                    .lines()
                    .find(|line| line.starts_with(&prefix))
                    .and_then(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
            };
            let monitor = KvEventMonitor::new();
            monitor
                .on_worker_added(&worker, SubscriptionKind::Events)
                .await;
            for _ in 0..500 {
                if gauge() == Some(1.0) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(gauge(), Some(1.0), "the refusal raises the gauge");
            assert_eq!(connector.connects(), 1, "no second connect");
            let mut ended = false;
            for _ in 0..500 {
                ended = monitor.task_ended(worker.url()).await;
                if ended {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(ended, "the refusal ends the loop");
            monitor.on_worker_removed(worker.url()).await;
        });
    });
}

#[tokio::test]
async fn a_removed_workers_blocks_leave_the_index_off_the_runtime() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let script = vec![Ok(stored_batch(&[(1, 16)]))];
    let (addr, server) = serve(Subscribe::Once(Arc::clone(&seen), script)).await;
    let worker = grpc_worker(addr);
    let monitor = KvEventMonitor::new();
    monitor
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    second_request(&seen).await;
    let indexer = index_of(&monitor, &worker);
    assert_ne!(indexer.current_size(), 0, "the stored block is indexed");

    monitor.on_worker_removed(worker.url()).await;

    assert_eq!(indexer.current_size(), 0);
    server.abort();
}

type Requests = Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>;

/// A worker of `model` behind a scheduler that answers every subscribe call
/// with a stream that stays open, with the calls that scheduler noted.
async fn served_worker(model: &str) -> (Arc<dyn Worker>, Requests, JoinHandle<()>) {
    let seen = Requests::default();
    let (addr, server) = serve(Subscribe::StreamOpen(Arc::clone(&seen), Vec::new())).await;
    let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(model))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    (Arc::new(worker), seen, server)
}

async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !holds() {
        assert!(Instant::now() < deadline, "timed out waiting until {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A worker that a full index refused is interned once the row of another
/// worker of its model frees, one refused worker for each freed row, and asks
/// its engine for events from then on. The other keeps its loads-only stream
/// until a row is its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_refused_by_a_full_index_is_interned_once_a_row_frees() {
    const MODEL: &str = "crowded-model";
    let monitor = KvEventMonitor::new();
    let mut holders = Vec::new();
    for _ in 0..2 {
        let (worker, _, server) = served_worker(MODEL).await;
        monitor
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        holders.push((worker, server));
    }
    until("both holders have their rows", || {
        monitor.get_indexer(MODEL).is_some_and(|index| {
            holders
                .iter()
                .all(|(worker, _)| index.worker_id(worker.url()).is_some())
        })
    })
    .await;
    let index = monitor.get_indexer(MODEL).expect("the model's index");
    let mut filled = 0;
    while index
        .intern_worker(&format!("grpc://filler:{filled}"))
        .is_ok()
    {
        filled += 1;
    }
    assert_eq!(filled, 1022, "the holders have the other two rows");

    let mut refused = Vec::new();
    for _ in 0..2 {
        let (worker, seen, server) = served_worker(MODEL).await;
        monitor
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        refused.push((worker, seen, server));
    }
    let asked = |nth: usize| -> Vec<bool> {
        let seen = refused[nth].1.lock().unwrap();
        seen.iter().map(|request| request.loads_only).collect()
    };
    let interned = |nth: usize| index.worker_id(refused[nth].0.url()).is_some();
    until("each refused worker streams its loads alone", || {
        asked(0) == [true] && asked(1) == [true]
    })
    .await;

    monitor.on_worker_removed(holders[0].0.url()).await;
    until("a refused worker takes the freed row", || {
        interned(0) || interned(1)
    })
    .await;
    let (first, second) = if interned(0) { (0, 1) } else { (1, 0) };
    until("the interned worker asks its engine for events", || {
        asked(first) == [true, false]
    })
    .await;
    assert!(!interned(second), "one freed row takes one worker");

    monitor.on_worker_removed(holders[1].0.url()).await;
    until("the other worker takes the second freed row", || {
        interned(second)
    })
    .await;
    until("it asks its engine a second time", || {
        asked(second).len() == 2
    })
    .await;
    assert_eq!(
        asked(second),
        [true, false],
        "it kept its loads stream through the first freed row"
    );

    for (worker, _, server) in &refused {
        monitor.on_worker_removed(worker.url()).await;
        server.abort();
    }
    for (_, server) in &holders {
        server.abort();
    }
}

/// When a model's chain KV index has exhausted its worker capacity, an added
/// worker records `intern_failed` and still falls back to a `loads_only` stream
/// so pushed load reports reach `WorkerMonitor`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_exhausted_kv_index_falls_back_to_a_loads_only_stream() {
    use smg_worker::test_support::{LoadReaders, WorkerMonitor, WorkerRegistry};

    let seen = Arc::new(Mutex::new(Vec::new()));
    let load_batch = KvEventBatch {
        dp_rank: Some(0),
        load: Some(common::EngineLoad {
            running_requests: 7,
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (addr, server) = serve(Subscribe::StreamOpen(
        Arc::clone(&seen),
        vec![Ok(load_batch)],
    ))
    .await;

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("full-model"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    let worker_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        60,
        false,
        false,
    ));
    let mut loads = worker_monitor.subscribe();

    let monitor = KvEventMonitor::new();
    monitor.set_load_sink(&worker_monitor);
    monitor.set_worker_registry(&registry);

    let full_index = Arc::new(KvIndex::chain());
    for i in 0..1024 {
        full_index
            .intern_worker(&format!("grpc://filled:{i}"))
            .expect("within chain index worker cap");
    }
    assert!(
        full_index.intern_worker("grpc://probe:0").is_err(),
        "index is at capacity"
    );
    monitor
        .indexers
        .insert("full-model".to_string(), Arc::clone(&full_index));

    monitor
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    let worker_url = worker.url().to_string();
    let snapshot = tokio::time::timeout(
        Duration::from_secs(2),
        loads.wait_for(|snapshot| snapshot.get(&worker_url).is_some()),
    )
    .await
    .expect("loads-only fallback pushes a load report when the index is full")
    .expect("watch channel stays open")
    .clone();
    let report = snapshot.get(&worker_url).expect("worker report present");
    assert_eq!(report.loads.len(), 1);
    assert_eq!(report.loads[0].num_running_reqs, 7);
    assert!(
        full_index.worker_id(&worker_url).is_none(),
        "overflow worker is not interned"
    );
    let requests = seen.lock().unwrap().clone();
    assert_eq!(requests.len(), 1, "one loads-only stream opened");
    assert!(requests[0].loads_only, "{requests:?}");

    monitor.on_worker_removed(&worker_url).await;
    server.abort();
}

#[test]
fn a_data_parallel_engine_shares_one_events_stream_with_zero_other_rank_drops() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::kv_events::{MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS};

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let ranked = |hash: i64, first_token: u32, seq: u64, dp_rank: i32| {
                let mut batch = stored_batch(&[(hash, 16)]);
                if let Some(kv_cache_event::Data::Stored(stored)) = batch.events[0].data.as_mut() {
                    stored.blocks[0].token_ids = (first_token..first_token + 16).collect();
                }
                batch.sequence_number = seq;
                batch.dp_rank = Some(dp_rank);
                batch
            };

            let seen = Arc::new(Mutex::new(Vec::new()));
            let streams = Arc::new(Mutex::new(Vec::new()));
            let (addr, server) =
                serve(Subscribe::Feed(Arc::clone(&seen), Arc::clone(&streams))).await;
            let send = |batch: KvEventBatch| {
                for tx in streams.lock().unwrap().iter() {
                    let _ = tx.send(Ok(batch.clone()));
                }
            };

            let monitor = KvEventMonitor::new();
            let ranks: Vec<_> = (0..4).map(|r| rank_worker(addr, r, 4)).collect();
            for worker in &ranks {
                monitor
                    .on_worker_added(worker, SubscriptionKind::Events)
                    .await;
            }
            until("the shared stream subscribes", || {
                !streams.lock().unwrap().is_empty()
            })
            .await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert_eq!(seen.lock().unwrap().len(), 1);

            for r in 0..4 {
                send(ranked(100 + r, 10_000 + r as u32 * 100, 1, r as i32));
            }
            let indexer = index_of(&monitor, &ranks[0]);
            until(
                "every rank's block enters and carrier counts 4 applied",
                || {
                    let all_indexed = ranks.iter().all(|w| {
                        indexer
                            .worker_id(w.url())
                            .is_some_and(|id| indexer.worker_block_count(id) == 1)
                    });
                    let applied = ranks[0]
                        .runtime_state()
                        .and_then(|s| s.kv_event_totals())
                        .is_some_and(|t| t.batches[KvBatchDisposition::Applied as usize] == 4);
                    all_indexed && applied
                },
            )
            .await;
            assert_eq!(seen.lock().unwrap().len(), 1);

            let rendered = handle.render();
            for w in &ranks {
                assert!(
                    rendered.contains(&format!(
                        "smg_kv_event_batches_total{{worker=\"{}\",disposition=\"applied\"}} 1",
                        w.url()
                    )),
                    "expected applied=1 for {} in:\n{rendered}",
                    w.url()
                );
                assert!(
                    rendered.contains(&format!(
                        "smg_kv_event_gaps_total{{worker=\"{}\",outcome=\"replay_requested\"}}",
                        w.url()
                    )),
                    "expected initialized gap series for {} in:\n{rendered}",
                    w.url()
                );
            }
            assert!(
                !rendered.contains("disposition=\"other_rank\""),
                "0 other_rank drops while all 4 ranks attached:\n{rendered}"
            );

            // Same-URL non-carrier Events replacement keeps the stream and every rank's blocks.
            let rank1_replacement = rank_worker(addr, 1, 4);
            monitor
                .on_worker_added(&rank1_replacement, SubscriptionKind::Events)
                .await;
            assert_eq!(seen.lock().unwrap().len(), 1);
            for w in &ranks {
                let id = indexer.worker_id(w.url()).expect("rank stays interned");
                assert_eq!(indexer.worker_block_count(id), 1);
            }

            // Exhaust permits and remove non-carrier rank 1: sibling rank 2's batch still lands.
            let permits = SINK_REMOVAL_PERMITS
                .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
                .await
                .expect("semaphore open");
            let mut removal = std::pin::pin!(monitor.on_worker_removed(ranks[1].url()));
            assert!(
                tokio::time::timeout(Duration::from_millis(50), &mut removal)
                    .await
                    .is_err(),
                "rank 1's removal waits for a permit"
            );
            send(ranked(202, 20_200, 2, 2));
            let rank2_id = indexer.worker_id(ranks[2].url()).expect("rank 2 interned");
            until(
                "sibling rank 2's batch lands while rank 1 waits on permit",
                || indexer.worker_block_count(rank2_id) == 2,
            )
            .await;

            drop(permits);
            tokio::time::timeout(Duration::from_secs(5), removal)
                .await
                .expect("rank 1's removal completes once a permit frees");
            assert_eq!(
                indexer
                    .worker_id(ranks[1].url())
                    .map_or(0, |id| indexer.worker_block_count(id)),
                0
            );
            assert_eq!(indexer.worker_block_count(rank2_id), 2);
            assert_eq!(seen.lock().unwrap().len(), 1);

            // Positive control: a batch for the now-removed rank 1 increments other_rank.
            send(ranked(201, 20_100, 2, 1));
            until("recorder sees other_rank for detached rank 1", || {
                handle.render().contains("disposition=\"other_rank\"")
            })
            .await;

            monitor.stop().await;
            server.abort();
        });
    });
}

#[path = "mixed_fleet_recovery.rs"]
mod mixed_fleet_recovery;
