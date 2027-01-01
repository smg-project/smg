#![expect(
    clippy::expect_used,
    reason = "integration tests assert setup and protocol invariants directly"
)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread::ThreadId,
    time::Duration,
};

use bytes::Bytes;
use engine_servicer::{
    kv_events::RankSource, FrameMessage, KvEventRelay, LoadSample, LoadSource, RelayConfig,
    ReplayFrameStream, ServicerConfig, SubFrameStream, VllmInProcessHandle, VllmInProcessServicer,
    VllmModelInfo, VllmServicerConfig, ZmqFrameTransport,
};
use engine_zmq_client::{
    codec::OpaqueValue,
    mock_engine::{connect_to_frontend, default_ready_response, EngineInbound},
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
    },
    EngineId,
};
use futures::{
    future::{try_join_all, BoxFuture},
    StreamExt,
};
use serde_json::json;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    Channel, NoopTraceInjector, VllmEngineClient,
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{Request, Response, Status};
use zeromq::{prelude::*, PubSocket, ZmqMessage};

async fn connect_vllm(
    incoming_tx: mpsc::UnboundedSender<io::Result<tokio::io::DuplexStream>>,
) -> VllmEngineClient {
    let channel = Channel::connect_with_connector(move || {
        let tx = incoming_tx.clone();
        async move {
            let (client_io, server_io) = tokio::io::duplex(64 * 1024);
            tx.send(Ok(server_io))
                .map_err(|_| io::Error::new(io::ErrorKind::ConnectionRefused, "server stopped"))?;
            Ok(client_io)
        }
    })
    .await
    .expect("connect in-memory channel");
    VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector))
}

fn kv_payload(seq: u64) -> Vec<u8> {
    let events = vec![json!({
        "type": "BlockStored",
        "block_hashes": [i64::try_from(seq + 1).expect("hash")],
        "parent_block_hash": null,
        "token_ids": [1u32, 2, 3, 4],
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })];
    rmp_serde::to_vec_named(&json!([1_700_000_000.0, events, 0])).expect("encode")
}

fn kv_frame(seq: u64) -> ZmqMessage {
    let mut msg = ZmqMessage::from(b"kv".to_vec());
    msg.push_back(seq.to_be_bytes().to_vec().into());
    msg.push_back(kv_payload(seq).into());
    msg
}

struct ThreadCheckedLoads {
    expected: ThreadId,
    running: u32,
    calls: AtomicUsize,
    progress: AtomicUsize,
}

impl LoadSource for ThreadCheckedLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        assert_eq!(std::thread::current().id(), self.expected);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Some(common::EngineLoad {
            running_requests: self.running,
            dp_rank_count: Some(1),
            ..Default::default()
        })
    }

    fn note_engine_progress(&self) {
        self.progress.fetch_add(1, Ordering::Relaxed);
    }
}

struct RelayOnlyVllm {
    relay: Arc<KvEventRelay>,
}

type BoxStream<T> = std::pin::Pin<Box<dyn futures::Stream<Item = Result<T, Status>> + Send>>;

#[tonic::async_trait]
impl VllmEngine for RelayOnlyVllm {
    type GenerateStream = BoxStream<vllm::GenerateResponse>;
    type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;

    async fn generate(
        &self,
        _: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        _: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn abort(
        &self,
        _: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _: Request<vllm::GetLoadsRequest>,
    ) -> Result<Response<vllm::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.relay
            .subscribe(request.into_inner())
            .map(Response::new)
    }
}

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

async fn timed<F: std::future::Future>(label: &str, fut: F) -> F::Output {
    tokio::time::timeout(TEST_TIMEOUT, fut).await.expect(label)
}

#[tokio::test(start_paused = true)]
async fn kv_event_relay_streams_heartbeats_over_duplex_on_paused_clock() {
    let start = tokio::time::Instant::now();
    let test_thread = std::thread::current().id();
    let dir = tempfile::tempdir().expect("tempdir");
    let unbound = format!("ipc://{}", dir.path().join("unused-pub.ipc").display());
    let mut cfg = RelayConfig::for_publisher(&unbound, None, "kv", 1);
    cfg.load_tick = Duration::from_millis(100);
    cfg.heartbeat_interval = Duration::from_secs(1);
    cfg.heartbeat_backoff = Duration::from_secs(5);

    let loads = Arc::new(ThreadCheckedLoads {
        expected: test_thread,
        running: 7,
        calls: AtomicUsize::new(0),
        progress: AtomicUsize::new(0),
    });
    let sample: Option<LoadSample> = loads.load_sample(Some(0));
    assert!(sample.is_some());
    let relay = KvEventRelay::with_live_channel_capacity(cfg, 2);
    assert!(relay.set_load_source(Arc::clone(&loads) as Arc<dyn LoadSource>));
    assert!(!relay.set_load_source(Arc::clone(&loads) as Arc<dyn LoadSource>));

    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = VllmEngineServer::new(RelayOnlyVllm {
        relay: Arc::clone(&relay),
    });
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                let _ = shutdown_rx.await;
            })
            .await
    });

    let client = timed("connect vllm", connect_vllm(incoming_tx.clone())).await;
    let mut stream = timed(
        "subscribe heartbeats",
        client.subscribe_kv_events_with_load_records(0),
    )
    .await
    .expect("subscribe");
    assert_eq!(start.elapsed(), Duration::ZERO);

    tokio::time::advance(Duration::from_millis(100)).await;
    let first = timed("first heartbeat", stream.message())
        .await
        .expect("ok batch")
        .expect("first heartbeat");
    assert_eq!(start.elapsed(), Duration::from_millis(100));
    let first_load = first.load.expect("load record");
    assert!(first_load.load_only);
    assert_eq!(first_load.sample, 1);
    assert_eq!(first_load.running_requests, 7);

    tokio::time::advance(Duration::from_secs(1)).await;
    let second = timed("second heartbeat", stream.message())
        .await
        .expect("ok batch")
        .expect("second heartbeat");
    assert_eq!(start.elapsed(), Duration::from_millis(1_100));
    let second_load = second.load.expect("second load");
    assert!(second_load.load_only);
    assert_eq!(second_load.sample, 2);
    assert!(loads.calls.load(Ordering::Relaxed) >= 2);

    drop(stream);
    drop(client);
    drop(incoming_tx);
    let _ = shutdown_tx.send(());
    timed("heartbeat server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
}

#[tokio::test(start_paused = true)]
async fn kv_event_relay_from_sources_and_late_set_load_source_reaches_open_subscriber() {
    let start = tokio::time::Instant::now();
    let test_thread = std::thread::current().id();
    let dir = tempfile::tempdir().expect("tempdir");
    let unbound = format!("ipc://{}", dir.path().join("from-sources.ipc").display());
    let mut cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: unbound,
            replay_endpoint: None,
            topic: None,
        }],
        "kv",
    );
    cfg.load_tick = Duration::from_millis(100);
    cfg.heartbeat_interval = Duration::from_secs(1);
    cfg.heartbeat_backoff = Duration::from_secs(5);

    let relay = KvEventRelay::with_live_channel_capacity(cfg, 4);
    let req = || common::SubscribeKvEventsRequest {
        start_sequence_number: 0,
        load_records_before_first_batch: true,
        loads_only: false,
        content_hashes_only: false,
        publisher_incarnation: 0,
    };
    let mut polled_before = relay.subscribe(req()).expect("subscribe polled_before");
    let mut polled_after = relay.subscribe(req()).expect("subscribe polled_after");
    let mut before_fut = std::pin::pin!(polled_before.next());
    assert!(futures::poll!(before_fut.as_mut()).is_pending());

    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(before_fut.as_mut()).is_pending());

    let primary = Arc::new(ThreadCheckedLoads {
        expected: test_thread,
        running: 13,
        calls: AtomicUsize::new(0),
        progress: AtomicUsize::new(0),
    });
    let ignored = Arc::new(ThreadCheckedLoads {
        expected: test_thread,
        running: 99,
        calls: AtomicUsize::new(0),
        progress: AtomicUsize::new(0),
    });
    assert!(relay.set_load_source(Arc::clone(&primary) as Arc<dyn LoadSource>));
    assert!(!relay.set_load_source(Arc::clone(&ignored) as Arc<dyn LoadSource>));

    let mut after_fut = std::pin::pin!(polled_after.next());
    assert!(futures::poll!(before_fut.as_mut()).is_pending());
    assert!(futures::poll!(after_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(before_fut.as_mut()).is_pending());
    assert!(futures::poll!(after_fut.as_mut()).is_pending());

    tokio::time::advance(Duration::from_millis(50)).await;
    for (label, fut) in [("polled_before", before_fut), ("polled_after", after_fut)] {
        let batch = timed(label, fut)
            .await
            .expect("heartbeat")
            .expect("ok batch");
        assert_eq!(start.elapsed(), Duration::from_millis(150));
        let load = batch.load.expect("load record");
        assert!(load.load_only);
        assert_eq!(load.sample, 1);
        assert_eq!(load.running_requests, 13);
    }
    assert_eq!(ignored.calls.load(Ordering::Relaxed), 0);

    let mut subscribed_after = relay.subscribe(req()).expect("subscribe after install");
    let mut late_sub_fut = std::pin::pin!(subscribed_after.next());
    assert!(futures::poll!(late_sub_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(late_sub_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    let late_batch = timed("subscribed_after", late_sub_fut)
        .await
        .expect("heartbeat")
        .expect("ok batch");
    assert_eq!(start.elapsed(), Duration::from_millis(250));
    assert_eq!(late_batch.load.expect("late load").running_requests, 13);
}

#[tokio::test(start_paused = true)]
async fn load_sample_constructors_and_placeholder_default_preserve_queue_age() {
    struct DefaultPlaceholderLoads;
    impl LoadSource for DefaultPlaceholderLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            match dp_rank? {
                0 => Some(common::EngineLoad {
                    running_requests: 1,
                    dp_rank_count: Some(3),
                    ..Default::default()
                }),
                1 => Some(common::EngineLoad {
                    running_requests: 0,
                    dp_rank_count: Some(0),
                    ..Default::default()
                }),
                2 => Some(common::EngineLoad {
                    running_requests: 2,
                    dp_rank_count: Some(3),
                    ..Default::default()
                }),
                _ => None,
            }
        }
    }

    struct ExplicitSampleLoads {
        earlier: tokio::time::Instant,
    }
    impl LoadSource for ExplicitSampleLoads {
        fn load(&self, dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            let rank = dp_rank?;
            Some(common::EngineLoad {
                running_requests: u32::try_from(rank).ok()? + 1,
                dp_rank_count: Some(3),
                ..Default::default()
            })
        }

        fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
            let record = self.load(dp_rank)?;
            match dp_rank? {
                0 => Some(LoadSample::new(
                    record,
                    Some(self.earlier.into_std()),
                    Some(self.earlier),
                )),
                1 => Some(LoadSample::unmeasured(record)),
                2 => Some(LoadSample::measured_now(record)),
                _ => None,
            }
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let req = || common::SubscribeKvEventsRequest {
        start_sequence_number: 0,
        load_records_before_first_batch: true,
        loads_only: false,
        content_hashes_only: false,
        publisher_incarnation: 0,
    };

    let unbound_a = format!("ipc://{}", dir.path().join("placeholder-a.ipc").display());
    let mut cfg_a = RelayConfig::for_publisher(&unbound_a, None, "kv", 3);
    cfg_a.load_tick = Duration::from_millis(100);
    cfg_a.heartbeat_interval = Duration::from_secs(1);
    cfg_a.heartbeat_backoff = Duration::from_secs(5);
    let relay_a = KvEventRelay::new(cfg_a);
    assert!(relay_a.set_load_source(Arc::new(DefaultPlaceholderLoads)));

    let mut stream_a = relay_a.subscribe(req()).expect("subscribe a");
    tokio::time::advance(Duration::from_millis(100)).await;
    let first = timed("rank 0", stream_a.next())
        .await
        .expect("rank 0")
        .expect("ok");
    assert_eq!(first.dp_rank, Some(0));
    assert_eq!(first.load.expect("rank 0 load").age_ms, 0);

    tokio::time::advance(Duration::from_millis(50)).await;
    let placeholder = timed("rank 1 placeholder", stream_a.next())
        .await
        .expect("rank 1")
        .expect("ok");
    assert_eq!(placeholder.dp_rank, Some(1));
    let placeholder_load = placeholder.load.expect("rank 1 load");
    assert_eq!(placeholder_load.dp_rank_count, Some(0));
    assert_eq!(placeholder_load.age_ms, 0);

    let measured = timed("rank 2 measured", stream_a.next())
        .await
        .expect("rank 2")
        .expect("ok");
    assert_eq!(measured.dp_rank, Some(2));
    let measured_load = measured.load.expect("rank 2 load");
    assert_eq!(measured_load.dp_rank_count, Some(3));
    assert_eq!(measured_load.age_ms, 50);

    let earlier = tokio::time::Instant::now();
    let unbound_b = format!("ipc://{}", dir.path().join("placeholder-b.ipc").display());
    let mut cfg_b = RelayConfig::for_publisher(&unbound_b, None, "kv", 3);
    cfg_b.load_tick = Duration::from_millis(100);
    cfg_b.heartbeat_interval = Duration::from_secs(1);
    cfg_b.heartbeat_backoff = Duration::from_secs(5);
    let relay_b = KvEventRelay::new(cfg_b);
    assert!(relay_b.set_load_source(Arc::new(ExplicitSampleLoads { earlier })));

    let mut stream_b = relay_b.subscribe(req()).expect("subscribe b");
    tokio::time::advance(Duration::from_millis(100)).await;
    let explicit = timed("explicit rank 0", stream_b.next())
        .await
        .expect("explicit rank 0")
        .expect("ok");
    assert_eq!(explicit.dp_rank, Some(0));
    assert_eq!(explicit.load.expect("explicit load").age_ms, 100);

    tokio::time::advance(Duration::from_millis(40)).await;
    let unmeasured = timed("unmeasured rank 1", stream_b.next())
        .await
        .expect("unmeasured rank 1")
        .expect("ok");
    assert_eq!(unmeasured.dp_rank, Some(1));
    assert_eq!(unmeasured.load.expect("unmeasured load").age_ms, 0);

    let measured_now = timed("measured_now rank 2", stream_b.next())
        .await
        .expect("measured_now rank 2")
        .expect("ok");
    assert_eq!(measured_now.dp_rank, Some(2));
    assert_eq!(measured_now.load.expect("measured_now load").age_ms, 40);
}

#[tokio::test]
async fn kv_event_relay_with_low_live_channel_refills_slow_subscriber_over_zmq() {
    let dir = tempfile::tempdir().expect("tempdir");
    let kv_endpoint = format!("ipc://{}", dir.path().join("kv.ipc").display());
    let mut publisher = PubSocket::new();
    timed("bind pub", publisher.bind(&kv_endpoint))
        .await
        .expect("bind pub");

    let loads = Arc::new(ThreadCheckedLoads {
        expected: std::thread::current().id(),
        running: 5,
        calls: AtomicUsize::new(0),
        progress: AtomicUsize::new(0),
    });
    let mut relay_cfg = RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1);
    relay_cfg.history_batches = 64;
    relay_cfg.history_bytes = 1024 * 1024;
    relay_cfg.heartbeat_interval = Duration::from_secs(5);
    relay_cfg.heartbeat_backoff = Duration::from_secs(10);
    let refresh_deadline = Duration::from_millis(500);
    assert!(refresh_deadline < relay_cfg.heartbeat_interval);
    let relay = KvEventRelay::with_live_channel_capacity(relay_cfg, 2);
    assert!(relay.set_load_source(Arc::clone(&loads) as Arc<dyn LoadSource>));
    relay.start();

    timed("relay subscribed", async {
        while !relay.subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(relay.subscribed());

    timed("relay receives seq 0", async {
        let mut attempt = 0u32;
        while relay.counts().relayed < 1 {
            if attempt.is_multiple_of(64) {
                publisher.send(kv_frame(0)).await.expect("publish seq 0");
            }
            attempt = attempt.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert_eq!(relay.counts().relayed, 1);

    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = VllmEngineServer::new(RelayOnlyVllm {
        relay: Arc::clone(&relay),
    });
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                let _ = shutdown_rx.await;
            })
            .await
    });

    let client = timed("connect vllm", connect_vllm(incoming_tx.clone())).await;
    let mut stream = timed("subscribe lag refill", client.subscribe_kv_events(0))
        .await
        .expect("subscribe");

    let first = timed("first batch seq 0", stream.message())
        .await
        .expect("ok")
        .expect("seq 0");
    assert_eq!(first.sequence_number, 0);
    assert!(
        first.replayed,
        "startup history catch-up is marked replayed"
    );
    assert_eq!(first.load.expect("seq 0 load").running_requests, 5);

    // Burst past live_channel_capacity=2 before reading to trigger lag refill from history.
    timed("publish burst", async {
        for seq in 1..=8u64 {
            publisher.send(kv_frame(seq)).await.expect("publish burst");
        }
    })
    .await;
    timed("relay ingests burst", async {
        while relay.counts().relayed < 9 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert_eq!(relay.counts().relayed, 9);
    assert!(loads.progress.load(Ordering::Relaxed) >= 9);

    let (seqs, seq8_stamped) = timed("read refilled burst", async {
        const MAX_LOAD_ONLY_SKIPPED: usize = 64;
        let mut seqs = Vec::with_capacity(8);
        let mut load_only_skipped = 0usize;
        let mut seq8_stamped = false;
        while seqs.len() < 8 {
            let batch = stream.message().await.expect("ok").expect("burst batch");
            if let Some(load) = &batch.load {
                assert_eq!(load.running_requests, 5);
                if load.load_only {
                    assert!(!batch.replayed);
                    load_only_skipped += 1;
                    assert!(
                        load_only_skipped <= MAX_LOAD_ONLY_SKIPPED,
                        "too many load_only frames while draining refilled burst"
                    );
                    continue;
                }
                if batch.sequence_number == 8 {
                    seq8_stamped = true;
                }
            }
            assert!(
                !batch.replayed,
                "a lag refill carries no mark: its age is the subscriber's own delay"
            );
            assert_eq!(batch.events.len(), 1, "expected 1 event in {batch:?}");
            let Some(common::kv_cache_event::Data::Stored(stored)) = &batch.events[0].data else {
                panic!("expected Stored event, got {:?}", batch.events[0].data);
            };
            let hashes: Vec<i64> = stored.blocks.iter().map(|b| b.block_hash).collect();
            assert_eq!(
                hashes,
                vec![i64::try_from(batch.sequence_number + 1).expect("hash fits i64")]
            );
            seqs.push(batch.sequence_number);
        }
        (seqs, seq8_stamped)
    })
    .await;
    assert_eq!(seqs, (1..=8).collect::<Vec<_>>());
    if !seq8_stamped {
        let refresh = tokio::time::timeout(refresh_deadline, stream.message())
            .await
            .expect("trailing refresh arrived before heartbeat interval")
            .expect("ok")
            .expect("trailing refresh batch");
        assert_eq!(refresh.sequence_number, 8);
        assert!(refresh.events.is_empty());
        assert!(!refresh.replayed);
        let load = refresh.load.expect("trailing refresh load");
        assert!(load.load_only);
        assert_eq!(load.running_requests, 5);
    }
    assert!(
        relay.counts().subscribers_lagged >= 1,
        "expected lag refill with live_channel_capacity=2, counts={:?}",
        relay.counts()
    );

    drop(stream);
    drop(client);
    drop(incoming_tx);
    let _ = shutdown_tx.send(());
    timed("lag refill server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
}

#[test]
#[should_panic(expected = "capacity")]
fn with_live_channel_capacity_rejects_zero() {
    let cfg = RelayConfig::for_publisher("ipc:///tmp/unused", None, "kv", 1);
    let _ = KvEventRelay::with_live_channel_capacity(cfg, 0);
}

#[tokio::test(start_paused = true)]
async fn kv_event_relay_with_in_process_transport_streams_over_duplex_on_paused_clock() {
    struct ChannelSub(mpsc::UnboundedReceiver<Result<FrameMessage, String>>);
    impl SubFrameStream for ChannelSub {
        fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>> {
            Box::pin(async move {
                match self.0.recv().await {
                    Some(item) => item,
                    None => std::future::pending().await,
                }
            })
        }
    }

    struct VecReplay(VecDeque<Result<FrameMessage, String>>);
    impl ReplayFrameStream for VecReplay {
        fn recv(&mut self) -> BoxFuture<'_, Result<FrameMessage, String>> {
            let next = self.0.pop_front();
            Box::pin(async move {
                match next {
                    Some(item) => item,
                    None => std::future::pending().await,
                }
            })
        }
    }

    struct SmokeTransport {
        sub_rx: Mutex<Option<mpsc::UnboundedReceiver<Result<FrameMessage, String>>>>,
        gap_frame: FrameMessage,
        end_marker: FrameMessage,
    }
    impl ZmqFrameTransport for SmokeTransport {
        fn subscribe(
            &self,
            _endpoint: &str,
            _topic: &str,
        ) -> BoxFuture<'_, Result<Box<dyn SubFrameStream>, Status>> {
            let rx = self.sub_rx.lock().expect("lock").take();
            Box::pin(async move {
                rx.map(|rx| Box::new(ChannelSub(rx)) as Box<dyn SubFrameStream>)
                    .ok_or_else(|| Status::failed_precondition("duplicate subscribe"))
            })
        }

        fn open_replay(
            &self,
            _endpoint: &str,
            from: u64,
        ) -> BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
            let frames = match from {
                0 => vec![Ok(self.end_marker.clone())],
                1 => vec![Ok(self.gap_frame.clone()), Ok(self.end_marker.clone())],
                other => return Box::pin(async move { Err(format!("unexpected from {other}")) }),
            };
            Box::pin(
                async move { Ok(Box::new(VecReplay(frames.into())) as Box<dyn ReplayFrameStream>) },
            )
        }
    }

    let start = tokio::time::Instant::now();
    let (live_tx, live_rx) = mpsc::unbounded_channel();
    let end_marker = vec![
        Bytes::new(),
        Bytes::new(),
        Bytes::from_static(&[0xff; 8]),
        Bytes::new(),
    ];
    let gap_frame = vec![
        Bytes::new(),
        Bytes::new(),
        Bytes::copy_from_slice(&1u64.to_be_bytes()),
        Bytes::from(kv_payload(1)),
    ];
    let transport = Arc::new(SmokeTransport {
        sub_rx: Mutex::new(Some(live_rx)),
        gap_frame,
        end_marker,
    });

    let cfg = RelayConfig::from_sources(
        vec![RankSource {
            rank: 0,
            endpoint: "inproc://smoke-live".into(),
            replay_endpoint: Some("inproc://smoke-replay".into()),
            topic: None,
        }],
        "kv",
    );
    let relay = KvEventRelay::with_transport(cfg, None, transport);
    relay.start();
    for _ in 0..1_000 {
        if relay.subscribed() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(relay.subscribed());

    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = VllmEngineServer::new(RelayOnlyVllm {
        relay: Arc::clone(&relay),
    });
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                let _ = shutdown_rx.await;
            })
            .await
    });

    let client = timed("connect vllm", connect_vllm(incoming_tx.clone())).await;
    let mut stream = timed("subscribe inproc", client.subscribe_kv_events(0))
        .await
        .expect("subscribe");

    let live_msg = |seq: u64| {
        vec![
            Bytes::from_static(b"kv"),
            Bytes::copy_from_slice(&seq.to_be_bytes()),
            Bytes::from(kv_payload(seq)),
        ]
    };
    live_tx.send(Ok(live_msg(0))).expect("seq 0");
    live_tx.send(Ok(live_msg(2))).expect("seq 2");

    let mut seqs = Vec::with_capacity(3);
    let mut stored_hashes = Vec::with_capacity(3);
    for _ in 0..3 {
        let batch = timed("read inproc batch", stream.message())
            .await
            .expect("ok")
            .expect("batch");
        seqs.push(batch.sequence_number);
        assert_eq!(batch.events.len(), 1, "expected 1 event in {batch:?}");
        let Some(common::kv_cache_event::Data::Stored(stored)) = &batch.events[0].data else {
            panic!("expected Stored event, got {:?}", batch.events[0].data);
        };
        let hashes: Vec<i64> = stored.blocks.iter().map(|b| b.block_hash).collect();
        stored_hashes.push(hashes);
    }
    assert_eq!(seqs, vec![0, 1, 2]);
    assert_eq!(stored_hashes, vec![vec![1], vec![2], vec![3]]);
    assert_eq!(relay.counts().gap_batches_recovered, 1);
    assert_eq!(start.elapsed(), Duration::ZERO);

    drop(stream);
    drop(client);
    drop(incoming_tx);
    let _ = shutdown_tx.send(());
    timed("inproc server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
}

#[tokio::test]
async fn in_process_servicer_serves_a_supplied_relay_of_two_ranks_over_duplex() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ipc = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let parallel_config: BTreeMap<String, OpaqueValue> = BTreeMap::from([
        ("data_parallel_size".into(), 2.into()),
        ("tensor_parallel_size".into(), 4.into()),
        ("data_parallel_master_ip".into(), "127.0.0.1".into()),
        (
            "_data_parallel_master_port_list".into(),
            [31001, 31002].into_iter().collect(),
        ),
    ]);
    let config = VllmServicerConfig {
        servicer: ServicerConfig {
            engine_count: 2,
            ..ServicerConfig::new("127.0.0.1:0", ipc("engine"), ipc("handshake"))
        },
        model: VllmModelInfo {
            model_path: "org/inproc-smoke".to_string(),
            is_generation: true,
            data_parallel_size: 2,
            ..Default::default()
        },
        parallel_config: parallel_config.clone(),
        media_processor: None,
    };
    let sources = (0..2).map(|rank| RankSource {
        rank,
        endpoint: ipc(&format!("unbound-{rank}")),
        replay_endpoint: None,
        topic: None,
    });
    let mut relay = RelayConfig::from_sources(sources.collect(), "kv");
    relay.load_tick = Duration::from_millis(20);
    let relay = KvEventRelay::new(relay);
    let servicer = VllmInProcessServicer::new(config, Some(relay)).expect("build servicer");
    let handle: VllmInProcessHandle = servicer.handle();
    assert!(!handle.engine_ready());

    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(
        servicer.serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async {
            shutdown_rx.await.unwrap_or(Duration::ZERO)
        }),
    );
    let handshake = ipc("handshake");
    let engines = (0..2).map(|rank| {
        let ready = EngineCoreReadyResponse {
            vllm_version: "0.33.0".to_string(),
            data_parallel_rank: rank,
            data_parallel_size: 2,
            ..default_ready_response()
        };
        connect_to_frontend(&handshake, EngineId::from_engine_index(rank), ready)
    });
    let engines = timed("handshakes", try_join_all(engines)).await;
    let engines = engines.expect("handshakes");
    for engine in &engines {
        assert_eq!(engine.init.parallel_config, parallel_config);
    }
    let mut engines = engines.into_iter();
    let (mut rank0_in, mut rank0_out) = engines.next().expect("rank 0").split();
    let (mut rank1_in, mut rank1_out) = engines.next().expect("rank 1").split();
    timed("engine ready", async {
        while !handle.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert_eq!(handle.last_error(), None);

    let client = timed("connect vllm", connect_vllm(incoming_tx.clone())).await;
    let (health, ()) = tokio::join!(
        timed("health check", client.health_check()),
        timed("answer health probe", async {
            let (rank, probe) = loop {
                let (rank, inbound) = tokio::select! {
                    inbound = rank0_in.recv() => (0u32, inbound),
                    inbound = rank1_in.recv() => (1u32, inbound),
                };
                match inbound.expect("probe add") {
                    EngineInbound::Add(probe) => break (rank, probe),
                    EngineInbound::StartDpWave { .. } => continue,
                    other => panic!("expected Add, got {other:?}"),
                }
            };
            let out = if rank == 0 {
                &mut rank0_out
            } else {
                &mut rank1_out
            };
            let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: rank,
                outputs: vec![EngineCoreOutput {
                    request_id: probe.request_id.clone().into(),
                    new_token_ids: vec![7],
                    finish_reason: Some(EngineCoreFinishReason::Length),
                    ..Default::default()
                }],
                finished_requests: Some(BTreeSet::from([probe.request_id])),
                ..Default::default()
            });
            out.send_outputs(&batch).await.expect("probe output");
        }),
    );
    assert!(health.expect("health check").healthy);
    let mut stream = timed("subscribe", client.subscribe_kv_events_with_load_records(0))
        .await
        .expect("subscribe");
    let ranks = timed("a heartbeat of each rank", async {
        let mut ranks = BTreeSet::new();
        while ranks.len() < 2 {
            let batch = stream.message().await.expect("ok batch");
            let batch = batch.expect("heartbeat");
            assert!(batch.load.expect("load record").load_only);
            ranks.insert(batch.dp_rank);
        }
        ranks
    })
    .await;
    assert_eq!(ranks, BTreeSet::from([Some(0), Some(1)]));

    drop((stream, client));
    let _ = shutdown_tx.send(Duration::ZERO);
    timed("servicer stop", server)
        .await
        .expect("join")
        .expect("clean stop");
    assert!(!handle.engine_ready());
}
