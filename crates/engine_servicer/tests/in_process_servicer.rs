#![expect(
    clippy::expect_used,
    reason = "integration tests assert setup and protocol invariants directly"
)]

use std::{
    io,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as std_mpsc, Arc, Mutex, PoisonError,
    },
    thread::ThreadId,
    time::Duration,
};

use engine_servicer::{
    kv_events::RankSource,
    vllm::{
        BoxFuture, MediaError, MediaProcessor, MediaRequest, ProcessedMedia, VllmModelInfo,
        VllmServicerConfig, PIXEL_MODALITIES,
    },
    KvEventRelay, LoadSample, LoadSource, RelayConfig, ServicerConfig, ServicerError,
    VllmInProcessServicer,
};
use engine_zmq_client::mock_engine::{connect_to_frontend, default_ready_response};
use futures::StreamExt;
use serde_json::json;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_client::VllmEngineClient as ProtoVllmEngineClient,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    Channel, NoopTraceInjector, VllmEngineClient,
};
use tokio::sync::{mpsc, oneshot, Notify};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{transport::server::Connected, Request, Response, Status};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};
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

fn kv_frame(seq: u64) -> ZmqMessage {
    kv_frame_with_tokens(seq, 4)
}

fn kv_frame_with_tokens(seq: u64, token_count: usize) -> ZmqMessage {
    let events = vec![json!({
        "type": "BlockStored",
        "block_hashes": [i64::try_from(seq + 1).expect("hash")],
        "parent_block_hash": null,
        "token_ids": vec![100_000u32; token_count],
        "block_size": i64::try_from(token_count).expect("block_size"),
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })];
    let body = rmp_serde::to_vec_named(&json!([1_700_000_000.0, events, 0])).expect("encode");
    let mut msg = ZmqMessage::from(b"kv".to_vec());
    msg.push_back(seq.to_be_bytes().to_vec().into());
    msg.push_back(body.into());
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
    let unmeasured_load = unmeasured.load.expect("unmeasured load");
    assert_eq!(unmeasured_load.dp_rank_count, Some(0));
    assert_eq!(unmeasured_load.age_ms, 0);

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

    let seqs = timed("read refilled burst", async {
        let mut seqs = Vec::new();
        while seqs.len() < 8 {
            let batch = stream.message().await.expect("ok").expect("burst batch");
            if batch.load.as_ref().is_some_and(|load| load.load_only) {
                continue;
            }
            assert_eq!(batch.load.expect("burst load").running_requests, 5);
            seqs.push(batch.sequence_number);
        }
        seqs
    })
    .await;
    assert_eq!(seqs, (1..=8).collect::<Vec<_>>());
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

fn test_vllm_config(dir: &std::path::Path) -> VllmServicerConfig {
    let mut servicer = ServicerConfig::new(
        "127.0.0.1:0",
        format!("ipc://{}", dir.join("engine").display()),
        format!("ipc://{}", dir.join("handshake").display()),
    );
    servicer.engine_startup_timeout = Duration::from_secs(60);
    servicer.engine_startup_ceiling = None;
    VllmServicerConfig {
        servicer,
        model: VllmModelInfo {
            model_path: "org/model".to_string(),
            served_model_name: "served".to_string(),
            tokenizer_path: "org/model".to_string(),
            is_generation: true,
            max_context_length: 4096,
            vocab_size: 1024,
            data_parallel_size: 1,
            ..Default::default()
        },
        parallel_config: Default::default(),
        media_processor: None,
    }
}

fn is_lazy_relay_start() -> bool {
    std::env::var("SMG_KV_EVENT_RELAY_START")
        .ok()
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("lazy"))
}

struct TrackedDuplex {
    inner: tokio::io::DuplexStream,
    flushes: Arc<AtomicUsize>,
    shutdowns: Arc<AtomicUsize>,
}

impl Connected for TrackedDuplex {
    type ConnectInfo = <tokio::io::DuplexStream as Connected>::ConnectInfo;

    fn connect_info(&self) -> Self::ConnectInfo {
        self.inner.connect_info();
    }
}

impl tokio::io::AsyncRead for TrackedDuplex {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        std::pin::Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl tokio::io::AsyncWrite for TrackedDuplex {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<io::Result<usize>> {
        std::pin::Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        self.flushes.fetch_add(1, Ordering::Relaxed);
        std::pin::Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        self.shutdowns.fetch_add(1, Ordering::Relaxed);
        std::pin::Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

async fn connect_tracked_channel(
    incoming_tx: mpsc::UnboundedSender<io::Result<TrackedDuplex>>,
    flushes: Arc<AtomicUsize>,
    shutdowns: Arc<AtomicUsize>,
) -> Channel {
    Channel::connect_with_connector(move || {
        let tx = incoming_tx.clone();
        let flushes = Arc::clone(&flushes);
        let shutdowns = Arc::clone(&shutdowns);
        async move {
            let (client_io, server_io) = tokio::io::duplex(64 * 1024);
            tx.send(Ok(TrackedDuplex {
                inner: server_io,
                flushes,
                shutdowns,
            }))
            .map_err(|_| io::Error::new(io::ErrorKind::ConnectionRefused, "server stopped"))?;
            Ok(client_io)
        }
    })
    .await
    .expect("connect tracked in-memory channel")
}

struct ReleaseOnDrop(Option<std_mpsc::SyncSender<()>>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

struct DropNotifier {
    dropping: Option<Arc<Notify>>,
    release: Option<Arc<Mutex<std_mpsc::Receiver<()>>>>,
    dropped: Arc<AtomicBool>,
    done: Arc<Notify>,
}

impl Drop for DropNotifier {
    fn drop(&mut self) {
        if let Some(dropping) = &self.dropping {
            dropping.notify_one();
        }
        if let Some(release) = &self.release {
            let _ = release
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .recv();
        }
        self.dropped.store(true, Ordering::Release);
        self.done.notify_one();
    }
}

struct BlockingMediaProcessor {
    started: Arc<Notify>,
    dropping: Option<Arc<Notify>>,
    release: Option<Arc<Mutex<std_mpsc::Receiver<()>>>>,
    dropped: Arc<AtomicBool>,
    done: Arc<Notify>,
    block_probe: bool,
}

impl BlockingMediaProcessor {
    fn guard(&self) -> DropNotifier {
        DropNotifier {
            dropping: self.dropping.clone(),
            release: self.release.clone(),
            dropped: Arc::clone(&self.dropped),
            done: Arc::clone(&self.done),
        }
    }
}

impl MediaProcessor for BlockingMediaProcessor {
    fn name(&self) -> &str {
        "blocking"
    }

    fn schemes(&self) -> String {
        "https".to_string()
    }

    fn source(&self) -> &str {
        "test"
    }

    fn max_inflight(&self) -> usize {
        1
    }

    fn modalities(&self) -> &'static [&'static str] {
        PIXEL_MODALITIES
    }

    fn applies_item_hints(&self) -> bool {
        false
    }

    fn probe(&self) -> BoxFuture<bool> {
        if !self.block_probe {
            return Box::pin(async { true });
        }
        let started = Arc::clone(&self.started);
        let guard = self.guard();
        Box::pin(async move {
            let _guard = guard;
            started.notify_one();
            std::future::pending().await
        })
    }

    fn process(&self, _request: MediaRequest) -> BoxFuture<Result<ProcessedMedia, MediaError>> {
        let started = Arc::clone(&self.started);
        let guard = self.guard();
        Box::pin(async move {
            let _guard = guard;
            started.notify_one();
            std::future::pending().await
        })
    }
}

fn media_generate_request(id: &str) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: "describe".to_string(),
                input_ids: vec![1, 2, 3],
            },
        )),
        media_refs: Some(vllm::MediaRefs {
            items: vec![vllm::MediaRef {
                modality: common::Modality::Image as i32,
                url: "https://example.com/x.png".to_string(),
                ..Default::default()
            }],
        }),
        stream: true,
        ..Default::default()
    }
}

#[tokio::test(start_paused = true)]
async fn vllm_in_process_serves_over_duplex_with_forced_drain_and_last_error() {
    let start = tokio::time::Instant::now();
    let dir = tempfile::tempdir().expect("tempdir");
    let mut cfg = test_vllm_config(dir.path());
    cfg.servicer.engine_startup_timeout = Duration::from_secs(2);
    let servicer = VllmInProcessServicer::new(cfg, None).expect("servicer");
    let handle = servicer.handle();
    assert!(!handle.engine_ready());
    assert!(handle.last_error().is_none());

    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            }),
    );

    let flushes = Arc::new(AtomicUsize::new(0));
    let shutdowns = Arc::new(AtomicUsize::new(0));
    let probe_ch = timed(
        "probe connect",
        connect_tracked_channel(
            incoming_tx.clone(),
            Arc::clone(&flushes),
            Arc::clone(&shutdowns),
        ),
    )
    .await;
    let probe = VllmEngineClient::from_channel(probe_ch, Arc::new(NoopTraceInjector));
    let info = timed("get_model_info", probe.get_model_info())
        .await
        .expect("model info");
    assert_eq!(info.model_path, "org/model");
    assert_eq!(info.max_context_length, 4096);
    drop(probe);
    for _ in 0..256 {
        if shutdowns.load(Ordering::Relaxed) > 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(shutdowns.load(Ordering::Relaxed) >= 1);
    assert!(flushes.load(Ordering::Relaxed) >= 1);

    let channel = timed(
        "client connect",
        connect_tracked_channel(incoming_tx.clone(), flushes, shutdowns),
    )
    .await;
    let client = VllmEngineClient::from_channel(channel.clone(), Arc::new(NoopTraceInjector));
    let mut health_client = HealthClient::new(channel);

    let health = timed("health starting", client.health_check())
        .await
        .expect("health");
    assert!(!health.healthy);
    assert_eq!(health.message, "Engine is starting");

    handle.set_ready(false);
    let warming = timed("health warming", client.health_check())
        .await
        .expect("warming");
    assert_eq!(warming.message, "Warming up");

    handle.set_serving(false);
    let draining = timed("health draining", client.health_check())
        .await
        .expect("draining");
    assert_eq!(draining.message, "Draining");
    handle.set_ready(true);
    handle.set_serving(true);

    let grpc_health = timed(
        "grpc health check",
        health_client.check(HealthCheckRequest {
            service: "vllm.grpc.engine.VllmEngine".to_string(),
        }),
    )
    .await
    .expect("grpc health")
    .into_inner();
    assert_eq!(grpc_health.status, ServingStatus::NotServing as i32);

    let err = timed("subscribe refused", client.subscribe_kv_events(0))
        .await
        .expect_err("subscribe refused before engine ready");
    assert_eq!(err.code(), tonic::Code::Unavailable);
    assert_eq!(start.elapsed(), Duration::ZERO);

    timed("last_error recorded on startup timeout", async {
        while handle.last_error().is_none() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await;
    let last_error = handle.last_error().expect("startup timeout recorded");
    assert!(
        last_error.contains("vLLM engine connection failed"),
        "{last_error}"
    );
    let failed_health = timed("health failed", client.health_check())
        .await
        .expect("failed health");
    assert_eq!(failed_health.message, "Engine connection failed");

    let mut watch = timed(
        "health watch open",
        health_client.watch(HealthCheckRequest {
            service: "vllm.grpc.engine.VllmEngine".to_string(),
        }),
    )
    .await
    .expect("health watch")
    .into_inner();
    let watched = timed("health watch initial", watch.message())
        .await
        .expect("ok")
        .expect("initial status");
    assert_eq!(watched.status, ServingStatus::NotServing as i32);

    let grace = Duration::from_secs(5);
    let drain_started = tokio::time::Instant::now();
    shutdown_tx.send(grace).expect("trigger shutdown");
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_secs(4)).await;
    assert!(!server.is_finished(), "drain grace has not elapsed yet");
    tokio::time::advance(Duration::from_secs(1)).await;
    timed("server shutdown after drain grace", server)
        .await
        .expect("server join")
        .expect("clean shutdown");
    let drain_elapsed = drain_started.elapsed();
    assert!(
        (Duration::from_secs(4)..=Duration::from_secs(6)).contains(&drain_elapsed),
        "forced drain elapsed {drain_elapsed:?}, expected 4s..=6s"
    );
    assert!(
        !matches!(
            timed("health watch closed at deadline", watch.message()).await,
            Ok(Some(_))
        ),
        "open Watch stream must terminate once forced drain finishes"
    );
    assert!(!handle.engine_ready());
    assert!(handle.last_error().is_none());
    assert!(handle.kv_relay().is_none());
    drop(watch);
    drop(health_client);
    drop(client);
    drop(incoming_tx);
}

#[tokio::test]
async fn vllm_in_process_routes_and_tcp_incoming_work() {
    let dir = tempfile::tempdir().expect("tempdir");
    let servicer =
        VllmInProcessServicer::new(test_vllm_config(dir.path()), None).expect("servicer");
    let handle = servicer.handle();
    let routes = servicer.into_routes();

    let mut proto_client = ProtoVllmEngineClient::new(routes.clone());
    let info = timed(
        "direct get_model_info",
        proto_client.get_model_info(vllm::GetModelInfoRequest {}),
    )
    .await
    .expect("model info")
    .into_inner();
    assert_eq!(info.served_model_name, "served");

    let mut health_client = HealthClient::new(routes);
    let status = timed(
        "direct health check",
        health_client.check(HealthCheckRequest {
            service: String::new(),
        }),
    )
    .await
    .expect("health check")
    .into_inner()
    .status;
    assert_eq!(status, ServingStatus::NotServing as i32);
    assert!(!handle.engine_ready());

    let tcp_servicer =
        VllmInProcessServicer::new(test_vllm_config(dir.path()), None).expect("tcp servicer");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server =
        tokio::spawn(tcp_servicer.serve_with_incoming_shutdown(
            VllmInProcessServicer::tcp_incoming(listener),
            async move { shutdown_rx.await.unwrap_or(Duration::ZERO) },
        ));

    let tcp = timed("tcp connect", tokio::net::TcpStream::connect(addr))
        .await
        .expect("tcp connect");
    let ch = timed("tcp channel", Channel::connect_io(tcp))
        .await
        .expect("tcp channel");
    let client = VllmEngineClient::from_channel(ch, Arc::new(NoopTraceInjector));
    let tcp_info = timed("tcp get_model_info", client.get_model_info())
        .await
        .expect("tcp model info");
    assert_eq!(tcp_info.served_model_name, "served");

    drop(client);
    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    timed("tcp server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
}

#[tokio::test]
async fn in_process_vllm_connected_shutdown_releases_data_sockets_and_refills_lag() {
    let dir = tempfile::tempdir().expect("tempdir");
    let kv_endpoint = format!("ipc://{}", dir.path().join("kv.ipc").display());
    let mut publisher = PubSocket::new();
    timed("bind pub", publisher.bind(&kv_endpoint))
        .await
        .expect("bind pub");

    let mut relay_cfg = RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1);
    relay_cfg.history_batches = 64;
    relay_cfg.history_bytes = 4 * 1024 * 1024;
    let relay = KvEventRelay::with_live_channel_capacity(relay_cfg, 2);

    let config = test_vllm_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    assert!(handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("install relay")
        .is_none());

    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            }),
    );

    let engine = timed(
        "mock engine handshake",
        connect_to_frontend(&handshake, b"engine-0", default_ready_response()),
    )
    .await
    .expect("mock engine handshake");
    relay.start();
    timed("engine ready and relay subscribed", async {
        while !(handle.engine_ready() && relay.subscribed()) {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(handle.engine_ready());
    assert!(handle.last_error().is_none());
    assert!(relay.subscribed());
    let input_path = engine.init.addresses.inputs[0]
        .strip_prefix("ipc://")
        .expect("ipc input");
    let output_path = engine.init.addresses.outputs[0]
        .strip_prefix("ipc://")
        .expect("ipc output");
    assert!(tokio::net::UnixStream::connect(input_path).await.is_ok());
    assert!(tokio::net::UnixStream::connect(output_path).await.is_ok());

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

    let client = timed("connect vllm", connect_vllm(incoming_tx.clone())).await;
    let mut health_client = HealthClient::new(client.channel().clone());
    let health = timed(
        "grpc health serving",
        health_client.check(HealthCheckRequest {
            service: "vllm.grpc.engine.VllmEngine".to_string(),
        }),
    )
    .await
    .expect("health")
    .into_inner();
    assert_eq!(health.status, ServingStatus::Serving as i32);

    let mut stream = timed("subscribe lag refill", client.subscribe_kv_events(0))
        .await
        .expect("subscribe");
    let first = timed("first batch seq 0", stream.message())
        .await
        .expect("ok")
        .expect("seq 0");
    assert_eq!(first.sequence_number, 0);
    assert!(first.load.is_some());

    let burst_len = 16u64;
    timed("publish backpressured burst", async {
        for seq in 1..=burst_len {
            publisher
                .send(kv_frame_with_tokens(seq, 16_384))
                .await
                .expect("publish burst");
            while relay.counts().relayed <= seq {
                tokio::task::yield_now().await;
            }
        }
    })
    .await;
    assert_eq!(relay.counts().relayed, burst_len + 1);

    let seqs = timed("read refilled burst", async {
        let mut seqs = Vec::new();
        while seqs.len() < usize::try_from(burst_len).expect("burst_len") {
            let batch = stream.message().await.expect("ok").expect("burst batch");
            if batch.load.as_ref().is_some_and(|load| load.load_only) {
                continue;
            }
            assert!(batch.load.is_some());
            seqs.push(batch.sequence_number);
        }
        seqs
    })
    .await;
    assert_eq!(seqs, (1..=burst_len).collect::<Vec<_>>());
    assert!(relay.counts().subscribers_lagged >= 1);

    drop(stream);
    drop(health_client);
    drop(client);
    drop(incoming_tx);
    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    timed("lag refill server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
    assert!(!handle.engine_ready());
    assert!(handle.kv_relay().is_none());
    assert!(
        tokio::net::UnixStream::connect(input_path).await.is_err(),
        "ZMQ input IPC socket must be closed before serve_with_incoming_shutdown returns"
    );
    assert!(
        tokio::net::UnixStream::connect(output_path).await.is_err(),
        "ZMQ output IPC socket must be closed before serve_with_incoming_shutdown returns"
    );
    drop(engine);
    drop(handle);
}

#[tokio::test]
async fn in_process_vllm_shutdown_during_pending_handshake_releases_endpoint_for_rebind() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config1 = test_vllm_config(dir.path());
    let handshake = config1.servicer.handshake_address.clone();
    let endpoint = handshake
        .strip_prefix("ipc://")
        .expect("ipc handshake")
        .to_string();
    let data_base = config1
        .servicer
        .ipc_base_url
        .strip_prefix("ipc://")
        .expect("ipc base")
        .to_string();

    let servicer1 = VllmInProcessServicer::new(config1, None).expect("servicer 1");
    let handle1 = servicer1.handle();
    let (_incoming_tx1, incoming_rx1) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx1, shutdown_rx1) = oneshot::channel::<Duration>();
    #[expect(
        clippy::disallowed_methods,
        reason = "awaited before starting servicer 2"
    )]
    let server1 =
        tokio::spawn(servicer1.serve_with_incoming_shutdown(
            UnboundedReceiverStream::new(incoming_rx1),
            async move { shutdown_rx1.await.unwrap_or(Duration::ZERO) },
        ));

    timed("handshake endpoint bound", async {
        while std::fs::metadata(&endpoint).is_err() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(!handle1.engine_ready());

    shutdown_tx1.send(Duration::ZERO).expect("shutdown 1");
    timed("servicer 1 shutdown", server1)
        .await
        .expect("server 1 join")
        .expect("server 1 clean exit");
    assert!(std::fs::metadata(&endpoint).is_err());
    assert!(std::fs::metadata(format!("{data_base}-in.sock")).is_err());
    assert!(std::fs::metadata(format!("{data_base}-out.sock")).is_err());

    let servicer2 =
        VllmInProcessServicer::new(test_vllm_config(dir.path()), None).expect("servicer 2");
    let handle2 = servicer2.handle();
    let (_incoming_tx2, incoming_rx2) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx2, shutdown_rx2) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server2 =
        tokio::spawn(servicer2.serve_with_incoming_shutdown(
            UnboundedReceiverStream::new(incoming_rx2),
            async move { shutdown_rx2.await.unwrap_or(Duration::ZERO) },
        ));

    let engine = timed(
        "second servicer mock engine handshake",
        connect_to_frontend(&handshake, b"engine-0", default_ready_response()),
    )
    .await
    .expect("second servicer handshake");
    timed("second servicer engine ready", async {
        while !handle2.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(handle2.engine_ready());

    shutdown_tx2.send(Duration::ZERO).expect("shutdown 2");
    timed("servicer 2 shutdown", server2)
        .await
        .expect("server 2 join")
        .expect("server 2 clean exit");
    assert!(!handle2.engine_ready());
    assert!(
        tokio::net::UnixStream::connect(format!("{data_base}-in.sock"))
            .await
            .is_err()
    );
    assert!(
        tokio::net::UnixStream::connect(format!("{data_base}-out.sock"))
            .await
            .is_err()
    );
    drop(engine);
}

#[test]
fn vllm_in_process_install_kv_relay_from_sync_thread_pre_and_mid_serve() {
    let dir = tempfile::tempdir().expect("tempdir");
    let kv_endpoint = format!("ipc://{}", dir.path().join("kv-pre.ipc").display());
    let mut pre_cfg = RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1);
    pre_cfg.history_batches = 64;
    pre_cfg.history_bytes = 1024 * 1024;
    let relay = KvEventRelay::with_live_channel_capacity(pre_cfg, 4);
    let servicer =
        VllmInProcessServicer::new(test_vllm_config(dir.path()), None).expect("servicer");
    let handle = servicer.handle();
    assert!(handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("pre-serve install")
        .is_none());
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("pre-installed relay"),
        &relay
    ));

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build runtime");
    rt.block_on(async move {
        let mut publisher = PubSocket::new();
        timed("bind pub", publisher.bind(&kv_endpoint))
            .await
            .expect("bind pub");
        let (_incoming_tx, incoming_rx) =
            mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
        let server =
            tokio::spawn(servicer.serve_with_incoming_shutdown(
                UnboundedReceiverStream::new(incoming_rx),
                async move { shutdown_rx.await.unwrap_or(Duration::ZERO) },
            ));
        if is_lazy_relay_start() {
            relay.start();
        }
        timed("pre-installed relay receives frame", async {
            let mut attempt = 0u32;
            while relay.counts().relayed < 1 {
                if attempt.is_multiple_of(64) {
                    publisher.send(kv_frame(0)).await.expect("publish");
                }
                attempt = attempt.wrapping_add(1);
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert_eq!(relay.counts().relayed, 1);

        let replacement_endpoint = format!("ipc://{}", dir.path().join("kv-rep.ipc").display());
        let mut replacement_pub = PubSocket::new();
        timed(
            "bind replacement pub",
            replacement_pub.bind(&replacement_endpoint),
        )
        .await
        .expect("bind replacement pub");
        let mut rep_cfg = RelayConfig::for_publisher(&replacement_endpoint, None, "kv", 1);
        rep_cfg.history_batches = 64;
        rep_cfg.history_bytes = 1024 * 1024;
        let replacement = KvEventRelay::with_live_channel_capacity(rep_cfg, 4);

        let sync_handle = handle.clone();
        let sync_replacement = Arc::clone(&replacement);
        let replaced = std::thread::spawn(move || sync_handle.install_kv_relay(sync_replacement))
            .join()
            .expect("mid-serve install from sync thread must not panic")
            .expect("mid-serve replacement install");
        assert!(Arc::ptr_eq(
            &replaced.expect("replaced pre-serve relay"),
            &relay
        ));

        assert!(Arc::ptr_eq(
            &handle.kv_relay().expect("replacement relay"),
            &replacement
        ));
        if is_lazy_relay_start() {
            replacement.start();
        }
        timed("replacement relay receives frame", async {
            let mut attempt = 0u32;
            while replacement.counts().relayed < 1 {
                if attempt.is_multiple_of(64) {
                    replacement_pub
                        .send(kv_frame(0))
                        .await
                        .expect("publish replacement");
                }
                attempt = attempt.wrapping_add(1);
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert_eq!(replacement.counts().relayed, 1);

        shutdown_tx.send(Duration::ZERO).expect("shutdown");
        timed("deferred relay server shutdown", server)
            .await
            .expect("server join")
            .expect("clean exit");
    });
}

#[tokio::test]
async fn in_process_vllm_cancels_in_flight_media_task_on_shutdown_and_abort() {
    let dir = tempfile::tempdir().expect("tempdir");
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let done = Arc::new(Notify::new());
    let mut cfg = test_vllm_config(dir.path());
    cfg.media_processor = Some(Arc::new(BlockingMediaProcessor {
        started: Arc::clone(&started),
        dropping: None,
        release: None,
        dropped: Arc::clone(&dropped),
        done: Arc::clone(&done),
        block_probe: false,
    }));
    let handshake = cfg.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(cfg, None).expect("servicer");
    let handle = servicer.handle();
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            }),
    );

    let engine = timed(
        "media shutdown handshake",
        connect_to_frontend(&handshake, b"engine-0", default_ready_response()),
    )
    .await
    .expect("handshake");
    timed("media shutdown engine ready", async {
        while !handle.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;

    let client = timed("media shutdown connect", connect_vllm(incoming_tx.clone())).await;
    let gen_client = client.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let rpc = tokio::spawn(async move {
        gen_client
            .generate(media_generate_request("m-shutdown"))
            .await
    });
    timed("media task started", started.notified()).await;
    assert!(!dropped.load(Ordering::Acquire));

    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    timed("media servicer shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
    assert!(
        dropped.load(Ordering::Acquire),
        "in-flight media task must exit before serve_with_incoming_shutdown returns"
    );
    assert!(timed("media rpc ended", rpc)
        .await
        .expect("rpc join")
        .is_err());
    drop(client);
    drop(incoming_tx);
    drop(engine);

    let dir2 = tempfile::tempdir().expect("tempdir 2");
    let started2 = Arc::new(Notify::new());
    let dropped2 = Arc::new(AtomicBool::new(false));
    let done2 = Arc::new(Notify::new());
    let mut cfg2 = test_vllm_config(dir2.path());
    cfg2.media_processor = Some(Arc::new(BlockingMediaProcessor {
        started: Arc::clone(&started2),
        dropping: None,
        release: None,
        dropped: Arc::clone(&dropped2),
        done: Arc::clone(&done2),
        block_probe: false,
    }));
    let handshake2 = cfg2.servicer.handshake_address.clone();
    let servicer2 = VllmInProcessServicer::new(cfg2, None).expect("servicer 2");
    let handle2 = servicer2.handle();
    let (incoming_tx2, incoming_rx2) = mpsc::unbounded_channel();
    #[expect(clippy::disallowed_methods, reason = "aborted and awaited below")]
    let server2 = tokio::spawn(servicer2.serve_with_incoming_shutdown(
        UnboundedReceiverStream::new(incoming_rx2),
        std::future::pending(),
    ));

    let engine2 = timed(
        "media abort handshake",
        connect_to_frontend(&handshake2, b"engine-0", default_ready_response()),
    )
    .await
    .expect("handshake 2");
    timed("media abort engine ready", async {
        while !handle2.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;

    let client2 = timed("media abort connect", connect_vllm(incoming_tx2.clone())).await;
    let mut health2 = HealthClient::new(client2.channel().clone());
    let mut watch2 = timed(
        "abort watch open",
        health2.watch(HealthCheckRequest {
            service: "vllm.grpc.engine.VllmEngine".to_string(),
        }),
    )
    .await
    .expect("watch 2")
    .into_inner();
    let initial = timed("abort watch initial", watch2.message())
        .await
        .expect("ok")
        .expect("initial");
    assert_eq!(initial.status, ServingStatus::Serving as i32);

    let gen_client2 = client2.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let rpc2 = tokio::spawn(async move {
        gen_client2
            .generate(media_generate_request("m-abort"))
            .await
    });
    timed("media abort task started", started2.notified()).await;

    server2.abort();
    assert!(timed("aborted server 2 join", server2).await.is_err());
    if !dropped2.load(Ordering::Acquire) {
        timed("media task cancelled on abort", done2.notified()).await;
    }
    assert!(dropped2.load(Ordering::Acquire));
    assert!(
        !matches!(
            timed("watch closed on abort", watch2.message()).await,
            Ok(Some(_))
        ),
        "open Watch stream must terminate on abort"
    );
    assert!(timed("media rpc 2 ended", rpc2)
        .await
        .expect("rpc 2 join")
        .is_err());
    assert!(!handle2.engine_ready());
    assert!(handle2.kv_relay().is_none());
    drop(watch2);
    drop(health2);
    drop(client2);
    drop(incoming_tx2);
    drop(engine2);
}

#[tokio::test]
async fn in_process_vllm_rejects_reusing_kv_relay_bound_to_previous_servicer() {
    let dir_a = tempfile::tempdir().expect("tempdir a");
    let kv_endpoint = format!("ipc://{}", dir_a.path().join("kv-reuse.ipc").display());
    let mut cfg = RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1);
    cfg.history_batches = 64;
    cfg.history_bytes = 1024 * 1024;
    let relay = KvEventRelay::with_live_channel_capacity(cfg, 4);

    let servicer_a =
        VllmInProcessServicer::new(test_vllm_config(dir_a.path()), None).expect("servicer a");
    let handle_a = servicer_a.handle();
    assert!(handle_a
        .install_kv_relay(Arc::clone(&relay))
        .expect("bind relay to servicer a")
        .is_none());
    let (_tx_a, rx_a) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx_a, shutdown_rx_a) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server_a = tokio::spawn(
        servicer_a.serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx_a), async move {
            shutdown_rx_a.await.unwrap_or(Duration::ZERO)
        }),
    );
    shutdown_tx_a.send(Duration::ZERO).expect("shutdown a");
    timed("servicer a shutdown", server_a)
        .await
        .expect("server a join")
        .expect("server a clean exit");

    let post_stop_relay = KvEventRelay::with_live_channel_capacity(
        RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1),
        4,
    );
    assert!(handle_a
        .install_kv_relay(Arc::clone(&post_stop_relay))
        .expect("stopped handle install is a no-op")
        .is_none());

    let dir_b = tempfile::tempdir().expect("tempdir b");
    let cfg_b = test_vllm_config(dir_b.path());
    let handshake_b = cfg_b.servicer.handshake_address.clone();
    let servicer_b = VllmInProcessServicer::new(cfg_b, None).expect("servicer b");
    let handle_b = servicer_b.handle();
    assert!(matches!(
        handle_b.install_kv_relay(Arc::clone(&relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(handle_b.kv_relay().is_none());

    let (incoming_tx_b, incoming_rx_b) = mpsc::unbounded_channel();
    let (shutdown_tx_b, shutdown_rx_b) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server_b =
        tokio::spawn(servicer_b.serve_with_incoming_shutdown(
            UnboundedReceiverStream::new(incoming_rx_b),
            async move { shutdown_rx_b.await.unwrap_or(Duration::ZERO) },
        ));
    let engine_b = timed(
        "servicer b handshake",
        connect_to_frontend(&handshake_b, b"engine-0", default_ready_response()),
    )
    .await
    .expect("handshake b");
    timed("servicer b engine ready", async {
        while !handle_b.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;

    let client_b = timed("connect servicer b", connect_vllm(incoming_tx_b.clone())).await;
    let status = timed("subscribe unset relay", client_b.subscribe_kv_events(0))
        .await
        .expect_err("relay must remain unset after rejected reuse");
    assert_eq!(status.code(), tonic::Code::Unimplemented);

    assert!(handle_b
        .install_kv_relay(Arc::clone(&post_stop_relay))
        .expect("fresh relay unbound by stopped servicer a succeeds on b")
        .is_none());
    assert!(matches!(
        handle_b.install_kv_relay(Arc::clone(&relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &handle_b.kv_relay().expect("existing relay preserved"),
        &post_stop_relay
    ));

    drop(client_b);
    drop(incoming_tx_b);
    shutdown_tx_b.send(Duration::ZERO).expect("shutdown b");
    timed("servicer b shutdown", server_b)
        .await
        .expect("server b join")
        .expect("server b clean exit");
    drop(engine_b);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_process_vllm_media_drain_timeout_returns_stop_timeout_and_releases_ipc() {
    let dir = tempfile::tempdir().expect("tempdir");
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let done = Arc::new(Notify::new());
    let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(1);
    let release_guard = ReleaseOnDrop(Some(release_tx));

    let mut cfg = test_vllm_config(dir.path());
    cfg.media_processor = Some(Arc::new(BlockingMediaProcessor {
        started: Arc::clone(&started),
        dropping: None,
        release: Some(Arc::new(Mutex::new(release_rx))),
        dropped: Arc::clone(&dropped),
        done: Arc::clone(&done),
        block_probe: false,
    }));
    let handshake = cfg.servicer.handshake_address.clone();
    let handshake_path = handshake
        .strip_prefix("ipc://")
        .expect("ipc handshake")
        .to_string();
    let servicer = VllmInProcessServicer::new(cfg, None).expect("servicer");
    let handle = servicer.handle();
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            }),
    );

    let engine = timed(
        "stuck media handshake",
        connect_to_frontend(&handshake, b"engine-0", default_ready_response()),
    )
    .await
    .expect("handshake");
    timed("stuck media engine ready", async {
        while !handle.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    let input_path = engine.init.addresses.inputs[0]
        .strip_prefix("ipc://")
        .expect("ipc input");
    let output_path = engine.init.addresses.outputs[0]
        .strip_prefix("ipc://")
        .expect("ipc output");
    assert!(tokio::net::UnixStream::connect(input_path).await.is_ok());
    assert!(tokio::net::UnixStream::connect(output_path).await.is_ok());

    let client = timed("stuck media connect", connect_vllm(incoming_tx.clone())).await;
    let gen_client = client.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let rpc = tokio::spawn(async move {
        gen_client
            .generate(media_generate_request("m-stuck-drop"))
            .await
    });
    timed("stuck media started", started.notified()).await;

    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    let result = timed("stuck media shutdown returns StopTimeout", server)
        .await
        .expect("server join");
    assert!(
        matches!(result, Err(ServicerError::StopTimeout)),
        "expected StopTimeout when media task outlives drain bound, got {result:?}"
    );
    assert!(!dropped.load(Ordering::Acquire));
    assert!(!handle.engine_ready());
    assert!(handle.kv_relay().is_none());
    assert!(std::fs::metadata(&handshake_path).is_err());
    assert!(
        tokio::net::UnixStream::connect(input_path).await.is_err(),
        "ZMQ input IPC socket must still be released on media StopTimeout"
    );
    assert!(
        tokio::net::UnixStream::connect(output_path).await.is_err(),
        "ZMQ output IPC socket must still be released on media StopTimeout"
    );

    drop(release_guard);
    timed("stuck media drop released", done.notified()).await;
    assert!(dropped.load(Ordering::Acquire));
    assert!(timed("stuck media rpc ended", rpc)
        .await
        .expect("rpc join")
        .is_err());
    drop(client);
    drop(incoming_tx);
    drop(engine);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn in_process_vllm_waits_for_brief_state_holder_without_burning_release_bound() {
    let dir = tempfile::tempdir().expect("tempdir");
    let started = Arc::new(Notify::new());
    let dropping = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let done = Arc::new(Notify::new());
    let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(1);
    let release_guard = ReleaseOnDrop(Some(release_tx));

    let mut cfg = test_vllm_config(dir.path());
    cfg.model.supports_vision = true;
    cfg.media_processor = Some(Arc::new(BlockingMediaProcessor {
        started: Arc::clone(&started),
        dropping: Some(Arc::clone(&dropping)),
        release: Some(Arc::new(Mutex::new(release_rx))),
        dropped: Arc::clone(&dropped),
        done: Arc::clone(&done),
        block_probe: true,
    }));
    let servicer = VllmInProcessServicer::new(cfg, None).expect("servicer");
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let mut server = tokio::spawn(
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            }),
    );

    let client = timed("holding probe connect", connect_vllm(incoming_tx.clone())).await;
    let info_client = client.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let rpc = tokio::spawn(async move { info_client.get_server_info().await });
    timed("holding probe started", started.notified()).await;

    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    timed(
        "probe drop entered while holding State",
        dropping.notified(),
    )
    .await;
    assert!(
        tokio::time::timeout(Duration::from_millis(30), &mut server)
            .await
            .is_err(),
        "shutdown must wait while another task still holds State"
    );
    assert!(!dropped.load(Ordering::Acquire));

    drop(release_guard);
    tokio::time::timeout(Duration::from_millis(250), server)
        .await
        .expect("shutdown must wake promptly when State drops without burning 500ms bound")
        .expect("server join")
        .expect("clean exit");
    assert!(dropped.load(Ordering::Acquire));
    let _ = timed("holding probe rpc ended", rpc).await;
    drop(client);
    drop(incoming_tx);
}

#[tokio::test(start_paused = true)]
async fn in_process_vllm_returns_stop_timeout_when_owned_ipc_endpoints_stay_bound() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut cfg = test_vllm_config(dir.path());
    cfg.servicer.engine_startup_timeout = Duration::from_millis(50);
    let handshake_path = cfg
        .servicer
        .handshake_address
        .strip_prefix("ipc://")
        .expect("ipc handshake")
        .to_string();
    let data_base = cfg
        .servicer
        .ipc_base_url
        .strip_prefix("ipc://")
        .expect("ipc base")
        .to_string();
    let in_sock = format!("{data_base}-in.sock");
    let out_sock = format!("{data_base}-out.sock");

    let servicer = VllmInProcessServicer::new(cfg, None).expect("servicer");
    let handle = servicer.handle();
    let (_incoming_tx, incoming_rx) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            }),
    );

    timed("connect timeout releases initial ipc paths", async {
        while handle.last_error().is_none()
            || std::fs::metadata(&in_sock).is_ok()
            || std::fs::metadata(&out_sock).is_ok()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;

    let _in_listener = tokio::net::UnixListener::bind(&in_sock).expect("bind in.sock");
    let _out_listener = tokio::net::UnixListener::bind(&out_sock).expect("bind out.sock");

    let shutdown_started = tokio::time::Instant::now();
    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    let result = timed("ipc release timeout returns StopTimeout", server)
        .await
        .expect("server join");
    assert!(
        matches!(result, Err(ServicerError::StopTimeout)),
        "expected StopTimeout when owned IPC endpoints stay bound, got {result:?}"
    );
    let elapsed = shutdown_started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(500) && elapsed < Duration::from_secs(1),
        "expected shared 500ms IPC release bound, got {elapsed:?}"
    );
    assert!(
        std::fs::metadata(&handshake_path).is_err(),
        "owned handshake endpoint must stay absent"
    );
}
