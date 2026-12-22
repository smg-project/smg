#![expect(
    clippy::expect_used,
    reason = "integration tests assert setup and protocol invariants directly"
)]

use std::{
    io,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread::ThreadId,
    time::Duration,
};

use bytes::{BufMut, Bytes, BytesMut};
use engine_servicer::{kv_events::RankSource, KvEventRelay, LoadSample, LoadSource, RelayConfig};
use futures::StreamExt;
use prost::Message;
use serde_json::json;
use smg_grpc_client::{
    common_proto as common, h2,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{codegen::http, Request, Response, Status};
use zeromq::{prelude::*, PubSocket, ZmqMessage};

struct H2Client {
    send: h2::client::SendRequest<Bytes>,
    _driver: tokio::task::JoinHandle<()>,
}

struct GrpcStream<T> {
    body: h2::RecvStream,
    buf: BytesMut,
    _marker: std::marker::PhantomData<T>,
}

impl H2Client {
    async fn connect<IO>(io: IO) -> Self
    where
        IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let (send, conn) = h2::client::Builder::new()
            .max_send_buffer_size(16_777_216)
            .handshake(io)
            .await
            .expect("h2 handshake");
        #[expect(
            clippy::disallowed_methods,
            reason = "test connection driver lives only for the test"
        )]
        let driver = tokio::spawn(async move {
            let _ = conn.await;
        });
        Self {
            send,
            _driver: driver,
        }
    }

    async fn open(&mut self, path: &str, req: &impl Message) -> (http::HeaderMap, h2::RecvStream) {
        let mut framed = BytesMut::with_capacity(5 + req.encoded_len());
        framed.put_u8(0);
        framed.put_u32(u32::try_from(req.encoded_len()).expect("len fits u32"));
        req.encode(&mut framed).expect("encode request");
        let http_req = http::Request::builder()
            .method(http::Method::POST)
            .uri(format!("http://inproc.test{path}"))
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .body(())
            .expect("request");
        let mut ready = self.send.clone().ready().await.expect("h2 ready");
        let (resp_fut, mut send_stream) = ready
            .send_request(http_req, false)
            .expect("send h2 headers");
        send_stream
            .send_data(framed.freeze(), true)
            .expect("send h2 body");
        let resp = resp_fut.await.expect("response headers");
        let (parts, body) = resp.into_parts();
        (parts.headers, body)
    }

    async fn server_stream<Req: Message, Resp: Message + Default>(
        &mut self,
        path: &str,
        req: &Req,
    ) -> Result<GrpcStream<Resp>, (i32, String)> {
        let (headers, body) = self.open(path, req).await;
        if let Some(status) = grpc_status(&headers) {
            if status != 0 {
                return Err((status, grpc_message(&headers)));
            }
        }
        Ok(GrpcStream::new(body))
    }
}

impl<T: Message + Default> GrpcStream<T> {
    fn new(body: h2::RecvStream) -> Self {
        Self {
            body,
            buf: BytesMut::new(),
            _marker: std::marker::PhantomData,
        }
    }

    async fn next(&mut self) -> Option<Result<T, (i32, String)>> {
        loop {
            if self.buf.len() >= 5 {
                let len = u32::from_be_bytes([self.buf[1], self.buf[2], self.buf[3], self.buf[4]])
                    as usize;
                if self.buf.len() >= 5 + len {
                    let _ = self.buf.split_to(5);
                    let frame = self.buf.split_to(len);
                    return Some(Ok(T::decode(frame).expect("decode protobuf")));
                }
            }
            match self.body.data().await {
                Some(Ok(chunk)) => {
                    let _ = self.body.flow_control().release_capacity(chunk.len());
                    self.buf.extend_from_slice(&chunk);
                }
                Some(Err(err)) => return Some(Err((2, err.to_string()))),
                None => {
                    if let Ok(Some(trailers)) = self.body.trailers().await {
                        if let Some(code) = grpc_status(&trailers) {
                            if code != 0 {
                                return Some(Err((code, grpc_message(&trailers))));
                            }
                        }
                    }
                    return None;
                }
            }
        }
    }
}

fn grpc_status(headers: &http::HeaderMap) -> Option<i32> {
    headers
        .get("grpc-status")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
}

fn grpc_message(headers: &http::HeaderMap) -> String {
    headers
        .get("grpc-message")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string()
}

fn kv_frame(seq: u64) -> ZmqMessage {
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

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    incoming_tx
        .send(Ok::<_, io::Error>(server_io))
        .expect("send io");
    let mut client = timed("h2 connect", H2Client::connect(client_io)).await;
    let mut stream = timed(
        "subscribe heartbeats",
        client.server_stream::<_, common::KvEventBatch>(
            "/vllm.grpc.engine.VllmEngine/SubscribeKvEvents",
            &common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: false,
            },
        ),
    )
    .await
    .expect("subscribe");
    assert_eq!(start.elapsed(), Duration::ZERO);

    tokio::time::advance(Duration::from_millis(100)).await;
    let first = timed("first heartbeat", stream.next())
        .await
        .expect("first heartbeat")
        .expect("ok batch");
    assert_eq!(start.elapsed(), Duration::from_millis(100));
    let first_load = first.load.expect("load record");
    assert!(first_load.load_only);
    assert_eq!(first_load.sample, 1);
    assert_eq!(first_load.running_requests, 7);

    tokio::time::advance(Duration::from_secs(1)).await;
    let second = timed("second heartbeat", stream.next())
        .await
        .expect("second heartbeat")
        .expect("ok batch");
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
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            loads_only: false,
        })
        .expect("subscribe");
    let mut next_fut = std::pin::pin!(stream.next());
    assert!(futures::poll!(next_fut.as_mut()).is_pending());

    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(next_fut.as_mut()).is_pending());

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

    assert!(futures::poll!(next_fut.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(50)).await;
    assert!(futures::poll!(next_fut.as_mut()).is_pending());

    tokio::time::advance(Duration::from_millis(50)).await;
    let batch = timed("late-install heartbeat", next_fut)
        .await
        .expect("heartbeat")
        .expect("ok batch");
    assert_eq!(start.elapsed(), Duration::from_millis(150));
    let load = batch.load.expect("load record");
    assert!(load.load_only);
    assert_eq!(load.sample, 1);
    assert_eq!(load.running_requests, 13);
    assert_eq!(ignored.calls.load(Ordering::Relaxed), 0);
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
    let relay_cfg = RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1);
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

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    incoming_tx
        .send(Ok::<_, io::Error>(server_io))
        .expect("send io");
    let mut client = timed("h2 connect", H2Client::connect(client_io)).await;
    let mut stream = timed(
        "subscribe lag refill",
        client.server_stream::<_, common::KvEventBatch>(
            "/vllm.grpc.engine.VllmEngine/SubscribeKvEvents",
            &common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: false,
                loads_only: false,
            },
        ),
    )
    .await
    .expect("subscribe");

    let first = timed("first batch seq 0", stream.next())
        .await
        .expect("seq 0")
        .expect("ok");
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
            let batch = stream.next().await.expect("burst batch").expect("ok");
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
