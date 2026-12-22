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
use engine_servicer::{
    kv_events::{KvEventRelay, LoadSource, RankSource, RelayConfig},
    vllm::{VllmInProcessServicer, VllmModelInfo, VllmServicerConfig},
    ServicerConfig,
};
use engine_zmq_client::mock_engine::{connect_to_frontend, default_ready_response};
use prost::Message;
use serde_json::json;
use smg_grpc_client::{
    common_proto as common, h2,
    vllm_proto::{
        self as vllm,
        vllm_engine_client::VllmEngineClient,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{codegen::http, transport::server::Connected, Request, Response, Status};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    HealthCheckResponse,
};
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

    async fn unary<Req: Message, Resp: Message + Default>(
        &mut self,
        path: &str,
        req: &Req,
    ) -> Result<Resp, (i32, String)> {
        let (headers, body) = self.open(path, req).await;
        if let Some(status) = grpc_status(&headers) {
            if status != 0 {
                return Err((status, grpc_message(&headers)));
            }
        }
        let mut stream = GrpcStream::<Resp>::new(body);
        let msg = stream.next().await.expect("unary body")?;
        Ok(msg)
    }

    async fn stream_window_capacity(&mut self, path: &str, request_bytes: usize) -> usize {
        let http_req = http::Request::builder()
            .method(http::Method::POST)
            .uri(format!("http://inproc.test{path}"))
            .header("content-type", "application/grpc")
            .body(())
            .expect("request");
        let mut ready = self.send.clone().ready().await.expect("h2 ready");
        let (_resp, mut send_stream) = ready
            .send_request(http_req, false)
            .expect("send h2 headers");
        send_stream.reserve_capacity(request_bytes);
        std::future::poll_fn(|cx| send_stream.poll_capacity(cx))
            .await
            .expect("stream open")
            .expect("capacity")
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

fn test_config(dir: &std::path::Path) -> VllmServicerConfig {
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
    calls: AtomicUsize,
}

impl LoadSource for ThreadCheckedLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        assert_eq!(std::thread::current().id(), self.expected);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Some(common::EngineLoad {
            running_requests: 7,
            dp_rank_count: Some(1),
            ..Default::default()
        })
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

async fn wait_ipc_closed(label: &str, address: &str) {
    let path = address.strip_prefix("ipc://").expect("ipc address");
    timed(label, async {
        while tokio::net::UnixStream::connect(path).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

#[tokio::test(start_paused = true)]
async fn vllm_in_process_serves_over_duplex_on_callers_paused_runtime() {
    let start = tokio::time::Instant::now();
    let dir = tempfile::tempdir().expect("tempdir");
    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
    let handle = servicer.handle();
    assert!(!handle.engine_ready());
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
    let (probe_client_io, probe_server_io) = tokio::io::duplex(64 * 1024);
    incoming_tx
        .send(Ok::<_, io::Error>(TrackedDuplex {
            inner: probe_server_io,
            flushes: Arc::clone(&flushes),
            shutdowns: Arc::clone(&shutdowns),
        }))
        .expect("send probe io");
    let mut probe = timed("probe h2 connect", H2Client::connect(probe_client_io)).await;
    let info: vllm::GetModelInfoResponse = timed(
        "get_model_info",
        probe.unary(
            "/vllm.grpc.engine.VllmEngine/GetModelInfo",
            &vllm::GetModelInfoRequest {},
        ),
    )
    .await
    .expect("model info");
    assert_eq!(info.model_path, "org/model");
    assert_eq!(info.max_context_length, 4096);
    assert_eq!(
        timed(
            "stream window capacity",
            probe.stream_window_capacity("/vllm.grpc.engine.VllmEngine/GetModelInfo", 16_777_216),
        )
        .await,
        16_777_216
    );
    drop(probe);
    for _ in 0..256 {
        if shutdowns.load(Ordering::Relaxed) > 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(shutdowns.load(Ordering::Relaxed) >= 1);
    assert!(flushes.load(Ordering::Relaxed) >= 1);

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    incoming_tx
        .send(Ok::<_, io::Error>(TrackedDuplex {
            inner: server_io,
            flushes,
            shutdowns,
        }))
        .expect("send io");
    let mut client = timed("h2 connect", H2Client::connect(client_io)).await;

    let health: vllm::HealthCheckResponse = timed(
        "health_check starting",
        client.unary(
            "/vllm.grpc.engine.VllmEngine/HealthCheck",
            &vllm::HealthCheckRequest {},
        ),
    )
    .await
    .expect("health");
    assert!(!health.healthy);
    assert_eq!(health.message, "Engine is starting");

    handle.set_ready(false);
    let warming: vllm::HealthCheckResponse = timed(
        "health_check warming",
        client.unary(
            "/vllm.grpc.engine.VllmEngine/HealthCheck",
            &vllm::HealthCheckRequest {},
        ),
    )
    .await
    .expect("warming");
    assert_eq!(warming.message, "Warming up");

    handle.set_serving(false);
    let draining: vllm::HealthCheckResponse = timed(
        "health_check draining",
        client.unary(
            "/vllm.grpc.engine.VllmEngine/HealthCheck",
            &vllm::HealthCheckRequest {},
        ),
    )
    .await
    .expect("draining");
    assert_eq!(draining.message, "Draining");
    handle.set_ready(true);
    handle.set_serving(true);

    let grpc_health: HealthCheckResponse = timed(
        "grpc health check",
        client.unary(
            "/grpc.health.v1.Health/Check",
            &HealthCheckRequest {
                service: "vllm.grpc.engine.VllmEngine".to_string(),
            },
        ),
    )
    .await
    .expect("grpc health");
    assert_eq!(grpc_health.status, ServingStatus::NotServing as i32);

    let err = timed(
        "subscribe refused",
        client.server_stream::<_, common::KvEventBatch>(
            "/vllm.grpc.engine.VllmEngine/SubscribeKvEvents",
            &common::SubscribeKvEventsRequest::default(),
        ),
    )
    .await
    .err()
    .expect("subscribe refused before engine ready");
    assert_eq!(err.0, tonic::Code::Unavailable as i32);

    // Hold an open Watch stream so graceful shutdown waits for the caller's paused drain grace.
    let mut watch = timed(
        "health watch open",
        client.server_stream::<_, HealthCheckResponse>(
            "/grpc.health.v1.Health/Watch",
            &HealthCheckRequest {
                service: "vllm.grpc.engine.VllmEngine".to_string(),
            },
        ),
    )
    .await
    .expect("health watch");
    let watched = timed("health watch initial", watch.next())
        .await
        .expect("initial status")
        .expect("ok");
    assert_eq!(watched.status, ServingStatus::NotServing as i32);
    assert_eq!(start.elapsed(), Duration::ZERO);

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
    assert_eq!(drain_started.elapsed(), grace);
    assert!(
        !matches!(
            timed("health watch closed at deadline", watch.next()).await,
            Some(Ok(_))
        ),
        "open Watch stream must terminate once forced drain finishes"
    );
    assert!(!handle.engine_ready());
    assert!(handle.kv_relay().is_none());
    drop(watch);
    drop(client);
    drop(incoming_tx);
}

#[tokio::test(start_paused = true)]
async fn vllm_in_process_routes_and_relay_attachment_work_directly() {
    let start = tokio::time::Instant::now();
    let dir = tempfile::tempdir().expect("tempdir");
    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
    let handle = servicer.handle();
    let routes = servicer.into_routes();

    let mut vllm_client = VllmEngineClient::new(routes.clone());
    let info = timed(
        "direct get_model_info",
        vllm_client.get_model_info(vllm::GetModelInfoRequest {}),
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
    assert_eq!(start.elapsed(), Duration::ZERO);

    let unbound = format!("ipc://{}", dir.path().join("unbound.ipc").display());
    let make_cfg = || {
        RelayConfig::from_sources(
            vec![RankSource {
                rank: 0,
                endpoint: unbound.clone(),
                replay_endpoint: None,
                topic: None,
            }],
            "kv",
        )
    };
    let test_thread = std::thread::current().id();
    let custom = Arc::new(ThreadCheckedLoads {
        expected: test_thread,
        calls: AtomicUsize::new(0),
    });
    let relay = KvEventRelay::with_live_channel_capacity(make_cfg(), 4);
    assert!(relay
        .set_load_source(Arc::clone(&custom) as Arc<dyn LoadSource>)
        .is_ok());
    assert!(relay
        .set_load_source(Arc::clone(&custom) as Arc<dyn LoadSource>)
        .is_err());
    assert!(handle.kv_relay().is_none());
    handle.install_kv_relay(Arc::clone(&relay));
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("installed relay"),
        &relay
    ));

    let attached = KvEventRelay::with_live_channel_capacity(make_cfg(), 4);
    handle.install_kv_relay(Arc::clone(&attached));
    let second_servicer =
        VllmInProcessServicer::new(test_config(dir.path()), None).expect("second servicer");
    let second_handle = second_servicer.handle();
    second_handle.install_kv_relay(Arc::clone(&attached));
    assert!(Arc::ptr_eq(
        &second_handle.kv_relay().expect("reattached relay"),
        &attached
    ));
    assert!(attached
        .set_load_source(Arc::clone(&custom) as Arc<dyn LoadSource>)
        .is_ok());
    assert!(attached
        .set_load_source(custom as Arc<dyn LoadSource>)
        .is_err());
}

#[tokio::test]
async fn vllm_in_process_serves_over_tcp_incoming_with_nodelay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server =
        tokio::spawn(servicer.serve_with_incoming_shutdown(
            VllmInProcessServicer::tcp_incoming(listener),
            async move { shutdown_rx.await.unwrap_or(Duration::ZERO) },
        ));

    let tcp = timed("tcp connect", tokio::net::TcpStream::connect(addr))
        .await
        .expect("tcp connect");
    let mut client = timed("tcp h2 connect", H2Client::connect(tcp)).await;
    let info: vllm::GetModelInfoResponse = timed(
        "tcp get_model_info",
        client.unary(
            "/vllm.grpc.engine.VllmEngine/GetModelInfo",
            &vllm::GetModelInfoRequest {},
        ),
    )
    .await
    .expect("model info");
    assert_eq!(info.served_model_name, "served");

    drop(client);
    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    timed("tcp server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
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
        calls: AtomicUsize::new(0),
    });
    let relay = KvEventRelay::with_live_channel_capacity(cfg, 2);
    assert!(relay
        .set_load_source(Arc::clone(&loads) as Arc<dyn LoadSource>)
        .is_ok());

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

#[tokio::test]
async fn in_process_vllm_with_low_live_channel_refills_slow_subscriber_over_duplex() {
    let dir = tempfile::tempdir().expect("tempdir");
    let kv_endpoint = format!("ipc://{}", dir.path().join("kv.ipc").display());
    let mut publisher = PubSocket::new();
    timed("bind pub", publisher.bind(&kv_endpoint))
        .await
        .expect("bind pub");

    let relay_cfg = RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1);
    let relay = KvEventRelay::with_live_channel_capacity(relay_cfg, 2);

    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    handle.install_kv_relay(Arc::clone(&relay));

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
    assert!(relay.subscribed());
    let input_path = engine.init.addresses.inputs[0]
        .strip_prefix("ipc://")
        .expect("ipc input");
    assert!(tokio::net::UnixStream::connect(input_path).await.is_ok());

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

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    incoming_tx
        .send(Ok::<_, io::Error>(server_io))
        .expect("send io");
    let mut client = timed("h2 connect", H2Client::connect(client_io)).await;

    let health: HealthCheckResponse = timed(
        "grpc health serving",
        client.unary(
            "/grpc.health.v1.Health/Check",
            &HealthCheckRequest {
                service: "vllm.grpc.engine.VllmEngine".to_string(),
            },
        ),
    )
    .await
    .expect("health");
    assert_eq!(health.status, ServingStatus::Serving as i32);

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
    assert!(first.load.is_some());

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

    let seqs = timed("read refilled burst", async {
        let mut seqs = Vec::new();
        while seqs.len() < 8 {
            let batch = stream.next().await.expect("burst batch").expect("ok");
            if batch.load.as_ref().is_some_and(|load| load.load_only) {
                continue;
            }
            assert!(batch.load.is_some());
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
    shutdown_tx.send(Duration::ZERO).expect("shutdown");
    timed("lag refill server shutdown", server)
        .await
        .expect("server join")
        .expect("clean exit");
    assert!(!handle.engine_ready());
    assert!(handle.kv_relay().is_none());
    wait_ipc_closed("zmq input socket closed", &engine.init.addresses.inputs[0]).await;
    wait_ipc_closed(
        "zmq output socket closed",
        &engine.init.addresses.outputs[0],
    )
    .await;
    assert!(!handle.engine_ready());
    drop(engine);
    drop(handle);
}

#[tokio::test]
async fn in_process_vllm_abort_disconnects_zmq_and_closes_open_watch() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "aborted and awaited in this test"
    )]
    let server = tokio::spawn(servicer.serve_with_incoming_shutdown(
        UnboundedReceiverStream::new(incoming_rx),
        std::future::pending(),
    ));

    let engine = timed(
        "mock engine handshake",
        connect_to_frontend(&handshake, b"engine-0", default_ready_response()),
    )
    .await
    .expect("mock engine handshake");
    timed("engine ready", async {
        while !handle.engine_ready() {
            tokio::task::yield_now().await;
        }
    })
    .await;

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    incoming_tx
        .send(Ok::<_, io::Error>(server_io))
        .expect("send io");
    let mut client = timed("h2 connect", H2Client::connect(client_io)).await;
    let mut watch = timed(
        "health watch open",
        client.server_stream::<_, HealthCheckResponse>(
            "/grpc.health.v1.Health/Watch",
            &HealthCheckRequest {
                service: "vllm.grpc.engine.VllmEngine".to_string(),
            },
        ),
    )
    .await
    .expect("health watch");
    let initial = timed("health watch initial", watch.next())
        .await
        .expect("initial status")
        .expect("ok");
    assert_eq!(initial.status, ServingStatus::Serving as i32);

    server.abort();
    assert!(timed("aborted server join", server).await.is_err());
    assert!(
        !matches!(
            timed("watch closed on abort", watch.next()).await,
            Some(Ok(_))
        ),
        "open Watch stream must terminate when server future is cancelled"
    );
    wait_ipc_closed(
        "zmq input closed on abort",
        &engine.init.addresses.inputs[0],
    )
    .await;
    wait_ipc_closed(
        "zmq output closed on abort",
        &engine.init.addresses.outputs[0],
    )
    .await;
    assert!(!handle.engine_ready());
    assert!(handle.kv_relay().is_none());
    drop(watch);
    drop(client);
    drop(incoming_tx);
    drop(engine);
    drop(handle);
}

#[tokio::test]
async fn in_process_vllm_shutdown_during_pending_handshake_releases_endpoint_for_rebind() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config1 = test_config(dir.path());
    let handshake = config1.servicer.handshake_address.clone();
    let endpoint = handshake
        .strip_prefix("ipc://")
        .expect("ipc handshake")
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
    assert!(
        std::fs::metadata(&endpoint).is_err(),
        "handshake endpoint file must be released before serve_with_incoming_shutdown returns"
    );

    let servicer2 = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer 2");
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
    drop(engine);
}

#[test]
fn vllm_in_process_install_kv_relay_before_serve_does_not_require_runtime() {
    let dir = tempfile::tempdir().expect("tempdir");
    let kv_endpoint = format!("ipc://{}", dir.path().join("kv-pre.ipc").display());
    let relay = KvEventRelay::with_live_channel_capacity(
        RelayConfig::for_publisher(&kv_endpoint, None, "kv", 1),
        4,
    );
    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
    let handle = servicer.handle();
    handle.install_kv_relay(Arc::clone(&relay));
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
        if std::env::var("SMG_KV_EVENT_RELAY_START").as_deref() == Ok("lazy") {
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
        let replacement = KvEventRelay::with_live_channel_capacity(
            RelayConfig::for_publisher(&replacement_endpoint, None, "kv", 1),
            4,
        );
        handle.install_kv_relay(Arc::clone(&replacement));
        assert!(Arc::ptr_eq(
            &handle.kv_relay().expect("replacement relay"),
            &replacement
        ));
        if std::env::var("SMG_KV_EVENT_RELAY_START").as_deref() == Ok("lazy") {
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

#[test]
#[should_panic(expected = "capacity")]
fn with_live_channel_capacity_rejects_zero() {
    let cfg = RelayConfig::for_publisher("ipc:///tmp/unused", None, "kv", 1);
    let _ = KvEventRelay::with_live_channel_capacity(cfg, 0);
}
