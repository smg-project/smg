use std::{
    future::pending,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use futures::Stream;
use smg_grpc_client::{
    common_proto as common, dial_failure_without_peer, h2, is_keep_alive_timeout,
    is_transport_failure, sglang_proto as sglang, vllm_proto as vllm, Channel, NoopTraceInjector,
    SglangSchedulerClient, VllmEngineClient, DEFAULT_CONNECT_TIMEOUT,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, DuplexStream, ReadBuf},
    sync::{mpsc, oneshot},
    task::JoinSet,
    time::Instant,
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{codegen::http, transport::Server, Code, Request, Response, Status};

type ServerStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;
type IncomingTx = mpsc::UnboundedSender<io::Result<DuplexStream>>;

#[derive(Clone, Default)]
struct CutHandle {
    cut: Arc<AtomicBool>,
    waker: Arc<Mutex<Option<Waker>>>,
}

impl CutHandle {
    fn cut(&self) {
        self.cut.store(true, Ordering::Release);
        if let Some(waker) = self
            .waker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            waker.wake();
        }
    }
}

struct CuttableStream {
    inner: DuplexStream,
    handle: CutHandle,
}

impl CuttableStream {
    fn new(inner: DuplexStream) -> (Self, CutHandle) {
        let handle = CutHandle::default();
        (
            Self {
                inner,
                handle: handle.clone(),
            },
            handle,
        )
    }
}

impl AsyncRead for CuttableStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.handle.cut.load(Ordering::Acquire) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "connection cut",
            )));
        }
        *self
            .handle
            .waker
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(cx.waker().clone());
        let poll = Pin::new(&mut self.inner).poll_read(cx, buf);
        if self.handle.cut.load(Ordering::Acquire) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "connection cut",
            )));
        }
        poll
    }
}

impl AsyncWrite for CuttableStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if self.handle.cut.load(Ordering::Acquire) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "connection cut",
            )));
        }
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.handle.cut.load(Ordering::Acquire) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "connection cut",
            )));
        }
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if self.handle.cut.load(Ordering::Acquire) {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "connection cut",
            )));
        }
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[derive(Clone, Default)]
struct TestEngine {
    seen_starts: Arc<Mutex<Vec<u64>>>,
}

impl TestEngine {
    fn record_subscribe(&self, req: &common::SubscribeKvEventsRequest) -> common::KvEventBatch {
        self.seen_starts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(req.start_sequence_number);
        common::KvEventBatch {
            sequence_number: req.start_sequence_number + 1,
            dp_rank: Some(0),
            ..Default::default()
        }
    }
}

#[tonic::async_trait]
impl vllm::vllm_engine_server::VllmEngine for TestEngine {
    type GenerateStream = ServerStream<vllm::GenerateResponse>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ServerStream<common::KvEventBatch>;

    async fn generate(
        &self,
        _request: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _request: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        _request: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        Ok(Response::new(vllm::HealthCheckResponse {
            healthy: true,
            message: "vllm-ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _request: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<vllm::GetLoadsRequest>,
    ) -> Result<Response<vllm::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let batch = self.record_subscribe(request.get_ref());
        Ok(Response::new(Box::pin(futures::stream::once(async move {
            Ok(batch)
        }))))
    }
}

#[tonic::async_trait]
impl sglang::sglang_scheduler_server::SglangScheduler for TestEngine {
    type GenerateStream = ServerStream<sglang::GenerateResponse>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;
    type SubscribeKvEventsStream = ServerStream<common::KvEventBatch>;

    async fn generate(
        &self,
        _request: Request<sglang::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn embed(
        &self,
        _request: Request<sglang::EmbedRequest>,
    ) -> Result<Response<sglang::EmbedResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn health_check(
        &self,
        _request: Request<sglang::HealthCheckRequest>,
    ) -> Result<Response<sglang::HealthCheckResponse>, Status> {
        Ok(Response::new(sglang::HealthCheckResponse {
            healthy: true,
            message: "sglang-ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<sglang::AbortRequest>,
    ) -> Result<Response<sglang::AbortResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_model_info(
        &self,
        _request: Request<sglang::GetModelInfoRequest>,
    ) -> Result<Response<sglang::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_server_info(
        &self,
        _request: Request<sglang::GetServerInfoRequest>,
    ) -> Result<Response<sglang::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_loads(
        &self,
        _request: Request<sglang::GetLoadsRequest>,
    ) -> Result<Response<sglang::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let batch = self.record_subscribe(request.get_ref());
        Ok(Response::new(Box::pin(futures::stream::once(async move {
            Ok(batch)
        }))))
    }

    async fn load_lo_ra_adapter(
        &self,
        _request: Request<sglang::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sglang::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _request: Request<sglang::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sglang::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _request: Request<sglang::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sglang::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

fn spawn_duplex_server(tasks: &mut JoinSet<()>, engine: TestEngine) -> IncomingTx {
    let (tx, rx) = mpsc::unbounded_channel();
    tasks.spawn(async move {
        let _ = Server::builder()
            .add_service(vllm::vllm_engine_server::VllmEngineServer::new(
                engine.clone(),
            ))
            .add_service(sglang::sglang_scheduler_server::SglangSchedulerServer::new(
                engine,
            ))
            .serve_with_incoming(UnboundedReceiverStream::new(rx))
            .await;
    });
    tx
}

fn vllm_client(channel: Channel) -> VllmEngineClient {
    VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector))
}

fn sglang_client(channel: Channel) -> SglangSchedulerClient {
    SglangSchedulerClient::from_channel(channel, Arc::new(NoopTraceInjector))
}

#[tokio::test(start_paused = true)]
async fn vllm_and_sglang_clients_round_trip_over_duplex_without_clock_advance() {
    let start = Instant::now();
    let engine = TestEngine::default();
    let mut tasks = JoinSet::new();
    let tx = spawn_duplex_server(&mut tasks, engine.clone());

    let (vllm_client_io, vllm_server_io) = tokio::io::duplex(64 * 1024);
    tx.send(Ok(vllm_server_io)).unwrap();
    let vllm = vllm_client(Channel::connect_io(vllm_client_io).await.unwrap());

    let health = vllm.health_check().await.unwrap();
    assert!(health.healthy);
    assert_eq!(health.message, "vllm-ok");

    let mut vllm_stream = vllm.subscribe_kv_events(7).await.unwrap();
    let batch = vllm_stream.message().await.unwrap().unwrap();
    assert_eq!(batch.sequence_number, 8);
    assert_eq!(vllm_stream.message().await.unwrap(), None);

    let (sglang_client_io, sglang_server_io) = tokio::io::duplex(64 * 1024);
    tx.send(Ok(sglang_server_io)).unwrap();
    let sglang = sglang_client(Channel::connect_io(sglang_client_io).await.unwrap());

    let health = sglang.health_check().await.unwrap();
    assert!(health.healthy);
    assert_eq!(health.message, "sglang-ok");

    let mut sglang_stream = sglang
        .subscribe_kv_events_with_load_records(11)
        .await
        .unwrap();
    let batch = sglang_stream.message().await.unwrap().unwrap();
    assert_eq!(batch.sequence_number, 12);
    assert_eq!(sglang_stream.message().await.unwrap(), None);

    assert_eq!(
        *engine
            .seen_starts
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
        vec![7, 11]
    );
    assert_eq!(start.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn connect_io_fails_with_unavailable_after_single_stream_closes() {
    let mut tasks = JoinSet::new();
    let tx = spawn_duplex_server(&mut tasks, TestEngine::default());
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (cuttable, handle) = CuttableStream::new(client_io);
    tx.send(Ok(server_io)).unwrap();

    let client = vllm_client(Channel::connect_io(cuttable).await.unwrap());
    assert!(client.health_check().await.unwrap().healthy);

    handle.cut();
    tokio::task::yield_now().await;

    let first = client.health_check().await.unwrap_err();
    let redial = if dial_failure_without_peer(&first).is_some() {
        first
    } else {
        assert!(
            is_transport_failure(&first),
            "expected transport failure before redial: {first}"
        );
        client.health_check().await.unwrap_err()
    };
    assert_eq!(redial.code(), Code::Unavailable);
    assert!(
        redial.message().contains("in-memory.invalid:80"),
        "redial failure should name in-memory peer: {redial}"
    );
    assert!(
        dial_failure_without_peer(&redial)
            .is_some_and(|detail| detail.contains("in-memory transport closed")),
        "unexpected redial failure: {redial}"
    );
}

#[tokio::test(start_paused = true)]
async fn connect_with_connector_redials_after_connection_drop() {
    let start = Instant::now();
    let engine = TestEngine::default();
    let mut tasks = JoinSet::new();
    let tx = spawn_duplex_server(&mut tasks, engine);
    let dials = Arc::new(AtomicUsize::new(0));
    let handles: Arc<Mutex<Vec<CutHandle>>> = Arc::default();

    let dial_count = Arc::clone(&dials);
    let cut_handles = Arc::clone(&handles);
    let channel = Channel::connect_with_connector(move || {
        let tx = tx.clone();
        let count = Arc::clone(&dial_count);
        let cut_handles = Arc::clone(&cut_handles);
        async move {
            count.fetch_add(1, Ordering::SeqCst);
            let (client_io, server_io) = tokio::io::duplex(64 * 1024);
            let (cuttable, handle) = CuttableStream::new(client_io);
            cut_handles
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(handle);
            tx.send(Ok(server_io))
                .map_err(|_| io::Error::new(io::ErrorKind::ConnectionRefused, "server stopped"))?;
            Ok(cuttable)
        }
    })
    .await
    .unwrap();
    let client = vllm_client(channel);
    assert_eq!(dials.load(Ordering::SeqCst), 1);

    let mut stream = client.subscribe_kv_events(1).await.unwrap();
    assert_eq!(stream.message().await.unwrap().unwrap().sequence_number, 2);
    drop(stream);
    assert_eq!(dials.load(Ordering::SeqCst), 1);

    handles
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .first()
        .unwrap()
        .cut();
    tokio::task::yield_now().await;

    let mut stream = match client.subscribe_kv_events(2).await {
        Ok(stream) => stream,
        Err(status) => {
            assert!(
                is_transport_failure(&status),
                "unexpected failure before redial: {status}"
            );
            client.subscribe_kv_events(2).await.unwrap()
        }
    };
    assert_eq!(stream.message().await.unwrap().unwrap().sequence_number, 3);
    assert_eq!(dials.load(Ordering::SeqCst), 2);
    assert_eq!(start.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn from_connector_recovers_after_refusal_and_bounds_stalled_dials() {
    #[derive(Clone)]
    enum Mode {
        Refuse,
        Stall,
        Serve(IncomingTx),
    }

    let mut tasks = JoinSet::new();
    let tx = spawn_duplex_server(&mut tasks, TestEngine::default());
    let mode = Arc::new(Mutex::new(Mode::Refuse));
    let mode_for_dial = Arc::clone(&mode);

    let client = vllm_client(Channel::from_connector(move || {
        let current = mode_for_dial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        async move {
            match current {
                Mode::Refuse => Err(io::Error::new(
                    io::ErrorKind::ConnectionRefused,
                    "peer down",
                )),
                Mode::Stall => pending::<io::Result<DuplexStream>>().await,
                Mode::Serve(tx) => {
                    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
                    tx.send(Ok(server_io))
                        .map_err(|_| io::Error::new(io::ErrorKind::ConnectionRefused, "gone"))?;
                    Ok(client_io)
                }
            }
        }
    }));

    let refused = client.health_check().await.unwrap_err();
    assert_eq!(refused.code(), Code::Unavailable);
    assert!(
        refused.message().contains("in-memory.invalid:80"),
        "refusal should name in-memory peer: {refused}"
    );
    assert!(
        dial_failure_without_peer(&refused).is_some_and(|detail| detail.contains("peer down")),
        "unexpected refusal: {refused}"
    );

    *mode.lock().unwrap_or_else(PoisonError::into_inner) = Mode::Stall;
    let before_timeout = Instant::now();
    let timed_out = tokio::time::timeout(Duration::from_secs(30), client.health_check())
        .await
        .expect("stalled dial should hit connect timeout")
        .unwrap_err();
    assert_eq!(before_timeout.elapsed(), DEFAULT_CONNECT_TIMEOUT);
    assert_eq!(timed_out.code(), Code::Unavailable);
    assert!(
        timed_out.message().contains("in-memory.invalid:80"),
        "timeout should name in-memory peer: {timed_out}"
    );
    assert!(
        dial_failure_without_peer(&timed_out)
            .is_some_and(|detail| detail.contains("no connection within")),
        "unexpected timeout: {timed_out}"
    );

    *mode.lock().unwrap_or_else(PoisonError::into_inner) = Mode::Serve(tx);
    assert!(client.health_check().await.unwrap().healthy);
}

#[tokio::test(start_paused = true)]
async fn silent_duplex_peer_triggers_keep_alive_timeout_under_paused_clock() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (silence_tx, silence_rx) = oneshot::channel::<()>();
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        let mut conn = h2::server::handshake(server_io).await.unwrap();
        let (_req, mut respond) = conn.accept().await.unwrap().unwrap();
        let response = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .unwrap();
        let send = respond.send_response(response, false).unwrap();
        tokio::select! {
            _ = silence_rx => {}
            _ = conn.accept() => {}
        }
        let _hold = (conn, send);
        pending::<()>().await;
    });

    let client = vllm_client(Channel::connect_io(client_io).await.unwrap());
    let mut stream = client.subscribe_kv_events(0).await.unwrap();
    let _ = silence_tx.send(());

    let silent_since = Instant::now();
    let status = tokio::time::timeout(Duration::from_secs(120), stream.message())
        .await
        .expect("silent duplex peer should trigger keep-alive timeout")
        .unwrap_err();
    assert_eq!(status.code(), Code::Unavailable);
    assert!(
        is_keep_alive_timeout(&status),
        "expected keep-alive timeout: {status}"
    );
    assert_eq!(silent_since.elapsed(), Duration::from_secs(40));
}

#[cfg(feature = "engine-port")]
#[tokio::test(start_paused = true)]
async fn engine_port_from_channel_wraps_supported_runtimes() {
    use smg_grpc_client::engine_port;
    use smg_worker::worker::RuntimeType;

    let mut tasks = JoinSet::new();
    let tx = spawn_duplex_server(&mut tasks, TestEngine::default());

    for (runtime, expected_message, expected_seq) in [
        (RuntimeType::Vllm, "vllm-ok", 5),
        (RuntimeType::Sglang, "sglang-ok", 6),
    ] {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        tx.send(Ok(server_io)).unwrap();
        let channel = Channel::connect_io(client_io).await.unwrap();
        let conn = engine_port::from_channel(channel, runtime).unwrap();
        let answer = conn.health_answer().await.unwrap();
        assert!(answer.healthy);
        assert_eq!(answer.message, expected_message);
        let mut stream = conn.subscribe_kv_events(expected_seq - 1).await.unwrap();
        assert_eq!(
            stream.message().await.unwrap().unwrap().sequence_number,
            expected_seq
        );
    }

    for unsupported in [
        RuntimeType::Unspecified,
        RuntimeType::Generic,
        RuntimeType::External,
    ] {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        tx.send(Ok(server_io)).unwrap();
        let channel = Channel::connect_io(client_io).await.unwrap();
        let err = engine_port::from_channel(channel, unsupported)
            .err()
            .expect("unsupported runtime should fail");
        use smg_worker::worker::EngineConnectError;
        assert!(
            matches!(&err, EngineConnectError::NotDialed(msg) if msg.contains("Unknown runtime type")),
            "unexpected error for {unsupported}: {err:?}"
        );
    }
}
