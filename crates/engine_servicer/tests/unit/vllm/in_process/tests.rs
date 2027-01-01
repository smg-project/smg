use std::{
    collections::BTreeSet,
    io,
    net::SocketAddr,
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    pin::Pin,
    sync::{mpsc as std_mpsc, Arc},
    task::{Context, Poll},
    time::Duration,
};

use engine_zmq_client::{
    mock_engine::{
        connect_to_frontend, default_ready_response, EngineInbound, MockEngine, MockEngineInput,
        MockEngineOutput, MOCK_DEADLINE,
    },
    protocol::{
        handshake::{EngineCoreReadyResponse, KvEventsConfig},
        vllm::{
            output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
            stats::SchedulerStats,
        },
    },
    EngineId,
};
use futures::{future::BoxFuture as Fut, StreamExt};
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient},
};
use tempfile::TempDir;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, DuplexStream, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, watch},
    time::{timeout, Instant},
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{
    transport::{server::Connected, Channel},
    Streaming,
};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    HealthCheckResponse,
};
use zeromq::{prelude::*, PubSocket};

use super::*;
use crate::{
    kv_events::{
        golden, with_lazy_boot_for_test, LoadSample, RankSource, RelayConfig, ReplayFrameStream,
        SubFrameStream, ZmqFrameTransport, DEFAULT_LOAD_TICK, RELAY_START_ENV,
    },
    requests::CancelReason,
    servicer::KvRelayState,
    testing::{captured_logs, handshake_address, servicer_config, thread_logs, Bounded},
    vllm::{
        generate::generate, BoxFuture, MediaError, MediaProcessor, MediaRequest, ProcessedMedia,
        VllmModelInfo, PIXEL_MODALITIES,
    },
};

/// The directory of one servicer's IPC sockets.
struct Sockets(TempDir);

impl Sockets {
    fn new() -> Self {
        Self(tempfile::tempdir().expect("tempdir"))
    }
    fn config(&self) -> VllmServicerConfig {
        config_in(self.0.path())
    }
    fn servicer(&self) -> VllmInProcessServicer {
        VllmInProcessServicer::new(self.config(), None).expect("servicer")
    }
    fn servicer_with(&self, relay: &Arc<KvEventRelay>) -> VllmInProcessServicer {
        VllmInProcessServicer::new(self.config(), Some(Arc::clone(relay))).expect("servicer")
    }
    fn servicer_giving_up_after(&self, startup: Duration) -> VllmInProcessServicer {
        let mut config = self.config();
        config.servicer.engine_startup_timeout = startup;
        VllmInProcessServicer::new(config, None).expect("servicer")
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }
    fn handshake(&self) -> PathBuf {
        self.path("handshake")
    }
    fn data(&self) -> [PathBuf; 2] {
        [self.path("engine-in.sock"), self.path("engine-out.sock")]
    }
    fn all(&self) -> [PathBuf; 3] {
        let [data_in, data_out] = self.data();
        [self.handshake(), data_in, data_out]
    }
    fn assert_released(&self) {
        for path in self.all() {
            assert!(!path.exists(), "{path:?} is still linked");
        }
    }
    async fn await_released(&self) {
        for path in self.all() {
            await_gone(&path).await;
        }
    }
    async fn engine(&self, served: &Served) -> MockEngine {
        self.engine_with(served, ready_response()).await
    }
    async fn engine_with(&self, served: &Served, ready: EngineCoreReadyResponse) -> MockEngine {
        let rank = EngineId::from_engine_index(ready.data_parallel_rank);
        let engine = connect_to_frontend(&handshake_address(self.0.path()), rank, ready)
            .bounded()
            .await
            .expect("handshake");
        until("the engine is ready", || served.handle.engine_ready()).await;
        engine
    }
}

fn ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        vllm_version: "0.33.0".to_string(),
        ..default_ready_response()
    }
}

fn assert_cancelled(outcome: Result<Result<(), ServicerError>, tokio::task::JoinError>) {
    let err = outcome.expect_err("cancelled server task");
    assert!(err.is_cancelled(), "expected cancellation, got {err:?}");
}

fn config_in(dir: &Path) -> VllmServicerConfig {
    VllmServicerConfig {
        servicer: servicer_config(dir, &handshake_address(dir)),
        model: VllmModelInfo {
            model_path: "org/inproc-unit".to_string(),
            is_generation: true,
            max_context_length: 2048,
            vocab_size: 1024,
            data_parallel_size: 1,
            ..Default::default()
        },
        parallel_config: Default::default(),
        media_processor: None,
    }
}

fn text(path: &Path) -> &str {
    path.to_str().expect("a UTF-8 path")
}

/// A servicer that serves on a task of the test's runtime.
struct Served {
    handle: VllmInProcessHandle,
    state: Weak<State>,
    stop: oneshot::Sender<Duration>,
    server: JoinHandle<Result<(), ServicerError>>,
}

fn current_thread_rt(paused: bool, max_blocking: Option<usize>) -> tokio::runtime::Runtime {
    let mut b = tokio::runtime::Builder::new_current_thread();
    b.enable_all().start_paused(paused);
    if let Some(n) = max_blocking {
        b.max_blocking_threads(n);
    }
    b.build().expect("runtime")
}

fn serve_on<IO>(
    servicer: VllmInProcessServicer,
    incoming: impl Stream<Item = io::Result<IO>> + Send + 'static,
    lazy: bool,
) -> Served
where
    IO: AsyncRead + AsyncWrite + Connected + Unpin + Send + 'static,
{
    let (handle, state) = (servicer.handle(), Arc::downgrade(&servicer.state));
    let (stop, stopping) = oneshot::channel();
    let fut = servicer
        .serve_with_incoming_shutdown(incoming, async { stopping.await.unwrap_or(Duration::ZERO) });
    #[expect(clippy::disallowed_methods, reason = "awaited or aborted by the test")]
    let server = if lazy {
        tokio::spawn(with_lazy_boot_for_test(fut))
    } else {
        tokio::spawn(fut)
    };
    Served {
        handle,
        state,
        stop,
        server,
    }
}

fn serve(servicer: VllmInProcessServicer) -> Served {
    serve_on(
        servicer,
        stream::pending::<io::Result<DuplexStream>>(),
        false,
    )
}

async fn serve_tcp_with(servicer: VllmInProcessServicer, lazy: bool) -> (Served, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    (
        serve_on(
            servicer,
            VllmInProcessServicer::tcp_incoming(listener),
            lazy,
        ),
        address,
    )
}

async fn serve_tcp(servicer: VllmInProcessServicer) -> (Served, SocketAddr) {
    serve_tcp_with(servicer, false).await
}

fn is_lazy_env() -> bool {
    std::env::var(RELAY_START_ENV).is_ok_and(|value| value.trim().eq_ignore_ascii_case("lazy"))
}

async fn join_clean(server: JoinHandle<Result<(), ServicerError>>) {
    join_server(server).await.expect("a clean stop");
}

async fn await_state_released(state: &Weak<State>) {
    until("the state is released", || state.strong_count() == 0).await;
}

fn assert_stop_timeout(stopped: Result<(), ServicerError>) {
    assert!(
        matches!(stopped, Err(ServicerError::StopTimeout)),
        "{stopped:?}"
    );
}

async fn join_server(server: JoinHandle<Result<(), ServicerError>>) -> Result<(), ServicerError> {
    server.bounded().await.expect("the server's task")
}

async fn assert_serve_invalid(servicer: VllmInProcessServicer, sockets: &Sockets, expected: &str) {
    match serve(servicer).stop(Duration::ZERO).await {
        Err(ServicerError::InvalidConfig(msg)) => assert!(msg.contains(expected), "{msg}"),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    sockets.assert_released();
}

fn assert_refusal(config: VllmServicerConfig, relay: Option<Arc<KvEventRelay>>, expected: &str) {
    let message = refusal(config, relay);
    assert!(message.contains(expected), "{message}");
}

fn assert_new_refuses_started(sockets: &Sockets, relay: &Arc<KvEventRelay>) {
    assert_refusal(sockets.config(), Some(Arc::clone(relay)), "already started");
}

impl Served {
    async fn stop(self, grace: Duration) -> Result<(), ServicerError> {
        let _ = self.stop.send(grace);
        join_server(self.server).await
    }
    async fn stop_clean(self) {
        self.stop(Duration::ZERO).await.expect("a clean stop");
    }
    /// Stops on a paused clock and expects the release bound to run out.
    async fn stop_times_out(self) {
        tokio::time::pause();
        let started = Instant::now();
        assert_stop_timeout(self.stop(Duration::ZERO).await);
        assert!(started.elapsed() >= RELEASE_BOUND);
        tokio::time::resume();
    }
    async fn failed(&self) -> String {
        until("the connect fails", || self.handle.last_error().is_some()).await;
        self.handle.last_error().expect("an error")
    }
    fn held_state(&self) -> Arc<State> {
        self.state.upgrade().expect("a live servicer")
    }
    fn client(&self) -> engine_zmq_adapter::ZmqEngineClient {
        self.held_state()
            .shared
            .engine
            .client
            .get()
            .cloned()
            .expect("a client")
    }
}

/// Its turns bound it on a paused clock, which a loop that never idles keeps still.
async fn until(what: &str, holds: impl Fn() -> bool) {
    async {
        for _ in 0..1u32 << 26 {
            if holds() {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("never: {what}");
    }
    .bounded()
    .await;
}

async fn until_bound(paths: &[PathBuf]) {
    let bound = || paths.iter().all(|path| path.exists());
    until("the sockets are bound", bound).await;
}

async fn await_gone(path: &Path) {
    let what = format!("{path:?} is unlinked");
    until(&what, || !path.exists()).await;
}

async fn channel(address: SocketAddr) -> Channel {
    let endpoint = Channel::from_shared(format!("http://{address}")).expect("uri");
    endpoint.connect().bounded().await.expect("a connection")
}

/// A health watch, which has no end of its own, past its first status.
async fn open_watch(client: &mut HealthClient<Channel>) -> Streaming<HealthCheckResponse> {
    let watch = client.watch(HealthCheckRequest::default()).bounded().await;
    let mut watch = watch.expect("watch").into_inner();
    assert_eq!(watched(&mut watch).await, ServingStatus::Serving);
    watch
}

async fn watched(watch: &mut Streaming<HealthCheckResponse>) -> ServingStatus {
    let status = watch.message().bounded().await.expect("a status");
    status.expect("an open watch").status()
}

async fn until_ended<T>(stream: &mut Streaming<T>) {
    async { while let Ok(Some(_)) = stream.message().await {} }
        .bounded()
        .await;
}

async fn health(channel: &Channel, service: &str) -> ServingStatus {
    let (service, mut client) = (service.to_string(), HealthClient::new(channel.clone()));
    let resp = client.check(HealthCheckRequest { service }).bounded().await;
    ServingStatus::try_from(resp.expect("health").into_inner().status).expect("a status")
}

fn request(id: &str) -> vllm::GenerateRequest {
    let tokens = vllm::TokenizedInput {
        original_text: String::new(),
        input_ids: vec![1, 2],
    };
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(tokens)),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(8),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    }
}

async fn added(engine: &mut MockEngineInput) -> String {
    match engine.recv().bounded().await.expect("a request") {
        EngineInbound::Add(added) => added.request_id,
        other => panic!("expected Add, got {other:?}"),
    }
}

async fn aborted(engine: &mut MockEngineInput) -> Vec<String> {
    match timeout(Duration::from_secs(5), engine.recv()).await {
        Ok(Ok(EngineInbound::Abort(ids))) => ids,
        other => panic!("expected Abort, got {other:?}"),
    }
}

async fn send_tokens(engine: &mut MockEngineOutput, id: &str, tokens: &[u32], last: bool) {
    let output = EngineCoreOutput {
        request_id: id.to_string().into(),
        new_token_ids: tokens.to_vec(),
        finish_reason: last.then_some(EngineCoreFinishReason::Stop),
        ..Default::default()
    };
    let batch = RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![output],
        finished_requests: last.then(|| BTreeSet::from([id.to_string()])),
        scheduler_stats: last.then(SchedulerStats::default),
        ..Default::default()
    };
    let outputs = EngineCoreOutputs::RequestBatch(batch);
    let sent = engine.send_outputs(&outputs).bounded().await;
    sent.expect("send outputs");
}

/// A `Generate` stream that has yielded its first chunk, and the engine's id for its request.
async fn open_generate(
    address: SocketAddr,
    engine_in: &mut MockEngineInput,
    engine_out: &mut MockEngineOutput,
) -> (Streaming<vllm::GenerateResponse>, String) {
    let mut client = VllmEngineClient::new(channel(address).await);
    let started = client.generate(request("inproc")).bounded().await;
    let mut stream = started.expect("start generate").into_inner();
    let id = added(engine_in).await;
    send_tokens(engine_out, &id, &[7], false).await;
    let first = stream.message().bounded().await.expect("a chunk");
    let first = first.expect("an open stream").response;
    assert!(matches!(
        first,
        Some(vllm::generate_response::Response::Chunk(_))
    ));
    (stream, id)
}

/// A relay for `ranks` whose publishers nobody binds.
fn idle_relay(ranks: &[i32]) -> Arc<KvEventRelay> {
    let sources = ranks.iter().map(|&rank| RankSource {
        rank,
        endpoint: format!("ipc:///tmp/unbound-rank-{rank}"),
        replay_endpoint: None,
        topic: None,
    });
    KvEventRelay::new(RelayConfig::from_sources(sources.collect(), "kv"))
}

fn single_rank_relay(endpoint: &str) -> Arc<KvEventRelay> {
    KvEventRelay::new(RelayConfig::for_publisher(endpoint, None, "kv", 1))
}

fn tick_relay(endpoint: &str, tick: Duration) -> Arc<KvEventRelay> {
    let mut cfg = RelayConfig::for_publisher(endpoint, None, "kv", 1);
    cfg.load_tick = tick;
    KvEventRelay::new(cfg)
}

async fn bound_publisher(path: &Path) -> (PubSocket, String) {
    let endpoint = format!("ipc://{}", path.display());
    let mut publisher = PubSocket::new();
    publisher.bind(&endpoint).await.expect("bind a publisher");
    (publisher, endpoint)
}

async fn pub_relay(sockets: &Sockets) -> (PubSocket, Arc<KvEventRelay>) {
    let (publisher, endpoint) = bound_publisher(&sockets.path("kv")).await;
    (publisher, single_rank_relay(&endpoint))
}

async fn publish_seq_until_relayed(
    publisher: &mut PubSocket,
    relay: &KvEventRelay,
    seq: u64,
    check_wall: impl Fn(),
) {
    let (before, batch) = (relay.counts().relayed, golden::bytes(golden::BATCH1));
    async {
        for turn in 0..1u32 << 26 {
            if relay.counts().relayed > before {
                return;
            }
            check_wall();
            if turn.is_multiple_of(64) {
                let frame = golden::frame(b"kv", seq, &batch);
                publisher.send(frame).await.expect("publish");
            }
            tokio::task::yield_now().await;
        }
        panic!(
            "relay stalled on seq {seq} (relayed={})",
            relay.counts().relayed
        );
    }
    .bounded()
    .await;
}

/// Publishes the first batch until the relay has it: a subscription misses what precedes it.
async fn publish_until_relayed(publisher: &mut PubSocket, relay: &KvEventRelay) {
    if is_lazy_env() {
        relay.start();
    }
    if relay.counts().relayed < 1 {
        publish_seq_until_relayed(publisher, relay, 0, || {}).await;
    }
}

async fn open_kv(
    address: SocketAddr,
) -> (VllmEngineClient<Channel>, Streaming<common::KvEventBatch>) {
    let mut client = VllmEngineClient::new(channel(address).await);
    let req = common::SubscribeKvEventsRequest::default();
    let events = client.subscribe_kv_events(req).bounded().await;
    (client, events.expect("sub").into_inner())
}

async fn next_event_batch(stream: &mut Streaming<common::KvEventBatch>) -> common::KvEventBatch {
    async {
        loop {
            let batch = stream.message().await.expect("batch").expect("open stream");
            if !batch.load.as_ref().is_some_and(|load| load.load_only) {
                return batch;
            }
        }
    }
    .bounded()
    .await
}

#[derive(Default)]
struct RecordingIo {
    read_data: Vec<u8>,
    written: Vec<u8>,
    flushed: bool,
    shutdown: bool,
}
impl Connected for RecordingIo {
    type ConnectInfo = u32;
    fn connect_info(&self) -> u32 {
        42
    }
}
impl AsyncRead for RecordingIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let take = self.read_data.len().min(buf.remaining());
        buf.put_slice(&self.read_data[..take]);
        self.read_data.drain(..take);
        Poll::Ready(Ok(()))
    }
}
impl AsyncWrite for RecordingIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.written.extend_from_slice(buf);
        Poll::Ready(Ok(buf.len()))
    }
    fn poll_flush(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.flushed = true;
        Poll::Ready(Ok(()))
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.shutdown = true;
        Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn cancel_io_forwards_io_and_returns_broken_pipe_after_cancel() {
    let (cancel_tx, mut cancel_rx) = watch::channel(());
    let (conn_tx, mut conn_rx) = mpsc::unbounded_channel();
    let cancel = Some(Box::pin(async move { _ = cancel_rx.changed().await }) as CancelFut);
    let recording = RecordingIo {
        read_data: b"ping".to_vec(),
        ..Default::default()
    };
    let mut io = CancelIo(recording, cancel, conn_tx);
    assert_eq!(io.connect_info(), 42);
    let mut buf = [0u8; 4];
    assert_eq!(io.read_exact(&mut buf).await.expect("read"), 4);
    assert_eq!(&buf, b"ping");
    assert_eq!(io.write(b"pong").await.expect("write"), 4);
    assert_eq!(io.0.written, b"pong");
    io.flush().await.expect("flush");
    assert!(io.0.flushed);
    io.shutdown().await.expect("shutdown");
    assert!(io.0.shutdown);
    drop(cancel_tx);
    for err in [
        io.read(&mut buf).await.expect_err("cancelled read"),
        io.write(b"x").await.expect_err("cancelled write"),
        io.flush().await.expect_err("cancelled flush"),
        io.shutdown().await.expect_err("cancelled shutdown"),
    ] {
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    }
    assert!(matches!(
        conn_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    drop(io);
    assert!(conn_rx.recv().await.is_none());
}

struct NoopMediaProcessor;
impl MediaProcessor for NoopMediaProcessor {
    fn name(&self) -> &str {
        "noop"
    }
    fn schemes(&self) -> String {
        "http".to_string()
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
        Box::pin(std::future::ready(true))
    }
    fn process(&self, _: MediaRequest) -> BoxFuture<Result<ProcessedMedia, MediaError>> {
        Box::pin(std::future::ready(Ok(ProcessedMedia::default())))
    }
}

fn refusal(config: VllmServicerConfig, relay: Option<Arc<KvEventRelay>>) -> String {
    match VllmInProcessServicer::new(config, relay) {
        Err(ServicerError::InvalidConfig(message)) => message,
        other => panic!("expected InvalidConfig, got ok={}", other.is_ok()),
    }
}

/// Outside a runtime, where starting a relay would panic.
#[test]
fn new_checks_its_config_and_starts_nothing() {
    let sockets = Sockets::new();
    let mut media = sockets.config();
    media.media_processor = Some(Arc::new(NoopMediaProcessor));
    assert_refusal(media, None, "media_processor");
    let mut tcp = sockets.config();
    tcp.servicer.ipc_base_url = "tcp://127.0.0.1:1".to_string();
    tcp.servicer.handshake_address = tcp.servicer.ipc_base_url.clone();
    assert_refusal(tcp.clone(), Some(idle_relay(&[0])), "ipc://");
    let servicer = VllmInProcessServicer::new(tcp, None).expect("no relay to refuse");
    let relay_state = servicer.state.shared.kv_relay_state();
    assert!(matches!(relay_state, KvRelayState::Pending));
    let mut metrics = sockets.config();
    metrics.servicer.metrics_bind_address = Some("not-host-port".to_string());
    metrics.model.kv_events_endpoint = "ipc:///tmp/unbound-configured".to_string();
    let relay = idle_relay(&[0]);
    let servicer = VllmInProcessServicer::new(metrics, Some(Arc::clone(&relay))).expect("ignores");
    assert!(!servicer.state.shared.metrics.enabled());
    let got = servicer.state.shared.kv_relay().expect("a relay");
    assert!(Arc::ptr_eq(&got, &relay));
}

/// A subscriber takes the second publisher's batches for ones of the first that it has had.
#[test]
fn new_refuses_a_relay_with_two_publishers_for_one_rank() {
    let sockets = Sockets::new();
    let relay = |ranks: &[i32]| {
        let sources = ranks.iter().enumerate().map(|(i, &rank)| RankSource {
            rank,
            endpoint: format!("ipc://{}", sockets.path(&format!("kv-{i}")).display()),
            replay_endpoint: None,
            topic: None,
        });
        Some(KvEventRelay::new(RelayConfig::from_sources(
            sources.collect(),
            "kv",
        )))
    };
    for ranks in [&[0, 0][..], &[0, 1, 0]] {
        assert_refusal(sockets.config(), relay(ranks), "two sources for one rank");
    }
    let mut two = sockets.config();
    two.servicer.engine_count = 2;
    VllmInProcessServicer::new(two, relay(&[0, 1])).expect("one publisher for each rank");
}

#[test]
fn new_refuses_otlp_traces_endpoint() {
    let mut config = Sockets::new().config();
    config.model.otlp_traces_endpoint = Some("http://127.0.0.1:4317".to_string());
    assert_refusal(config, None, "otlp_traces_endpoint");
}

#[test]
fn new_refuses_a_relay_with_a_rank_outside_u16() {
    let sockets = Sockets::new();
    let over_max = i32::from(u16::MAX) + 1;
    for ranks in [&[-1, 0][..], &[0, -1], &[over_max], &[0, over_max]] {
        assert_refusal(sockets.config(), Some(idle_relay(ranks)), "0..=65535");
    }
    let mut two = sockets.config();
    two.servicer.engine_count = 2;
    let servicer = VllmInProcessServicer::new(two, Some(idle_relay(&[0, i32::from(u16::MAX)])));
    servicer.expect("ranks at the u16 bounds");
}

#[test]
fn new_refuses_a_relay_with_more_sources_than_engine_count() {
    let sockets = Sockets::new();
    let expected = "more sources than engine_count";
    assert_refusal(sockets.config(), Some(idle_relay(&[0, 7])), expected);
    let mut two = sockets.config();
    two.servicer.engine_count = 2;
    assert_refusal(two.clone(), Some(idle_relay(&[0, 1, 2])), expected);
    VllmInProcessServicer::new(two.clone(), Some(idle_relay(&[0, 1]))).expect("matching");
    VllmInProcessServicer::new(two, Some(idle_relay(&[0]))).expect("fewer");
}

#[tokio::test]
async fn serves_health_generate_and_a_supplied_relay_and_releases_them_all() {
    let probe = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = probe.local_addr().expect("address");
    let mut incoming = Box::pin(VllmInProcessServicer::tcp_incoming(probe));
    let _dialed = TcpStream::connect(address).await.expect("connect");
    let accepted = incoming.next().bounded().await.expect("a connection");
    assert!(accepted.expect("accepted").nodelay().expect("nodelay"));
    let sockets = Sockets::new();
    let (mut publisher, relay) = pub_relay(&sockets).await;
    let (served, address) = serve_tcp(sockets.servicer_with(&relay)).await;
    let channel = channel(address).await;
    assert_eq!(health(&channel, "").await, ServingStatus::NotServing);
    assert!(!served.handle.engine_ready());
    publish_until_relayed(&mut publisher, &relay).await;
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    assert!(sockets.data().iter().all(|path| path.exists()));
    assert_eq!(health(&channel, "").await, ServingStatus::Serving);
    assert_eq!(health(&channel, SERVICE_NAME).await, ServingStatus::Serving);
    let installed = served.held_state().shared.kv_relay();
    assert!(Arc::ptr_eq(&installed.expect("the supplied relay"), &relay));
    assert!(relay.load_for_test(None).is_some());
    let (mut client, mut events) = open_kv(address).await;
    let batch = next_event_batch(&mut events).await;
    assert!(batch.sequence_number == 0 && batch.load.is_some());
    drop(events);
    let answer = client.generate(request("inproc")).bounded().await;
    let mut answer = answer.expect("start generate").into_inner();
    let id = added(&mut engine_in).await;
    send_tokens(&mut engine_out, &id, &[9, 10], true).await;
    let mut complete = None;
    while let Some(part) = answer.message().bounded().await.expect("a part") {
        if let Some(vllm::generate_response::Response::Complete(done)) = part.response {
            complete = Some(done.output_ids);
        }
    }
    assert_eq!(complete, Some(vec![9, 10]));
    drop((answer, client, channel));
    let (handle, state) = (served.handle.clone(), served.state.clone());
    let stopped = served.stop(Duration::from_millis(50)).await;
    stopped.expect("a clean stop");
    assert_eq!(state.strong_count(), 0);
    assert!(!handle.engine_ready() && handle.last_error().is_none());
    assert!(relay.load_for_test(None).is_none());
    sockets.assert_released();
}

#[tokio::test]
async fn the_handshake_builds_a_relay_where_the_first_omits_the_connected_rank() {
    for supplied in [true, false] {
        let sockets = Sockets::new();
        let (mut publisher, endpoint) = bound_publisher(&sockets.path("rank-1")).await;
        let mut config = sockets.config();
        config.model.kv_events_endpoint = "ipc:///tmp/unbound-configured".to_string();
        let relay = supplied.then(|| idle_relay(&[0]));
        let servicer = VllmInProcessServicer::new(config, relay).expect("servicer");
        let first = servicer.state.shared.kv_relay().expect("a rank 0 relay");
        let served = serve(servicer);
        let ready = EngineCoreReadyResponse {
            data_parallel_rank: 1,
            kv_events_config: Some(KvEventsConfig {
                enable_kv_cache_events: true,
                publisher: "zmq".to_string(),
                endpoint: endpoint.clone(),
                replay_endpoint: None,
                buffer_steps: 10,
                hwm: 10,
                max_queue_size: 10,
                topic: "kv".to_string(),
            }),
            ..ready_response()
        };
        let _engine = sockets.engine_with(&served, ready).await;
        let built = served.held_state().shared.kv_relay().expect("a relay");
        assert!(!Arc::ptr_eq(&built, &first));
        let [source] = built.sources() else {
            panic!("one source for one rank: {:?}", built.sources());
        };
        assert_eq!((source.rank, &source.endpoint), (1, &endpoint));
        publish_until_relayed(&mut publisher, &built).await;
        assert!(built.load_for_test(Some(1)).is_some());
        assert!(first.load_for_test(None).is_none());
        served.stop_clean().await;
        assert!(built.load_for_test(Some(1)).is_none());
    }
}

struct ForeignLoads;
impl LoadSource for ForeignLoads {
    fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            running_requests: 99,
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn serving_refuses_a_relay_that_already_has_a_load_source() {
    let running = |relay: &KvEventRelay| Some(relay.load_for_test(None)?.running_requests);
    let preset = idle_relay(&[0]);
    preset.set_load_source(Arc::new(ForeignLoads));
    let s = Sockets::new();
    assert_serve_invalid(s.servicer_with(&preset), &s, "load source").await;
    assert!(!preset.is_started() && running(&preset) == Some(99));
    let revoked = idle_relay(&[0]);
    assert!(revoked.bind_load_source(Arc::new(ForeignLoads)));
    revoked.revoke_load_source();
    assert_eq!(running(&revoked), None);
    let s = Sockets::new();
    assert_serve_invalid(s.servicer_with(&revoked), &s, "load source").await;
    assert!(!revoked.is_started());
    let shared = idle_relay(&[0]);
    let sockets = Sockets::new();
    let served = serve(sockets.servicer_with(&shared));
    let _engine = sockets.engine(&served).await;
    assert!(shared.is_started());
    assert_new_refuses_started(&Sockets::new(), &shared);
    shared.set_load_source(Arc::new(ForeignLoads));
    assert_eq!(running(&shared), Some(0));
    served.stop_clean().await;
    assert!(shared.is_started());
    assert_new_refuses_started(&Sockets::new(), &shared);
}

struct FailingTransport;
impl ZmqFrameTransport for FailingTransport {
    fn subscribe(
        &self,
        _: &str,
        _: &str,
    ) -> Fut<'_, Result<Box<dyn SubFrameStream>, tonic::Status>> {
        Box::pin(std::future::ready(Err(tonic::Status::internal(
            "transport failed",
        ))))
    }
    fn open_replay(&self, _: &str, _: u64) -> Fut<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        Box::pin(std::future::ready(Err("replay failed".to_string())))
    }
}

async fn first_heartbeat_of(relay: &KvEventRelay, pre_poll: Duration) -> common::EngineLoad {
    let req = common::SubscribeKvEventsRequest {
        load_records_before_first_batch: true,
        ..Default::default()
    };
    let mut stream = relay.subscribe(req).expect("subscribe");
    tokio::time::advance(pre_poll).await;
    let batch = stream.next().bounded().await.expect("an open stream");
    batch.expect("a heartbeat").load.expect("a load record")
}

type Beat = (common::EngineLoad, Duration);

enum AheadCmd {
    Start(Arc<KvEventRelay>, oneshot::Sender<()>),
    Heartbeat(Arc<KvEventRelay>, Duration, std_mpsc::Sender<Beat>),
}

struct AheadRuntime {
    tx: Option<mpsc::UnboundedSender<AheadCmd>>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl AheadRuntime {
    fn spawn(offset: Duration) -> Self {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (ready_tx, ready_rx) = std_mpsc::channel();
        let thread = std::thread::spawn(move || {
            current_thread_rt(true, None).block_on(async move {
                tokio::time::advance(offset).await;
                let _ = ready_tx.send(());
                while let Some(cmd) = rx.recv().await {
                    match cmd {
                        AheadCmd::Start(relay, done) => {
                            relay.start();
                            until("ahead relay subscribed", || relay.subscribed()).await;
                            tokio::task::yield_now().await;
                            let _ = done.send(());
                        }
                        AheadCmd::Heartbeat(relay, wait, done) => {
                            let started = Instant::now();
                            let load = first_heartbeat_of(&relay, wait).await;
                            let _ = done.send((load, started.elapsed()));
                        }
                    }
                }
            });
        });
        ready_rx.recv_timeout(MOCK_DEADLINE).expect("ahead ready");
        let (tx, thread) = (Some(tx), Some(thread));
        Self { tx, thread }
    }
    async fn start_relay(&self, relay: &Arc<KvEventRelay>) {
        let (done_tx, done_rx) = oneshot::channel();
        let tx = self.tx.as_ref().expect("ahead runtime alive");
        tx.send(AheadCmd::Start(Arc::clone(relay), done_tx))
            .expect("send start");
        done_rx.bounded().await.expect("ahead started relay");
    }
    fn first_heartbeat(&self, relay: &Arc<KvEventRelay>, wait: Duration) -> Beat {
        let (done_tx, done_rx) = std_mpsc::channel();
        let tx = self.tx.as_ref().expect("ahead runtime alive");
        tx.send(AheadCmd::Heartbeat(Arc::clone(relay), wait, done_tx))
            .expect("send heartbeat");
        done_rx.recv_timeout(MOCK_DEADLINE).expect("heartbeat")
    }
}
impl Drop for AheadRuntime {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn assert_unbound(relay: &KvEventRelay) {
    relay.set_load_source(Arc::new(ForeignLoads));
    let running = relay.load_for_test(None).map(|load| load.running_requests);
    assert_eq!(running, Some(99));
}

#[tokio::test]
async fn an_already_started_relay_on_another_runtime_is_refused_and_never_poisons_watchdog() {
    let ahead = AheadRuntime::spawn(Duration::from_secs(10));
    let sockets = Sockets::new();
    let (mut publisher, endpoint) = bound_publisher(&sockets.path("kv")).await;
    let failing = || {
        let cfg = RelayConfig::for_publisher("inproc://fail", None, "kv", 1);
        KvEventRelay::with_transport(cfg, None, Arc::new(FailingTransport))
    };
    let (prestarted, late_started) = (single_rank_relay(&endpoint), single_rank_relay(&endpoint));
    for (early, late, check_live) in [
        (&prestarted, &late_started, true),
        (&failing(), &failing(), false),
    ] {
        ahead.start_relay(early).await;
        assert!(early.is_started());
        assert_new_refuses_started(&sockets, early);
        let late_sockets = Sockets::new();
        let servicer = late_sockets.servicer_with(late);
        ahead.start_relay(late).await;
        assert!(late.is_started());
        assert_serve_invalid(servicer, &late_sockets, "already started").await;
        if check_live {
            assert_unbound(early);
            publish_until_relayed(&mut publisher, late).await;
            assert_unbound(late);
        }
    }

    let mut config = sockets.config();
    config.servicer.engine_silence_timeout = Duration::from_secs(2);
    let fresh = single_rank_relay(&endpoint);
    let servicer = VllmInProcessServicer::new(config, Some(Arc::clone(&fresh))).expect("servicer");
    let served = serve(servicer);
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    let client = served.client();
    client.note_reports_steps();
    let state = served.held_state();
    let mut stream = Box::pin(generate(&state, request("watchdog"), None).bounded())
        .await
        .expect("start generate");
    drop(state);
    let id = added(&mut engine_in).await;
    send_tokens(&mut engine_out, &id, &[7], false).await;
    assert!(stream.next().bounded().await.expect("first token").is_ok());
    publish_until_relayed(&mut publisher, &fresh).await;
    tokio::time::pause();
    tokio::time::advance(Duration::from_millis(5)).await;
    let wall_deadline = std::time::Instant::now() + MOCK_DEADLINE;
    let check = || assert!(std::time::Instant::now() < wall_deadline, "stalled");
    publish_seq_until_relayed(&mut publisher, &fresh, 1, check).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;
    assert!(client.is_alive());
    let silence = client.output_silence().expect("silence measured");
    assert!(silence >= Duration::from_secs(1), "{silence:?}");
    tokio::time::advance(Duration::from_secs(2)).await;
    until("watchdog fires on serving clock", || !client.is_alive()).await;
    tokio::time::resume();
    drop((stream, client, engine_in, engine_out));
    served.stop_clean().await;
    drop((prestarted, late_started, fresh, publisher, ahead));
}

#[tokio::test]
async fn a_used_relay_whose_runtime_was_dropped_is_refused() {
    let sockets = Sockets::new();
    let (mut publisher, endpoint) = bound_publisher(&sockets.path("kv")).await;
    let (used_early, used_late) = (single_rank_relay(&endpoint), single_rank_relay(&endpoint));
    let late_sockets = Sockets::new();
    let late_servicer = late_sockets.servicer_with(&used_late);
    let runtime_a = AheadRuntime::spawn(Duration::from_secs(10));
    for relay in [&used_early, &used_late] {
        runtime_a.start_relay(relay).await;
        publish_until_relayed(&mut publisher, relay).await;
        assert!(relay.counts().relayed >= 1);
    }
    drop(runtime_a);
    assert!(used_early.is_started() && used_late.is_started());
    assert_new_refuses_started(&sockets, &used_early);
    assert_serve_invalid(late_servicer, &late_sockets, "already started").await;
    assert_unbound(&used_early);
    assert_unbound(&used_late);
}

#[tokio::test]
async fn a_lazy_supplied_relay_spawns_readers_on_the_serving_runtime() {
    let pub_dir = Sockets::new();
    let (mut publisher, endpoint) = bound_publisher(&pub_dir.path("kv")).await;
    for (drop_before_subscribe, first_seq) in [(true, 0u64), (false, 2u64)] {
        let (sockets, other) = (Sockets::new(), Sockets::new());
        let relay = single_rank_relay(&endpoint);
        let prebuilt_second = other.servicer_with(&relay);
        let (served, address) = serve_tcp_with(sockets.servicer_with(&relay), !is_lazy_env()).await;
        until("lazy relay claimed", || relay.is_started()).await;
        assert_eq!(relay.task_counts_for_test(), (0, 0));
        assert_new_refuses_started(&other, &relay);
        assert_serve_invalid(prebuilt_second, &other, "already started").await;
        let _engine = sockets.engine(&served).await;
        let runtime_b = AheadRuntime::spawn(Duration::from_secs(10));
        runtime_b.start_relay(&relay).await;
        let (client, mut events) = if drop_before_subscribe {
            drop(runtime_b);
            assert_eq!(relay.task_counts_for_test(), (1, 1));
            publish_seq_until_relayed(&mut publisher, &relay, first_seq, || {}).await;
            let (client, mut events) = open_kv(address).await;
            let seq = next_event_batch(&mut events).await.sequence_number;
            assert_eq!(seq, first_seq);
            (client, events)
        } else {
            let pair = open_kv(address).await;
            drop(runtime_b);
            assert_eq!(relay.task_counts_for_test(), (1, 1));
            pair
        };
        publish_seq_until_relayed(&mut publisher, &relay, first_seq + 1, || {}).await;
        let seq = next_event_batch(&mut events).await.sequence_number;
        assert_eq!(seq, first_seq + 1);
        drop((events, client, _engine));
        served.stop_clean().await;
        sockets.assert_released();
    }
}

#[tokio::test]
async fn a_relay_reads_the_clock_that_serves_it() {
    let tick = Duration::from_millis(50);
    for supplied in [true, false] {
        let sockets = Sockets::new();
        let endpoint = format!("ipc://{}", sockets.path("unbound").display());
        let mut config = sockets.config();
        config.model.kv_events_endpoint = endpoint.clone();
        // A clock 10 s ahead: a load source bound here would hold back the first heartbeat.
        let built = std::thread::spawn(move || {
            current_thread_rt(true, None).block_on(async move {
                tokio::time::advance(Duration::from_secs(10)).await;
                let relay = supplied.then(|| tick_relay(&endpoint, tick));
                VllmInProcessServicer::new(config, relay)
            })
        });
        let servicer = built.join().expect("join").expect("servicer");
        let relay = servicer.state.shared.kv_relay().expect("a relay");
        let served = serve(servicer);
        let _engine = sockets.engine(&served).await;
        tokio::time::pause();
        let started = Instant::now();
        let load = first_heartbeat_of(&relay, Duration::ZERO).await;
        assert!(load.load_only && load.sample == 1);
        let waited = started.elapsed();
        let expected = if supplied { tick } else { DEFAULT_LOAD_TICK };
        assert!(waited < expected * 2, "{waited:?}");
        drop(relay);
        tokio::time::resume();
        served.stop_clean().await;
    }
}

async fn gen_throughput(client: &mut VllmEngineClient<Channel>) -> f64 {
    let req = vllm::GetLoadsRequest::default();
    let loads = client.get_loads(req).bounded().await.expect("loads");
    let loads = loads.into_inner().loads;
    assert_eq!(loads.len(), 1, "{loads:?}");
    loads[0].gen_throughput
}

struct AgedLoads(Instant);
impl LoadSource for AgedLoads {
    fn load(&self, _: Option<i32>) -> Option<common::EngineLoad> {
        Some(common::EngineLoad {
            dp_rank_count: Some(1),
            ..Default::default()
        })
    }
    fn load_sample(&self, dp_rank: Option<i32>) -> Option<LoadSample> {
        Some(LoadSample::new(self.load(dp_rank)?, None, Some(self.0)))
    }
}

#[tokio::test]
async fn a_direct_subscriber_on_an_ahead_runtime_keeps_serving_throughput() {
    let ahead = AheadRuntime::spawn(Duration::from_secs(10));
    let sockets = Sockets::new();
    let endpoint = format!("ipc://{}", sockets.path("unbound").display());
    let relay = tick_relay(&endpoint, Duration::from_millis(50));
    let (served, address) = serve_tcp(sockets.servicer_with(&relay)).await;
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    let mut client = VllmEngineClient::new(channel(address).await);
    let (mut gen_stream, id) = open_generate(address, &mut engine_in, &mut engine_out).await;
    assert!(gen_throughput(&mut client).await > 0.0);
    tokio::time::pause();
    let (heartbeat, _) = ahead.first_heartbeat(&relay, Duration::ZERO);
    tokio::time::resume();
    assert!(gen_throughput(&mut client).await > 0.0);
    let ok = heartbeat.load_only && heartbeat.gen_throughput > 0.0;
    assert!(ok, "{heartbeat:?}");
    send_tokens(&mut engine_out, &id, &[8], true).await;
    until_ended(&mut gen_stream).await;
    let is_idle =
        |l: &common::EngineLoad| (l.dp_rank_count, l.running_requests, l.age_ms) == (Some(1), 0, 0);
    let idle_ready = || relay.load_for_test(Some(0)).is_some_and(|l| is_idle(&l));
    until("confirmed idle load", idle_ready).await;
    tokio::time::pause();
    let (idle, _) = ahead.first_heartbeat(&relay, Duration::ZERO);
    let stamped = Instant::now();
    tokio::time::advance(Duration::from_millis(50)).await;
    let aged_relay = tick_relay(&endpoint, Duration::from_millis(50));
    let aged_src = Arc::new(AgedLoads(stamped));
    let claimed = aged_relay.claim_serving_runtime(Handle::current(), aged_src);
    assert_eq!(claimed, Ok(()));
    let (aged, _) = ahead.first_heartbeat(&aged_relay, Duration::ZERO);
    tokio::time::resume();
    assert!(idle.load_only && is_idle(&idle), "{idle:?}");
    assert_eq!(aged.age_ms, 50, "{aged:?}");
    drop((aged_relay, gen_stream, client, engine_in, engine_out, ahead));
    served.stop_clean().await;
    sockets.assert_released();
}

#[tokio::test]
async fn a_direct_subscriber_on_a_behind_runtime_is_not_delayed_by_the_serving_clock() {
    let (subscriber, sockets) = (AheadRuntime::spawn(Duration::ZERO), Sockets::new());
    let tick = Duration::from_millis(50);
    let endpoint = format!("ipc://{}", sockets.path("unbound").display());
    let relay = tick_relay(&endpoint, tick);
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(10)).await;
    let served = serve(sockets.servicer_with(&relay));
    until("relay claimed", || {
        assert!(!served.server.is_finished(), "servicer exited early");
        relay.is_started()
    })
    .await;
    tokio::time::resume();
    let _engine = sockets.engine(&served).await;
    tokio::time::pause();
    let beats = [Duration::ZERO, tick].map(|wait| subscriber.first_heartbeat(&relay, wait));
    tokio::time::resume();
    assert_eq!(beats[1].1, tick, "late poll must deliver immediately");
    for (load, waited) in beats {
        assert!(load.load_only && load.sample == 1, "{load:?}");
        assert!(waited >= tick && waited < tick * 2, "{waited:?}");
    }
    drop((_engine, subscriber));
    served.stop_clean().await;
    sockets.assert_released();
}

#[tokio::test]
async fn a_revoked_claimed_relay_refuses_reuse_and_delivers_on_another_runtime() {
    for lazy in [false, true] {
        let (pub_dir, other) = (Sockets::new(), Sockets::new());
        let (mut publisher, relay) = pub_relay(&pub_dir).await;
        let prebuilt = other.servicer_with(&relay);
        let relay_a = Arc::clone(&relay);
        let run_a = tokio::task::spawn_blocking(move || {
            current_thread_rt(false, None).block_on(async move {
                let sockets = Sockets::new();
                let incoming = stream::pending::<io::Result<DuplexStream>>();
                let served = serve_on(sockets.servicer_with(&relay_a), incoming, lazy);
                let _engine = sockets.engine(&served).await;
                if !lazy {
                    if is_lazy_env() {
                        relay_a.start();
                    }
                    let ready = || relay_a.task_counts_for_test() == (1, 1) && relay_a.subscribed();
                    until("runtime A subscribed", ready).await;
                }
                served.stop_clean().await;
                sockets.assert_released();
            });
        });
        run_a.bounded().await.expect("runtime A thread");
        assert_eq!(relay.task_counts_for_test(), (usize::from(!lazy), 0));
        assert!(relay.is_started());
        assert_new_refuses_started(&other, &relay);
        assert_serve_invalid(prebuilt, &other, "already started").await;
        let req = common::SubscribeKvEventsRequest::default();
        let mut stream = relay.subscribe(req).expect("standalone subscribe");
        assert_eq!(relay.task_counts_for_test(), (1, 1));
        assert!(!relay.subscribed());
        until("runtime B subscribed", || relay.subscribed()).await;
        publish_seq_until_relayed(&mut publisher, &relay, 0, || {}).await;
        let batch = stream.next().bounded().await.expect("open").expect("batch");
        assert!(batch.sequence_number == 0 && batch.load.is_none() && relay.subscribed());
        drop((stream, relay, publisher));
    }
}

#[tokio::test]
async fn a_drain_refuses_new_requests_and_ends_open_ones_before_its_grace() {
    let sockets = Sockets::new();
    let (served, address) = serve_tcp(sockets.servicer()).await;
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    let (mut stream, id) = open_generate(address, &mut engine_in, &mut engine_out).await;
    let state = served.held_state();
    // Past every wait here, so that a drain that sat its grace out would fail them.
    let _ = served.stop.send(MOCK_DEADLINE * 4);
    until("the drain starts", || !state.shared.registry.is_accepting()).await;
    assert_eq!(state.shared.health_message("Health"), "Draining");
    let call = generate(&state, request("inproc-late"), None).await;
    let refused = call.err().expect("a refusal");
    assert_eq!(refused.code(), tonic::Code::Unavailable);
    assert!(refused.message().contains("draining"), "{refused}");
    drop(state);
    let ended = stream.message().bounded().await.expect_err("an ended call");
    assert_eq!(ended.code(), tonic::Code::Unavailable);
    assert!(ended.message().contains("shutting down"), "{ended}");
    assert_eq!(aborted(&mut engine_in).await, [id]);
    drop(stream);
    join_clean(served.server).await;
}

#[tokio::test]
async fn a_drain_refuses_new_connections_while_an_open_watch_holds_it() {
    let sockets = Sockets::new();
    let (served, address) = serve_tcp(sockets.servicer()).await;
    let _engine = sockets.engine(&served).await;
    let mut client = HealthClient::new(channel(address).await);
    let mut watch = open_watch(&mut client).await;
    let state = served.held_state();
    let (logs, _subscriber) = thread_logs(tracing::Level::INFO);
    // Past every wait here, so that the grace cannot be what closes the listener.
    let _ = served.stop.send(MOCK_DEADLINE * 4);
    until("the drain starts", || !state.shared.registry.is_accepting()).await;
    drop(state);
    let dial = TcpStream::connect(address).bounded().await;
    let refused = dial.expect_err("a closed listener");
    assert_eq!(refused.kind(), io::ErrorKind::ConnectionRefused);
    assert_eq!(watched(&mut watch).await, ServingStatus::NotServing);
    assert!(!served.server.is_finished());
    drop((watch, client));
    join_clean(served.server).await;
    assert!(logs.lines_containing("incoming stream ended").is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_without_grace_closes_open_streams_and_flushes_their_aborts() {
    let sockets = Sockets::new();
    let (mut publisher, relay) = pub_relay(&sockets).await;
    let (served, address) = serve_tcp(sockets.servicer_with(&relay)).await;
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    publish_until_relayed(&mut publisher, &relay).await;
    let (client, mut events) = open_kv(address).await;
    assert_eq!(next_event_batch(&mut events).await.sequence_number, 0);
    let (generated, id) = open_generate(address, &mut engine_in, &mut engine_out).await;
    let state = served.state.clone();
    served.stop_clean().await;
    assert_eq!(aborted(&mut engine_in).await, [id]);
    until_ended(&mut events).await;
    assert_eq!(state.strong_count(), 0);
    sockets.assert_released();
    drop((client, generated));
}

/// The server's task runs to its end, or is aborted before or during its wait for the state.
#[tokio::test]
async fn a_stream_that_outlives_the_connections_still_has_its_abort_flushed() {
    for (stop, abort) in [(true, false), (false, true), (true, true)] {
        let sockets = Sockets::new();
        let served = serve(sockets.servicer());
        let (mut engine_in, _engine_out) = sockets.engine(&served).await.split();
        let state = served.held_state();
        let before = served.state.strong_count();
        let started = Box::pin(generate(&state, request("inproc-late"), None).bounded());
        let stream = started.await.expect("start generate");
        let held = served.state.strong_count() - before;
        assert!(held > 0);
        drop(state);
        let id = added(&mut engine_in).await;

        let (logs, _subscriber) = thread_logs(tracing::Level::WARN);
        let (state, mut signal, server) = (served.state, Some(served.stop), served.server);
        let alone = || state.strong_count() == held;
        // The release bound runs on this clock, however slow the host is.
        tokio::time::pause();
        if stop {
            let _ = signal.take().expect("unused").send(Duration::ZERO);
            until("the stream alone holds the state", alone).await;
            tokio::task::yield_now().await;
            assert!(!server.is_finished());
        }
        if abort {
            server.abort();
            assert_cancelled(server.await);
            until("the stream alone holds the state", alone).await;
            tokio::task::yield_now().await;
            drop(stream);
            tokio::time::resume();
        } else {
            drop(stream);
            tokio::time::resume();
            join_clean(server).await;
            sockets.assert_released();
        }
        assert_eq!(aborted(&mut engine_in).await, [id]);
        await_state_released(&state).await;
        assert!(logs.lines_containing("state outlived").is_empty());
        sockets.await_released().await;
    }
}

#[tokio::test]
async fn a_state_that_outlives_an_aborted_server_is_logged_at_the_bound_and_not_before() {
    let sockets = Sockets::new();
    let served = serve(sockets.servicer());
    let _engine = sockets.engine(&served).await;
    let _held = served.held_state();
    let (logs, _subscriber) = thread_logs(tracing::Level::WARN);
    tokio::time::pause();
    served.server.abort();
    assert_cancelled(served.server.await);
    let outlived = || !logs.lines_containing("outlived cancelled").is_empty();
    tokio::time::sleep(RELEASE_BOUND / 2).await;
    assert!(!outlived());
    tokio::time::sleep(RELEASE_BOUND).await;
    assert!(outlived());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aborting_the_server_flushes_the_abort_of_an_open_stream() {
    let sockets = Sockets::new();
    let relay = idle_relay(&[0]);
    let (served, address) = serve_tcp(sockets.servicer_with(&relay)).await;
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    let (_stream, id) = open_generate(address, &mut engine_in, &mut engine_out).await;
    assert!(relay.load_for_test(None).is_some());

    served.server.abort();
    assert_cancelled(served.server.await);
    assert_eq!(aborted(&mut engine_in).await, [id]);
    await_state_released(&served.state).await;
    assert!(relay.load_for_test(None).is_none());
    sockets.await_released().await;
}

#[test]
fn dropping_the_runtime_of_a_connected_server_does_not_panic() {
    let runtime = current_thread_rt(false, None);
    let sockets = Sockets::new();
    let (served, _engine) = runtime.block_on(async {
        let served = serve(sockets.servicer());
        let engine = sockets.engine(&served).await;
        (served, engine)
    });
    drop(runtime);
    assert_cancelled(served.server.now_or_never().expect("server task finished"));
    assert_eq!(served.state.strong_count(), 0);
}

const H2_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00";

/// An HTTP/2 connection past its settings, so that the server keeps a task for it.
async fn open_connection(
    incoming: &mpsc::UnboundedSender<io::Result<DuplexStream>>,
) -> DuplexStream {
    let (mut client, server) = tokio::io::duplex(4096);
    incoming.send(Ok(server)).expect("a serving servicer");
    client.write_all(H2_PREFACE).await.expect("the preface");
    let mut settings = [0u8; 9];
    let read = client.read_exact(&mut settings).bounded().await;
    read.expect("the server's settings");
    client
}

async fn until_closed(connection: &mut DuplexStream) {
    let mut rest = [0u8; 64];
    async { while !matches!(connection.read(&mut rest).await, Ok(0) | Err(_)) {} }
        .bounded()
        .await;
}

#[tokio::test]
async fn a_server_ended_during_the_handshake_releases_its_tasks_sockets_and_relay() {
    for abort in [true, false] {
        let sockets = Sockets::new();
        let mut config = sockets.config();
        // Past every wait here, so that only an abort of the connect task can end it in time.
        config.servicer.engine_startup_timeout = MOCK_DEADLINE * 4;
        let relay = Some(idle_relay(&[0]));
        let servicer = VllmInProcessServicer::new(config, relay).expect("servicer");
        let state = Arc::clone(&servicer.state);
        let registered = state.shared.registry.register("in-flight");
        let (registration, mut cancelled) = registered.expect("register");
        let (incoming, accepted) = mpsc::unbounded_channel();
        let served = serve_on(servicer, UnboundedReceiverStream::new(accepted), false);
        let mut connection = open_connection(&incoming).await;
        until_bound(&sockets.all()).await;
        assert!(state.shared.kv_relay().is_some());
        let (handle, weak, stop, server) =
            (served.handle, served.state, served.stop, served.server);
        let _stop = if abort {
            server.abort();
            Some(stop)
        } else {
            let _ = stop.send(Duration::ZERO);
            None
        };
        until("the relay is disabled", || {
            state.shared.kv_relay().is_none()
        })
        .await;
        assert!(!state.shared.registry.is_accepting());
        assert_eq!(cancelled.try_recv(), Ok(CancelReason::Shutdown));
        until_closed(&mut connection).await;
        drop((registration, state));
        if abort {
            assert_cancelled(server.await);
            await_state_released(&weak).await;
            sockets.await_released().await;
        } else {
            join_clean(server).await;
            assert_eq!(weak.strong_count(), 0);
            sockets.assert_released();
        }
        assert_eq!(handle.last_error(), None);
    }
}

#[tokio::test]
async fn a_failed_handshake_is_readable_after_the_stop() {
    let sockets = Sockets::new();
    let startup = Duration::from_secs(5);
    let served = serve(sockets.servicer_giving_up_after(startup));
    until_bound(&sockets.all()).await;
    assert_eq!(served.handle.last_error(), None);
    tokio::time::pause();
    tokio::time::sleep(startup * 2).await;
    tokio::time::resume();
    let error = served.failed().await;
    assert!(error.contains("connection failed"), "{error}");
    let handle = served.handle.clone();
    served.stop_clean().await;
    assert_eq!(handle.last_error(), Some(error));
}

#[tokio::test(start_paused = true)]
async fn the_stop_ends_with_the_last_state_or_at_its_bound() {
    let sockets = Sockets::new();
    let servicer = sockets.servicer();
    let held = Arc::clone(&servicer.state);
    let served = serve(servicer);
    let started = Instant::now();
    let _ = served.stop.send(Duration::ZERO);
    tokio::time::sleep(Duration::from_millis(10)).await;
    tokio::task::yield_now().await;
    assert_eq!(served.state.strong_count(), 1);
    assert!(!served.server.is_finished());
    drop(held);
    join_clean(served.server).await;
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(10), "{waited:?}");
    assert!(waited < Duration::from_millis(100), "{waited:?}");
    let sockets = Sockets::new();
    let servicer = sockets.servicer();
    let _held = Arc::clone(&servicer.state);
    let started = Instant::now();
    assert_stop_timeout(serve(servicer).stop(Duration::ZERO).await);
    assert!(started.elapsed() >= RELEASE_BOUND);
}

#[tokio::test]
async fn a_connected_idle_stop_ends_well_before_the_release_bound() {
    let sockets = Sockets::new();
    let served = serve(sockets.servicer());
    let _engine = sockets.engine(&served).await;
    tokio::time::pause();
    let started = Instant::now();
    served.stop_clean().await;
    // A loaded host can spend a few 10 ms polls on the socket unlinks.
    let waited = started.elapsed();
    assert!(waited < Duration::from_millis(100), "{waited:?}");
}

async fn accept_into(incoming: &mpsc::UnboundedSender<io::Result<TcpStream>>) -> Channel {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    let accept = async {
        let (stream, _) = listener.accept().await.expect("accept");
        incoming.send(Ok(stream)).expect("a serving servicer");
    };
    tokio::join!(accept, channel(address)).1
}

#[tokio::test]
async fn an_ended_incoming_stream_stops_the_servicer() {
    let sockets = Sockets::new();
    let relay = idle_relay(&[0]);
    let servicer = sockets.servicer_with(&relay);
    let registered = servicer.state.shared.registry.register("in-flight");
    let (_registration, mut cancelled) = registered.expect("register");
    let (incoming, accepted) = mpsc::unbounded_channel::<io::Result<TcpStream>>();
    let served = serve_on(servicer, UnboundedReceiverStream::new(accepted), false);
    let _engine = sockets.engine(&served).await;
    assert!(relay.load_for_test(None).is_some());
    // A graceful shutdown alone would wait for this watch without end.
    let mut client = HealthClient::new(accept_into(&incoming).await);
    let mut watch = open_watch(&mut client).await;
    let (logs, _subscriber) = thread_logs(tracing::Level::INFO);
    drop(incoming);
    join_clean(served.server).await;
    assert_eq!(logs.lines_containing("incoming stream ended").len(), 1);
    assert_eq!(served.state.strong_count(), 0);
    assert_eq!(cancelled.try_recv(), Ok(CancelReason::Shutdown));
    assert!(relay.load_for_test(None).is_none());
    until_ended(&mut watch).await;
    // With no connection to close, the server ends before it asks for the grace.
    let sockets = Sockets::new();
    let ended = stream::empty::<io::Result<DuplexStream>>();
    let served = serve_on(sockets.servicer(), ended, false);
    join_clean(served.server).await;
    assert_eq!(logs.lines_containing("incoming stream ended").len(), 2);
}

struct DropSignalsShutdown<S>(S, Option<(oneshot::Sender<Duration>, Duration)>);
impl<S: Stream + Unpin> Stream for DropSignalsShutdown<S> {
    type Item = S::Item;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.0).poll_next(cx)
    }
}
impl<S> Drop for DropSignalsShutdown<S> {
    fn drop(&mut self) {
        if let Some((tx, grace)) = self.1.take() {
            let _ = tx.send(grace);
        }
    }
}

#[tokio::test]
async fn an_incoming_eof_whose_drop_resolves_shutdown_stops_without_grace() {
    let grace = Duration::from_secs(3);
    for _ in 0..16 {
        let sockets = Sockets::new();
        let (incoming, accepted) = mpsc::unbounded_channel::<io::Result<TcpStream>>();
        let (stop_tx, stop_rx) = oneshot::channel();
        let stream = DropSignalsShutdown(
            UnboundedReceiverStream::new(accepted),
            Some((stop_tx, grace)),
        );
        let servicer = sockets.servicer();
        let state = Arc::downgrade(&servicer.state);
        #[expect(clippy::disallowed_methods, reason = "awaited by the test")]
        let server = tokio::spawn(servicer.serve_with_incoming_shutdown(stream, async {
            stop_rx.await.unwrap_or(Duration::ZERO)
        }));
        let mut client = HealthClient::new(accept_into(&incoming).await);
        let watched_resp = client.watch(HealthCheckRequest::default()).bounded().await;
        let mut watch = watched_resp.expect("watch").into_inner();
        assert_eq!(watched(&mut watch).await, ServingStatus::NotServing);
        let (logs, _subscriber) = thread_logs(tracing::Level::INFO);
        tokio::time::pause();
        let started = Instant::now();
        drop(incoming);
        join_clean(server).await;
        let waited = started.elapsed();
        tokio::time::resume();
        assert!(waited < Duration::from_secs(1), "EOF waited: {waited:?}");
        assert_eq!(logs.lines_containing("incoming stream ended").len(), 1);
        assert_eq!(state.strong_count(), 0);
        until_ended(&mut watch).await;
        sockets.assert_released();
    }
}

/// The hook ends either once the connection is closed, which a stop that closed it only after the
/// connect task would answer with a timeout, or not before the stop.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stalled_connect_task_holds_up_the_stop_alone_and_times_it_out() {
    for ends_in_time in [true, false] {
        let sockets = Sockets::new();
        let (entered, entering) = std_mpsc::channel::<()>();
        let (release, released) = std_mpsc::channel::<()>();
        let servicer = sockets.servicer().with_connect_hook_for_test(move || {
            let _ = entered.send(());
            let _ = released.recv();
        });
        let (incoming, accepted) = mpsc::unbounded_channel();
        let served = serve_on(servicer, UnboundedReceiverStream::new(accepted), false);
        let mut connection = open_connection(&incoming).await;
        let _engine = sockets.engine(&served).await;
        let entered = tokio::task::spawn_blocking(move || entering.recv_timeout(MOCK_DEADLINE));
        entered.await.expect("join").expect("the hook is entered");
        let _ = served.stop.send(Duration::ZERO);
        until_closed(&mut connection).await;
        let release = (!ends_in_time).then_some(release);
        let stopped = join_server(served.server).await;
        if ends_in_time {
            stopped.expect("a clean stop");
        } else {
            assert_stop_timeout(stopped);
        }
        drop(release);
        await_state_released(&served.state).await;
    }
}

#[tokio::test]
async fn a_panic_in_the_connect_task_is_raised_after_the_cleanup() {
    let sockets = Sockets::new();
    let relay = idle_relay(&[0]);
    let servicer = sockets.servicer_with(&relay);
    let served = serve(servicer.with_connect_hook_for_test(|| panic!("boom in connect")));
    let _engine = sockets.engine(&served).await;
    let error = served.failed().await;
    assert!(error.contains("panicked"), "{error}");
    let engine_err = served.held_state().shared.engine.error();
    assert_eq!(engine_err.as_ref(), Some(&error));
    assert!(relay.load_for_test(None).is_some());
    let _ = served.stop.send(Duration::ZERO);
    let err = served.server.bounded().await.expect_err("a panic");
    let payload = err.into_panic();
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"boom in connect"));
    assert_eq!(served.state.strong_count(), 0);
    assert_eq!(served.handle.last_error(), Some(error));
    assert!(relay.load_for_test(None).is_none());
    sockets.assert_released();
}

fn id_at(path: &Path) -> Option<FileId> {
    path_file_id(text(path)).expect("an inspectable path")
}

#[test]
fn a_bound_socket_is_held_until_its_name_is_gone_or_another_file_has_it() {
    let sockets = Sockets::new();
    let path = sockets.path("socket");
    let held = |bound: &BoundRecord| is_same_bound(text(&path), bound);
    assert!(record_bound(text(&path)).is_none());
    drop(UnixListener::bind(&path).expect("bind"));
    let exact = record_bound(text(&path)).expect("a bound socket");
    let BoundRecord::Exact(file) = &exact else {
        panic!("no identity: {exact:?}");
    };
    assert_eq!(id_at(&path), Some(file.id));
    assert!(held(&exact) && held(&BoundRecord::Fallback));
    std::fs::remove_file(&path).expect("unlink");
    assert!(!held(&exact) && !held(&BoundRecord::Fallback));
    #[cfg(target_os = "linux")]
    {
        // An open descriptor keeps the file system from giving the number to a new socket.
        let mut open = std::fs::read_dir("/proc/self/fd").expect("descriptors");
        assert!(open.any(|entry| {
            let meta = entry.and_then(|entry| std::fs::metadata(entry.path()));
            meta.is_ok_and(|meta| file_id(&meta) == file.id)
        }));
        drop(UnixListener::bind(&path).expect("bind another"));
        assert!(!held(&exact) && held(&BoundRecord::Fallback));
    }
}

#[tokio::test]
async fn chmod_of_a_linked_socket_is_not_taken_for_its_release() {
    let sockets = Sockets::new();
    let served = serve(sockets.servicer());
    let engine = sockets.engine(&served).await;
    for path in sockets.data() {
        let bound = record_bound(text(&path)).expect("a bound socket");
        let changed = || {
            let meta = std::fs::symlink_metadata(&path).expect("a linked socket");
            (meta.ctime(), meta.ctime_nsec())
        };
        let before = changed();
        until("chmod moves ctime", || {
            std::fs::set_permissions(&path, PermissionsExt::from_mode(0o700)).expect("chmod");
            changed() != before
        })
        .await;
        assert!(is_same_bound(text(&path), &bound));
    }
    // This client keeps both sockets bound, and so linked, past the stop.
    let client = served.client();
    served.stop_times_out().await;
    assert!(sockets.data().iter().all(|path| path.exists()));
    drop((client, engine));
    sockets.await_released().await;
}

/// A regular file in the directory's place makes every look at a socket fail with another error than
/// `NotFound`, for root as well.
#[tokio::test]
async fn a_socket_that_cannot_be_inspected_is_not_taken_for_released() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (sockets, moved) = (dir.path().join("sockets"), dir.path().join("moved"));
    std::fs::create_dir(&sockets).expect("the sockets' directory");
    let served = serve(VllmInProcessServicer::new(config_in(&sockets), None).expect("servicer"));
    until_bound(&[sockets.join("handshake")]).await;
    let path = sockets.join("engine-in.sock");
    let exact = record_bound(text(&path)).expect("a bound socket");
    std::fs::rename(&sockets, &moved).expect("move the directory");
    std::fs::write(&sockets, b"").expect("a file in its place");
    let error = path_file_id(text(&path)).expect_err("no directory");
    assert_ne!(error.kind(), io::ErrorKind::NotFound);
    let (logs, _subscriber) = thread_logs(tracing::Level::WARN);
    let fallback = record_bound(text(&path)).expect("still recorded");
    assert!(matches!(fallback, BoundRecord::Fallback));
    assert_eq!(logs.lines_containing("could not identify").len(), 1);
    assert!(is_same_bound(text(&path), &exact) && is_same_bound(text(&path), &fallback));
    served.stop_times_out().await;
    assert!(moved.join("engine-in.sock").exists());
}

#[tokio::test]
async fn sockets_that_a_client_keeps_bound_time_the_stop_out() {
    let sockets = Sockets::new();
    // Leftovers that the servicer replaces with sockets of its own.
    for path in sockets.data() {
        drop(UnixListener::bind(path).expect("bind a leftover"));
    }
    let served = serve(sockets.servicer());
    let engine = sockets.engine(&served).await;
    let (client, state) = (served.client(), served.state.clone());
    served.stop_times_out().await;
    assert_eq!(state.strong_count(), 0);
    assert!(sockets.data().iter().all(|path| path.exists()));
    drop((client, engine));
    sockets.await_released().await;
}

#[tokio::test]
async fn files_that_the_servicer_did_not_bind_are_left_alone() {
    let sockets = Sockets::new();
    let [path, _] = sockets.data();
    std::fs::write(&path, b"unowned").expect("write a regular file");
    let served = serve(sockets.servicer());
    let error = served.failed().await;
    assert!(error.contains("not a socket"), "{error}");
    served.stop_clean().await;
    assert_eq!(std::fs::read(&path).expect("the file stays"), b"unowned");
    let sockets = Sockets::new();
    for path in sockets.all() {
        drop(UnixListener::bind(path).expect("bind a leftover"));
    }
    let leftovers = sockets.all().map(|path| id_at(&path));
    // The shutdown is ready at the first poll, before the connect task has run.
    let pending = stream::pending::<io::Result<DuplexStream>>();
    let s = sockets.servicer();
    let serving = s.serve_with_incoming_shutdown(pending, std::future::ready(Duration::ZERO));
    let done = serving.bounded().await;
    done.expect("nothing of the servicer's own to wait for");
    assert_eq!(sockets.all().map(|path| id_at(&path)), leftovers);
}

/// Another listener at an address that the servicer has let go of.
struct Replacement(PathBuf, UnixListener, Option<FileId>);
impl Replacement {
    async fn bind(path: PathBuf) -> Self {
        await_gone(&path).await;
        let listener = UnixListener::bind(&path).expect("bind a replacement");
        listener.set_nonblocking(true).expect("nonblocking");
        let id = id_at(&path);
        Self(path, listener, id)
    }
    fn assert_untouched(&self) {
        let Self(path, listener, id) = self;
        assert_eq!(id_at(path), *id);
        let _dialed = UnixStream::connect(path).expect("dial the replacement");
        listener.accept().expect("the replacement accepts");
    }
}

#[tokio::test]
async fn sockets_that_another_listener_took_over_do_not_time_the_stop_out() {
    let sockets = Sockets::new();
    let served = serve(sockets.servicer());
    let _engine = sockets.engine(&served).await;
    let replacement = Replacement::bind(sockets.handshake()).await;
    served.stop_clean().await;
    replacement.assert_untouched();
    assert!(sockets.data().iter().all(|path| !path.exists()));
    let sockets = Sockets::new();
    let served = serve(sockets.servicer_giving_up_after(Duration::from_millis(30)));
    served.failed().await;
    let [data_in, data_out] = sockets.data();
    let r0 = Replacement::bind(data_in).await;
    let r1 = Replacement::bind(data_out).await;
    served.stop_clean().await;
    r0.assert_untouched();
    r1.assert_untouched();
}

#[tokio::test]
async fn a_servicer_that_loses_the_handshake_address_stops_cleanly() {
    for stop_early in [true, false] {
        let sockets = Sockets::new();
        let winner = serve(sockets.servicer());
        until_bound(&sockets.all()).await;
        let mut config = sockets.config();
        config.servicer.ipc_base_url = format!("ipc://{}", sockets.path("loser").display());
        let loser = serve(VllmInProcessServicer::new(config, None).expect("servicer"));
        let own = [
            sockets.path("loser-in.sock"),
            sockets.path("loser-out.sock"),
        ];
        let done = || loser.handle.last_error().is_some() || (stop_early && own[0].exists());
        until("the loser binds or fails", done).await;
        loser.stop_clean().await;
        assert!(own.iter().all(|path| !path.exists()));
        assert!(sockets.handshake().exists());
        let _engine = sockets.engine(&winner).await;
        assert_eq!(winner.handle.last_error(), None);
        winner.stop_clean().await;
    }
}

/// A second link brings an own socket back after its unlink, as an unlink that failed leaves it.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn an_own_socket_that_stays_linked_times_the_stop_out() {
    let startup = Duration::from_secs(5);
    for (connected, name) in [
        (true, "handshake"),
        (false, "handshake"),
        (false, "engine-in.sock"),
    ] {
        for unlinked_late in [false, true] {
            let sockets = Sockets::new();
            let served = serve(sockets.servicer_giving_up_after(startup));
            until_bound(&sockets.all()).await;
            let (path, saved) = (sockets.path(name), sockets.path("saved"));
            std::fs::hard_link(&path, &saved).expect("a second link");
            let _engine = if connected {
                Some(sockets.engine(&served).await)
            } else {
                tokio::time::pause();
                tokio::time::sleep(startup * 2).await;
                tokio::time::resume();
                served.failed().await;
                None
            };
            await_gone(&path).await;
            std::fs::hard_link(&saved, &path).expect("the first link again");
            if unlinked_late {
                tokio::time::pause();
                let started = Instant::now();
                let server = stop_until_state_released(served).await;
                tokio::time::sleep(Duration::from_millis(50)).await;
                tokio::task::yield_now().await;
                assert!(!server.is_finished());
                std::fs::remove_file(&path).expect("unlink");
                join_clean(server).await;
                let waited = started.elapsed();
                assert!(waited >= Duration::from_millis(50), "{waited:?}");
                assert!(waited < RELEASE_BOUND, "{waited:?}");
                tokio::time::resume();
            } else {
                served.stop_times_out().await;
            }
        }
    }
}

async fn stop_until_state_released(served: Served) -> JoinHandle<Result<(), ServicerError>> {
    let _ = served.stop.send(Duration::ZERO);
    await_state_released(&served.state).await;
    tokio::task::yield_now().await;
    assert!(!served.server.is_finished());
    served.server
}

async fn serve_with_removal_gate(
    servicer: VllmInProcessServicer,
) -> (Served, std_mpsc::Sender<()>) {
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let served = serve(servicer.with_removal_hook_for_test(move || {
        tokio::task::spawn_blocking(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(MOCK_DEADLINE);
        });
    }));
    entered_rx.bounded().await.expect("removal hook entered");
    (served, release_tx)
}

#[test]
fn a_stop_awaits_an_in_flight_stale_ipc_unlink_or_times_out() {
    for ends_in_time in [true, false] {
        current_thread_rt(false, Some(1)).block_on(async {
            let sockets = Sockets::new();
            let [stale_in, _] = sockets.data();
            drop(UnixListener::bind(&stale_in).expect("bind stale socket"));
            let (served, release_tx) = serve_with_removal_gate(sockets.servicer()).await;
            assert!(stale_in.exists());
            if ends_in_time {
                let server = stop_until_state_released(served).await;
                assert!(stale_in.exists());
                drop(release_tx);
                join_clean(server).await;
                assert!(!stale_in.exists());
                Replacement::bind(stale_in).await.assert_untouched();
            } else {
                let (logs, _subscriber) = thread_logs(tracing::Level::WARN);
                tokio::time::pause();
                let started = Instant::now();
                let server = stop_until_state_released(served).await;
                tokio::time::advance(RELEASE_BOUND - Duration::from_millis(10)).await;
                tokio::task::yield_now().await;
                assert!(!server.is_finished());
                tokio::time::advance(Duration::from_millis(20)).await;
                tokio::task::yield_now().await;
                assert!(server.is_finished());
                assert_stop_timeout(join_server(server).await);
                assert!(started.elapsed() >= RELEASE_BOUND);
                tokio::time::resume();
                let lines = logs.lines_containing("stale IPC unlink outlived");
                assert_eq!(lines.len(), 1);
                assert!(lines[0].contains(text(&stale_in)), "{}", lines[0]);
                assert!(stale_in.exists());
                drop(release_tx);
                await_gone(&stale_in).await;
            }
        });
    }
}

#[test]
fn an_aborted_stale_ipc_unlink_failure_is_logged_with_path_and_error() {
    struct DirModeGuard(PathBuf);
    impl Drop for DirModeGuard {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, PermissionsExt::from_mode(0o700));
        }
    }
    current_thread_rt(false, Some(1)).block_on(async {
        let logs = captured_logs();
        let dir = tempfile::tempdir().expect("tempdir");
        let sockets_dir = dir.path().join("sockets");
        std::fs::create_dir(&sockets_dir).expect("sockets dir");
        let stale_in = sockets_dir.join("engine-in.sock");
        let probe = sockets_dir.join("probe");
        std::fs::write(&probe, b"").expect("probe file");
        drop(UnixListener::bind(&stale_in).expect("bind stale socket"));
        let servicer = VllmInProcessServicer::new(config_in(&sockets_dir), None).expect("servicer");
        let (served, release_tx) = serve_with_removal_gate(servicer).await;
        assert!(stale_in.exists());
        let _restore = DirModeGuard(sockets_dir.clone());
        let set_mode = |m| std::fs::set_permissions(&sockets_dir, PermissionsExt::from_mode(m));
        set_mode(0o500).expect("read-only dir");
        let expected_err = match std::fs::remove_file(&probe) {
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied => Some(e.to_string()),
            Ok(()) => {
                set_mode(0o700).expect("restore dir");
                std::fs::rename(&sockets_dir, dir.path().join("moved")).expect("move dir");
                std::fs::write(&sockets_dir, b"").expect("file in dir place");
                None
            }
            Err(error) => panic!("unexpected probe error: {error}"),
        };
        let server = stop_until_state_released(served).await;
        drop(release_tx);
        join_clean(server).await;
        let lines = logs.lines_containing(text(&stale_in));
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line = &lines[0];
        assert!(line.contains("failed to remove stale ipc socket"), "{line}");
        if let Some(expected) = &expected_err {
            assert!(lines[0].contains(expected), "{}", lines[0]);
            assert!(stale_in.exists());
        }
    });
}
