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
        vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
    },
    EngineId,
};
use futures::StreamExt;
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
        golden, RankSource, RelayConfig, ReplayFrameStream, SubFrameStream, ZmqFrameTransport,
        DEFAULT_LOAD_TICK, RELAY_START_ENV,
    },
    requests::CancelReason,
    servicer::KvRelayState,
    testing::{handshake_address, servicer_config, thread_logs, Bounded},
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

fn serve_on<IO>(
    servicer: VllmInProcessServicer,
    incoming: impl Stream<Item = io::Result<IO>> + Send + 'static,
) -> Served
where
    IO: AsyncRead + AsyncWrite + Connected + Unpin + Send + 'static,
{
    let handle = servicer.handle();
    let state = Arc::downgrade(&servicer.state);
    let (stop, stopping) = oneshot::channel();
    #[expect(clippy::disallowed_methods, reason = "awaited or aborted by the test")]
    let server = tokio::spawn(servicer.serve_with_incoming_shutdown(incoming, async {
        stopping.await.unwrap_or(Duration::ZERO)
    }));
    Served {
        handle,
        state,
        stop,
        server,
    }
}

fn no_connections() -> stream::Pending<io::Result<DuplexStream>> {
    stream::pending()
}

fn serve(servicer: VllmInProcessServicer) -> Served {
    serve_on(servicer, no_connections())
}

async fn serve_tcp(servicer: VllmInProcessServicer) -> (Served, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    let served = serve_on(servicer, VllmInProcessServicer::tcp_incoming(listener));
    (served, address)
}

impl Served {
    async fn stop(self, grace: Duration) -> Result<(), ServicerError> {
        let _ = self.stop.send(grace);
        self.server.bounded().await.expect("the server's task")
    }

    async fn stop_clean(self) {
        self.stop(Duration::ZERO).await.expect("a clean stop");
    }

    /// Stops on a paused clock and expects the release bound to run out.
    async fn stop_times_out(self) {
        tokio::time::pause();
        let started = Instant::now();
        let stopped = self.stop(Duration::ZERO).await;
        assert!(
            matches!(stopped, Err(ServicerError::StopTimeout)),
            "{stopped:?}"
        );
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
        let state = self.held_state();
        state.shared.engine.client.get().cloned().expect("a client")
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
    let service = service.to_string();
    let response = HealthClient::new(channel.clone())
        .check(HealthCheckRequest { service })
        .bounded()
        .await
        .expect("health check");
    ServingStatus::try_from(response.into_inner().status).expect("a status")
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
        ..Default::default()
    };
    engine
        .send_outputs(&EngineCoreOutputs::RequestBatch(batch))
        .bounded()
        .await
        .expect("send outputs");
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

async fn bound_publisher(path: &Path) -> (PubSocket, String) {
    let endpoint = format!("ipc://{}", path.display());
    let mut publisher = PubSocket::new();
    publisher.bind(&endpoint).await.expect("bind a publisher");
    (publisher, endpoint)
}

/// Publishes the first batch until the relay has it: a subscription misses what precedes it.
async fn publish_until_relayed(publisher: &mut PubSocket, relay: &KvEventRelay) {
    if std::env::var(RELAY_START_ENV).is_ok_and(|value| value.trim().eq_ignore_ascii_case("lazy")) {
        relay.start();
    }
    let batch = golden::bytes(golden::BATCH1);
    async {
        let mut turn = 0u32;
        while relay.counts().relayed < 1 {
            if turn.is_multiple_of(64) {
                let frame = golden::frame(b"kv", 0, &batch);
                publisher.send(frame).await.expect("publish");
            }
            turn = turn.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
}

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
        _cx: &mut Context<'_>,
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
        _cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.written.extend_from_slice(buf);
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.flushed = true;
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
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
        written: Vec::new(),
        flushed: false,
        shutdown: false,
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

    fn process(&self, _request: MediaRequest) -> BoxFuture<Result<ProcessedMedia, MediaError>> {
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
    assert!(refusal(media, None).contains("media_processor"));

    let mut tcp = sockets.config();
    tcp.servicer.ipc_base_url = "tcp://127.0.0.1:1".to_string();
    tcp.servicer.handshake_address = tcp.servicer.ipc_base_url.clone();
    assert!(refusal(tcp.clone(), Some(idle_relay(&[0]))).contains("ipc://"));
    let servicer = VllmInProcessServicer::new(tcp, None).expect("no relay to refuse");
    let relay = servicer.state.shared.kv_relay_state();
    assert!(matches!(relay, KvRelayState::Pending));

    let mut metrics = sockets.config();
    metrics.servicer.metrics_bind_address = Some("not-host-port".to_string());
    metrics.model.kv_events_endpoint = "ipc:///tmp/unbound-configured".to_string();
    let relay = idle_relay(&[0]);
    let servicer = VllmInProcessServicer::new(metrics, Some(Arc::clone(&relay)));
    let servicer = servicer.expect("ignores the metrics address");
    assert!(!servicer.state.shared.metrics.enabled());
    let installed = servicer.state.shared.kv_relay();
    assert!(Arc::ptr_eq(&installed.expect("a relay"), &relay));
}

/// A subscriber takes the second publisher's batches for ones of the first that it has had.
#[test]
fn new_refuses_a_relay_with_two_publishers_for_one_rank() {
    let sockets = Sockets::new();
    let relay = |ranks: &[i32]| {
        let sources = ranks
            .iter()
            .enumerate()
            .map(|(publisher, &rank)| RankSource {
                rank,
                endpoint: format!(
                    "ipc://{}",
                    sockets.path(&format!("kv-{publisher}")).display()
                ),
                replay_endpoint: None,
                topic: None,
            });
        Some(KvEventRelay::new(RelayConfig::from_sources(
            sources.collect(),
            "kv",
        )))
    };
    for ranks in [&[0, 0][..], &[0, 1, 0]] {
        let refused = refusal(sockets.config(), relay(ranks));
        assert!(refused.contains("two sources for one rank"), "{refused}");
    }
    let mut two = sockets.config();
    two.servicer.engine_count = 2;
    let servicer = VllmInProcessServicer::new(two, relay(&[0, 1]));
    servicer.expect("one publisher for each rank");
}

#[test]
fn new_refuses_otlp_traces_endpoint() {
    let sockets = Sockets::new();
    let mut config = sockets.config();
    config.model.otlp_traces_endpoint = Some("http://127.0.0.1:4317".to_string());
    assert!(refusal(config, None).contains("otlp_traces_endpoint"));
}

#[test]
fn new_refuses_a_relay_with_a_rank_outside_u16() {
    let sockets = Sockets::new();
    let over_max = i32::from(u16::MAX) + 1;
    for ranks in [&[-1, 0][..], &[0, -1], &[over_max], &[0, over_max]] {
        let refused = refusal(sockets.config(), Some(idle_relay(ranks)));
        assert!(refused.contains("0..=65535"), "{refused}");
    }
    let mut two = sockets.config();
    two.servicer.engine_count = 2;
    let servicer = VllmInProcessServicer::new(two, Some(idle_relay(&[0, i32::from(u16::MAX)])));
    servicer.expect("ranks at the u16 bounds");
}

#[test]
fn new_refuses_a_relay_with_more_sources_than_engine_count() {
    let sockets = Sockets::new();
    let refused = refusal(sockets.config(), Some(idle_relay(&[0, 7])));
    assert!(
        refused.contains("more sources than engine_count"),
        "{refused}"
    );

    let mut two = sockets.config();
    two.servicer.engine_count = 2;
    let refused = refusal(two.clone(), Some(idle_relay(&[0, 1, 2])));
    assert!(
        refused.contains("more sources than engine_count"),
        "{refused}"
    );

    VllmInProcessServicer::new(two.clone(), Some(idle_relay(&[0, 1])))
        .expect("sources matching engine_count");
    VllmInProcessServicer::new(two, Some(idle_relay(&[0])))
        .expect("fewer sources than engine_count");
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
    let (mut publisher, endpoint) = bound_publisher(&sockets.path("kv")).await;
    let relay = KvEventRelay::new(RelayConfig::for_publisher(&endpoint, None, "kv", 1));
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

    let mut client = VllmEngineClient::new(channel.clone());
    let events = client.subscribe_kv_events(common::SubscribeKvEventsRequest::default());
    let events = events.bounded().await.expect("subscribe");
    let batch = events.into_inner().message().bounded().await;
    let batch = batch.expect("a batch").expect("an open stream");
    assert_eq!(batch.sequence_number, 0);
    assert!(batch.load.is_some());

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
    assert!(!handle.engine_ready());
    assert_eq!(handle.last_error(), None);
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
    async fn assert_serve_refused(relay: &Arc<KvEventRelay>, expected: &str) {
        let sockets = Sockets::new();
        let served = serve(sockets.servicer_with(relay));
        match served.stop(Duration::ZERO).await {
            Err(ServicerError::InvalidConfig(message)) => {
                assert!(message.contains(expected), "{message}");
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        sockets.assert_released();
    }
    async fn assert_reuse_refused(relay: &Arc<KvEventRelay>) {
        let sockets = Sockets::new();
        if relay.is_started() {
            let message = refusal(sockets.config(), Some(Arc::clone(relay)));
            assert!(message.contains("already started"), "{message}");
        } else {
            assert_serve_refused(relay, "load source").await;
        }
    }
    let running = |relay: &KvEventRelay| Some(relay.load_for_test(None)?.running_requests);

    let preset = idle_relay(&[0]);
    preset.set_load_source(Arc::new(ForeignLoads));
    assert_serve_refused(&preset, "load source").await;
    assert_eq!(running(&preset), Some(99));

    let revoked = idle_relay(&[0]);
    assert!(revoked.bind_load_source(Arc::new(ForeignLoads)));
    revoked.revoke_load_source();
    assert_eq!(running(&revoked), None);
    assert_serve_refused(&revoked, "load source").await;

    let shared = idle_relay(&[0]);
    let sockets = Sockets::new();
    let served = serve(sockets.servicer_with(&shared));
    let _engine = sockets.engine(&served).await;
    assert_reuse_refused(&shared).await;
    shared.set_load_source(Arc::new(ForeignLoads));
    assert_eq!(running(&shared), Some(0));
    served.stop_clean().await;
    assert_reuse_refused(&shared).await;
}

struct FailingTransport;

impl ZmqFrameTransport for FailingTransport {
    fn subscribe(
        &self,
        _endpoint: &str,
        _topic: &str,
    ) -> futures::future::BoxFuture<'_, Result<Box<dyn SubFrameStream>, tonic::Status>> {
        Box::pin(std::future::ready(Err(tonic::Status::internal(
            "transport failed",
        ))))
    }

    fn open_replay(
        &self,
        _endpoint: &str,
        _from: u64,
    ) -> futures::future::BoxFuture<'_, Result<Box<dyn ReplayFrameStream>, String>> {
        Box::pin(std::future::ready(Err("replay failed".to_string())))
    }
}

struct AheadRuntime {
    start_tx: Option<mpsc::UnboundedSender<(Arc<KvEventRelay>, oneshot::Sender<()>)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl AheadRuntime {
    fn spawn(offset: Duration) -> Self {
        let (start_tx, mut start_rx) =
            mpsc::unbounded_channel::<(Arc<KvEventRelay>, oneshot::Sender<()>)>();
        let (ready_tx, ready_rx) = std_mpsc::channel();
        let thread = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .start_paused(true)
                .build()
                .expect("ahead runtime");
            rt.block_on(async move {
                tokio::time::advance(offset).await;
                let _ = ready_tx.send(());
                while let Some((relay, done)) = start_rx.recv().await {
                    relay.start();
                    until("ahead relay subscribed", || relay.subscribed()).await;
                    tokio::task::yield_now().await;
                    let _ = done.send(());
                }
            });
        });
        ready_rx
            .recv_timeout(MOCK_DEADLINE)
            .expect("ahead runtime ready");
        Self {
            start_tx: Some(start_tx),
            thread: Some(thread),
        }
    }

    async fn start_relay(&self, relay: &Arc<KvEventRelay>) {
        let (done_tx, done_rx) = oneshot::channel();
        self.start_tx
            .as_ref()
            .expect("ahead runtime alive")
            .send((Arc::clone(relay), done_tx))
            .expect("send start request");
        done_rx.bounded().await.expect("ahead started relay");
    }
}

impl Drop for AheadRuntime {
    fn drop(&mut self) {
        drop(self.start_tx.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn assert_unbound(relay: &KvEventRelay) {
    relay.set_load_source(Arc::new(ForeignLoads));
    assert_eq!(
        relay.load_for_test(None).map(|load| load.running_requests),
        Some(99)
    );
}

#[tokio::test]
async fn an_already_started_relay_on_another_runtime_is_refused_and_never_poisons_watchdog() {
    let ahead = AheadRuntime::spawn(Duration::from_secs(10));
    let sockets = Sockets::new();
    let (mut publisher, endpoint) = bound_publisher(&sockets.path("kv")).await;
    let relay_cfg = || RelayConfig::for_publisher(&endpoint, None, "kv", 1);

    let prestarted = KvEventRelay::new(relay_cfg());
    ahead.start_relay(&prestarted).await;
    assert!(prestarted.is_started());
    let message = refusal(sockets.config(), Some(Arc::clone(&prestarted)));
    assert!(message.contains("already started"), "{message}");
    assert_unbound(&prestarted);

    let late_started = KvEventRelay::new(relay_cfg());
    let late_sockets = Sockets::new();
    let servicer = late_sockets.servicer_with(&late_started);
    ahead.start_relay(&late_started).await;
    assert!(late_started.is_started());
    match serve(servicer).stop(Duration::ZERO).await {
        Err(ServicerError::InvalidConfig(message)) => {
            assert!(message.contains("already started"), "{message}");
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    late_sockets.assert_released();
    publish_until_relayed(&mut publisher, &late_started).await;
    assert_unbound(&late_started);

    let failing_cfg = || RelayConfig::for_publisher("inproc://fail", None, "kv", 1);
    let failed_early =
        KvEventRelay::with_transport(failing_cfg(), None, Arc::new(FailingTransport));
    ahead.start_relay(&failed_early).await;
    assert!(failed_early.is_started());
    let message = refusal(sockets.config(), Some(Arc::clone(&failed_early)));
    assert!(message.contains("already started"), "{message}");

    let failed_late = KvEventRelay::with_transport(failing_cfg(), None, Arc::new(FailingTransport));
    let failed_sockets = Sockets::new();
    let servicer = failed_sockets.servicer_with(&failed_late);
    ahead.start_relay(&failed_late).await;
    assert!(failed_late.is_started());
    match serve(servicer).stop(Duration::ZERO).await {
        Err(ServicerError::InvalidConfig(message)) => {
            assert!(message.contains("already started"), "{message}");
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    failed_sockets.assert_released();

    let mut config = sockets.config();
    config.servicer.engine_silence_timeout = Duration::from_secs(2);
    let fresh = KvEventRelay::new(relay_cfg());
    let served =
        serve(VllmInProcessServicer::new(config, Some(Arc::clone(&fresh))).expect("servicer"));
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
    let first = stream.next().bounded().await.expect("first token");
    assert!(first.is_ok(), "{first:?}");
    publish_until_relayed(&mut publisher, &fresh).await;

    tokio::time::pause();
    let before = fresh.counts().relayed;
    let batch = golden::bytes(golden::BATCH1);
    let wall_deadline = std::time::Instant::now() + MOCK_DEADLINE;
    async {
        for turn in 0..1u32 << 26 {
            if fresh.counts().relayed > before {
                return;
            }
            assert!(
                std::time::Instant::now() < wall_deadline,
                "relay did not accept seq 1 batch within {MOCK_DEADLINE:?} (relayed={})",
                fresh.counts().relayed
            );
            if turn.is_multiple_of(64) {
                let frame = golden::frame(b"kv", 1, &batch);
                publisher.send(frame).await.expect("publish seq 1");
            }
            tokio::task::yield_now().await;
        }
        panic!(
            "relay did not accept seq 1 batch within retry bound (relayed={})",
            fresh.counts().relayed
        );
    }
    .bounded()
    .await;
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
    let relay_cfg = || RelayConfig::for_publisher(&endpoint, None, "kv", 1);

    let used_early = KvEventRelay::new(relay_cfg());
    let used_late = KvEventRelay::new(relay_cfg());
    let late_sockets = Sockets::new();
    let late_servicer = late_sockets.servicer_with(&used_late);

    let runtime_a = AheadRuntime::spawn(Duration::from_secs(10));
    runtime_a.start_relay(&used_early).await;
    runtime_a.start_relay(&used_late).await;
    publish_until_relayed(&mut publisher, &used_early).await;
    publish_until_relayed(&mut publisher, &used_late).await;
    assert!(used_early.counts().relayed >= 1);
    assert!(used_late.counts().relayed >= 1);
    drop(runtime_a);

    assert!(used_early.is_started());
    let message = refusal(sockets.config(), Some(Arc::clone(&used_early)));
    assert!(message.contains("already started"), "{message}");
    assert_unbound(&used_early);

    assert!(used_late.is_started());
    match serve(late_servicer).stop(Duration::ZERO).await {
        Err(ServicerError::InvalidConfig(message)) => {
            assert!(message.contains("already started"), "{message}");
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    late_sockets.assert_released();
    assert_unbound(&used_late);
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
            let ahead = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .start_paused(true)
                .build()
                .expect("a second runtime");
            ahead.block_on(async move {
                tokio::time::advance(Duration::from_secs(10)).await;
                let relay = supplied.then(|| {
                    let mut relay = RelayConfig::for_publisher(&endpoint, None, "kv", 1);
                    relay.load_tick = tick;
                    KvEventRelay::new(relay)
                });
                VllmInProcessServicer::new(config, relay)
            })
        });
        let servicer = built.join().expect("join").expect("servicer");
        let relay = servicer.state.shared.kv_relay().expect("a relay");
        let served = serve(servicer);
        let _engine = sockets.engine(&served).await;

        tokio::time::pause();
        let started = Instant::now();
        let mut stream = relay
            .subscribe(common::SubscribeKvEventsRequest {
                load_records_before_first_batch: true,
                ..Default::default()
            })
            .expect("subscribe");
        let first = stream.next().bounded().await.expect("an open stream");
        let load = first.expect("a heartbeat").load.expect("a load record");
        assert!(load.load_only && load.sample == 1);
        let waited = started.elapsed();
        let expected = if supplied { tick } else { DEFAULT_LOAD_TICK };
        assert!(waited < expected * 2, "{waited:?}");

        drop((stream, relay));
        tokio::time::resume();
        served.stop_clean().await;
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
    let refused = generate(&state, request("inproc-late"), None).await;
    let refused = refused.err().expect("a refusal");
    assert_eq!(refused.code(), tonic::Code::Unavailable);
    assert!(refused.message().contains("draining"), "{refused}");
    drop(state);

    let ended = stream.message().bounded().await.expect_err("an ended call");
    assert_eq!(ended.code(), tonic::Code::Unavailable);
    assert!(ended.message().contains("shutting down"), "{ended}");
    assert_eq!(aborted(&mut engine_in).await, [id]);
    drop(stream);
    let stopped = served.server.bounded().await.expect("the server's task");
    stopped.expect("a clean stop");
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
    let dialed = TcpStream::connect(address).bounded().await;
    let refused = dialed.expect_err("a closed listener");
    assert_eq!(refused.kind(), io::ErrorKind::ConnectionRefused);
    assert_eq!(watched(&mut watch).await, ServingStatus::NotServing);
    assert!(!served.server.is_finished());

    drop((watch, client));
    let stopped = served.server.bounded().await.expect("the server's task");
    stopped.expect("a clean stop");
    assert!(logs.lines_containing("incoming stream ended").is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_without_grace_closes_open_streams_and_flushes_their_aborts() {
    let sockets = Sockets::new();
    let (mut publisher, endpoint) = bound_publisher(&sockets.path("kv")).await;
    let relay = KvEventRelay::new(RelayConfig::for_publisher(&endpoint, None, "kv", 1));
    let (served, address) = serve_tcp(sockets.servicer_with(&relay)).await;
    let (mut engine_in, mut engine_out) = sockets.engine(&served).await.split();
    publish_until_relayed(&mut publisher, &relay).await;
    let mut client = VllmEngineClient::new(channel(address).await);
    let events = client.subscribe_kv_events(common::SubscribeKvEventsRequest::default());
    let mut events = events.bounded().await.expect("subscribe").into_inner();
    let batch = events.message().bounded().await.expect("a batch");
    assert_eq!(batch.expect("an open stream").sequence_number, 0);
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
        let Served {
            state,
            stop: signal,
            server,
            ..
        } = served;
        let mut signal = Some(signal);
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
            let stopped = server.bounded().await.expect("the server's task");
            stopped.expect("a clean stop");
            sockets.assert_released();
        }
        assert_eq!(aborted(&mut engine_in).await, [id]);
        until("the state is released", || state.strong_count() == 0).await;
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
    let state = served.state;
    until("the state is released", || state.strong_count() == 0).await;
    assert!(relay.load_for_test(None).is_none());
    sockets.await_released().await;
}

#[test]
fn dropping_the_runtime_of_a_connected_server_does_not_panic() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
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
        let served = serve_on(servicer, UnboundedReceiverStream::new(accepted));
        let mut connection = open_connection(&incoming).await;
        until_bound(&sockets.all()).await;
        assert!(state.shared.kv_relay().is_some());

        let Served {
            handle,
            state: weak,
            stop,
            server,
        } = served;
        let _stop = if abort {
            server.abort();
            Some(stop)
        } else {
            let _ = stop.send(Duration::ZERO);
            None
        };
        let disabled = || state.shared.kv_relay().is_none();
        until("the relay is disabled", disabled).await;
        assert!(!state.shared.registry.is_accepting());
        assert_eq!(cancelled.try_recv(), Ok(CancelReason::Shutdown));
        until_closed(&mut connection).await;
        drop((registration, state));
        if abort {
            assert_cancelled(server.await);
            until("the state is released", || weak.strong_count() == 0).await;
            sockets.await_released().await;
        } else {
            let stopped = server.bounded().await.expect("the server's task");
            stopped.expect("a clean stop");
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
    let release = async {
        tokio::time::sleep(Duration::from_millis(10)).await;
        drop(held);
    };
    let (stopped, ()) = tokio::join!(served.stop(Duration::ZERO), release);
    stopped.expect("a clean stop");
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(10), "{waited:?}");
    assert!(waited < Duration::from_millis(100), "{waited:?}");

    let sockets = Sockets::new();
    let servicer = sockets.servicer();
    let _held = Arc::clone(&servicer.state);
    let started = Instant::now();
    let stopped = serve(servicer).stop(Duration::ZERO).await;
    assert!(
        matches!(stopped, Err(ServicerError::StopTimeout)),
        "{stopped:?}"
    );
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

#[tokio::test]
async fn an_ended_incoming_stream_stops_the_servicer() {
    let sockets = Sockets::new();
    let relay = idle_relay(&[0]);
    let servicer = sockets.servicer_with(&relay);
    let registered = servicer.state.shared.registry.register("in-flight");
    let (_registration, mut cancelled) = registered.expect("register");
    let (incoming, accepted) = mpsc::unbounded_channel::<io::Result<TcpStream>>();
    let served = serve_on(servicer, UnboundedReceiverStream::new(accepted));
    let _engine = sockets.engine(&served).await;
    assert!(relay.load_for_test(None).is_some());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("address");
    let accept = async {
        let (stream, _) = listener.accept().await.expect("accept");
        incoming.send(Ok(stream)).expect("a serving servicer");
    };
    let ((), channel) = tokio::join!(accept, channel(address));
    // A graceful shutdown alone would wait for this watch without end.
    let mut client = HealthClient::new(channel);
    let mut watch = open_watch(&mut client).await;

    let (logs, _subscriber) = thread_logs(tracing::Level::INFO);
    drop(incoming);
    let stopped = served.server.bounded().await.expect("the server's task");
    stopped.expect("a clean stop without a shutdown signal");
    assert_eq!(logs.lines_containing("incoming stream ended").len(), 1);
    assert_eq!(served.state.strong_count(), 0);
    assert_eq!(cancelled.try_recv(), Ok(CancelReason::Shutdown));
    assert!(relay.load_for_test(None).is_none());
    until_ended(&mut watch).await;

    // With no connection to close, the server ends before it asks for the grace.
    let sockets = Sockets::new();
    let ended = stream::empty::<io::Result<DuplexStream>>();
    let served = serve_on(sockets.servicer(), ended);
    let stopped = served.server.bounded().await.expect("the server's task");
    stopped.expect("a clean stop without a shutdown signal");
    assert_eq!(logs.lines_containing("incoming stream ended").len(), 2);
}

struct DropSignalsShutdown<S> {
    inner: S,
    stop: Option<(oneshot::Sender<Duration>, Duration)>,
}

impl<S: Stream + Unpin> Stream for DropSignalsShutdown<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

impl<S> Drop for DropSignalsShutdown<S> {
    fn drop(&mut self) {
        if let Some((tx, grace)) = self.stop.take() {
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
        let stream = DropSignalsShutdown {
            inner: UnboundedReceiverStream::new(accepted),
            stop: Some((stop_tx, grace)),
        };
        let servicer = sockets.servicer();
        let state = Arc::downgrade(&servicer.state);
        #[expect(clippy::disallowed_methods, reason = "awaited by the test")]
        let server = tokio::spawn(servicer.serve_with_incoming_shutdown(stream, async {
            stop_rx.await.unwrap_or(Duration::ZERO)
        }));

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("address");
        let accept = async {
            let (conn, _) = listener.accept().await.expect("accept");
            incoming.send(Ok(conn)).expect("a serving servicer");
        };
        let ((), chan) = tokio::join!(accept, channel(address));
        let mut client = HealthClient::new(chan);
        let mut watch = client
            .watch(HealthCheckRequest::default())
            .bounded()
            .await
            .expect("watch")
            .into_inner();
        assert_eq!(watched(&mut watch).await, ServingStatus::NotServing);

        let (logs, _subscriber) = thread_logs(tracing::Level::INFO);
        tokio::time::pause();
        let started = Instant::now();
        drop(incoming);
        let stopped = server.bounded().await.expect("the server's task");
        stopped.expect("immediate EOF stop");
        let waited = started.elapsed();
        tokio::time::resume();
        assert!(
            waited < Duration::from_secs(1),
            "EOF waited grace: {waited:?}"
        );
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
        let served = serve_on(servicer, UnboundedReceiverStream::new(accepted));
        let mut connection = open_connection(&incoming).await;
        let _engine = sockets.engine(&served).await;
        let entered = tokio::task::spawn_blocking(move || entering.recv_timeout(MOCK_DEADLINE));
        entered.await.expect("join").expect("the hook is entered");

        let _ = served.stop.send(Duration::ZERO);
        until_closed(&mut connection).await;
        let release = (!ends_in_time).then_some(release);
        let stopped = served.server.bounded().await.expect("the server's task");
        if ends_in_time {
            stopped.expect("a clean stop");
        } else {
            assert!(
                matches!(stopped, Err(ServicerError::StopTimeout)),
                "{stopped:?}"
            );
        }
        drop(release);
        let state = served.state;
        until("the state is released", || state.strong_count() == 0).await;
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
    let recorded = served.held_state().shared.engine.error();
    assert_eq!(recorded.as_ref(), Some(&error));
    assert!(relay.load_for_test(None).is_some());

    let _ = served.stop.send(Duration::ZERO);
    let panicked = served.server.bounded().await.expect_err("a panic");
    let payload = panicked.into_panic();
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
    let config = config_in(&sockets);
    let served = serve(VllmInProcessServicer::new(config, None).expect("servicer"));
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
    assert!(is_same_bound(text(&path), &exact));
    assert!(is_same_bound(text(&path), &fallback));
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
    let kept = std::fs::read(&path).expect("the file stays");
    assert_eq!(kept, b"unowned");

    let sockets = Sockets::new();
    for path in sockets.all() {
        drop(UnixListener::bind(path).expect("bind a leftover"));
    }
    let leftovers = sockets.all().map(|path| id_at(&path));
    // The shutdown is ready at the first poll, before the connect task has run.
    let at_once = std::future::ready(Duration::ZERO);
    let serving = sockets
        .servicer()
        .serve_with_incoming_shutdown(no_connections(), at_once);
    let stopped = serving.bounded().await;
    stopped.expect("nothing of the servicer's own to wait for");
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
    let replacements = [
        Replacement::bind(data_in).await,
        Replacement::bind(data_out).await,
    ];
    served.stop_clean().await;
    for replacement in &replacements {
        replacement.assert_untouched();
    }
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
        until("the loser binds or fails", || {
            loser.handle.last_error().is_some() || (stop_early && own[0].exists())
        })
        .await;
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
                let unlink = async {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    std::fs::remove_file(&path).expect("unlink");
                };
                let (stopped, ()) = tokio::join!(served.stop(Duration::ZERO), unlink);
                stopped.expect("a clean stop once the socket is unlinked");
                tokio::time::resume();
            } else {
                served.stop_times_out().await;
            }
        }
    }
}

#[test]
fn a_stop_awaits_an_in_flight_stale_ipc_unlink_or_times_out() {
    for ends_in_time in [true, false] {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("runtime");
        rt.block_on(async {
            let sockets = Sockets::new();
            let [stale_in, _] = sockets.data();
            drop(UnixListener::bind(&stale_in).expect("bind stale socket"));
            let (entered_tx, entered_rx) = oneshot::channel::<()>();
            let (release_tx, release_rx) = std_mpsc::channel::<()>();
            let servicer = sockets.servicer().with_removal_hook_for_test(move || {
                tokio::task::spawn_blocking(move || {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv_timeout(MOCK_DEADLINE);
                });
            });
            let served = serve(servicer);
            entered_rx.bounded().await.expect("removal hook entered");
            assert!(stale_in.exists());

            if ends_in_time {
                let _ = served.stop.send(Duration::ZERO);
                until("the state is released", || served.state.strong_count() == 0).await;
                tokio::task::yield_now().await;
                assert!(!served.server.is_finished());
                assert!(stale_in.exists());
                drop(release_tx);
                let stopped = served.server.bounded().await.expect("the server's task");
                stopped.expect("a clean stop after stale unlink finishes");
                assert!(!stale_in.exists());
                let replacement = Replacement::bind(stale_in).await;
                replacement.assert_untouched();
            } else {
                let (logs, _subscriber) = thread_logs(tracing::Level::WARN);
                tokio::time::pause();
                let started = Instant::now();
                let _ = served.stop.send(Duration::ZERO);
                until("the state is released", || served.state.strong_count() == 0).await;
                tokio::task::yield_now().await;
                assert!(!served.server.is_finished());
                tokio::time::advance(RELEASE_BOUND - Duration::from_millis(10)).await;
                tokio::task::yield_now().await;
                assert!(!served.server.is_finished());
                tokio::time::advance(Duration::from_millis(20)).await;
                tokio::task::yield_now().await;
                assert!(served.server.is_finished());
                let stopped = served.server.bounded().await.expect("the server's task");
                assert!(
                    matches!(stopped, Err(ServicerError::StopTimeout)),
                    "{stopped:?}"
                );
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

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .expect("runtime");
    rt.block_on(async {
        let dir = tempfile::tempdir().expect("tempdir");
        let sockets_dir = dir.path().join("sockets");
        std::fs::create_dir(&sockets_dir).expect("sockets dir");
        let stale_in = sockets_dir.join("engine-in.sock");
        let probe = sockets_dir.join("probe");
        std::fs::write(&probe, b"").expect("probe file");
        drop(UnixListener::bind(&stale_in).expect("bind stale socket"));

        let (entered_tx, entered_rx) = oneshot::channel::<()>();
        let (release_tx, release_rx) = std_mpsc::channel::<()>();
        let servicer = VllmInProcessServicer::new(config_in(&sockets_dir), None)
            .expect("servicer")
            .with_removal_hook_for_test(move || {
                tokio::task::spawn_blocking(move || {
                    let _ = entered_tx.send(());
                    let _ = release_rx.recv_timeout(MOCK_DEADLINE);
                });
            });
        let served = serve(servicer);
        entered_rx.bounded().await.expect("removal hook entered");
        assert!(stale_in.exists());

        let _restore = DirModeGuard(sockets_dir.clone());
        std::fs::set_permissions(&sockets_dir, PermissionsExt::from_mode(0o500))
            .expect("read-only dir");
        let expected_err = match std::fs::remove_file(&probe) {
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                Some(error.to_string())
            }
            Ok(()) => {
                std::fs::set_permissions(&sockets_dir, PermissionsExt::from_mode(0o700))
                    .expect("restore dir");
                let moved = dir.path().join("moved");
                std::fs::rename(&sockets_dir, &moved).expect("move dir");
                std::fs::write(&sockets_dir, b"").expect("file in dir place");
                None
            }
            Err(error) => panic!("unexpected probe error: {error}"),
        };

        let (logs, _subscriber) = thread_logs(tracing::Level::WARN);
        let _ = served.stop.send(Duration::ZERO);
        until("the state is released", || served.state.strong_count() == 0).await;
        tokio::task::yield_now().await;
        assert!(!served.server.is_finished());

        drop(release_tx);
        let stopped = served.server.bounded().await.expect("the server's task");
        stopped.expect("failed stale unlink of an unowned socket does not time out stop");

        let lines = logs.lines_containing("stale IPC unlink failed");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains(text(&stale_in)), "{}", lines[0]);
        if let Some(expected) = &expected_err {
            assert!(lines[0].contains(expected), "{}", lines[0]);
            assert!(stale_in.exists());
        }
    });
}
