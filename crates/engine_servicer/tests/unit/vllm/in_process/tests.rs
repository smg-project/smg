use std::{
    collections::BTreeSet,
    io,
    path::Path,
    pin::Pin,
    sync::{mpsc as std_mpsc, Arc},
    task::{Context, Poll},
    time::Duration,
};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, EngineInbound, MockEngine},
    protocol::vllm::output::{
        EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
    },
    EngineId,
};
use futures::StreamExt;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient},
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, watch},
    time::{timeout, Instant},
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::transport::{server::Connected, Channel};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};
use zeromq::prelude::*;

use super::*;
use crate::{
    kv_events::{golden, RelayConfig},
    requests::CancelReason,
    testing::{bound_publisher, handshake_address, next_batch, servicer_config, Bounded},
    vllm::{
        BoxFuture, MediaError, MediaProcessor, MediaRequest, ProcessedMedia, VllmModelInfo,
        PIXEL_MODALITIES,
    },
    ServicerConfig,
};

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

pub(super) fn test_config(dir: &Path) -> VllmServicerConfig {
    let handshake = handshake_address(dir);
    VllmServicerConfig {
        servicer: servicer_config(dir, &handshake),
        model: VllmModelInfo {
            model_path: "org/inproc-unit".to_string(),
            served_model_name: "inproc-unit".to_string(),
            tokenizer_path: "org/inproc-unit".to_string(),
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

pub(super) fn tcp_test_config() -> VllmServicerConfig {
    let port = portpicker::pick_unused_port().expect("unused tcp port");
    let tcp = format!("tcp://127.0.0.1:{port}");
    let mut servicer = ServicerConfig::new("127.0.0.1:0", tcp.clone(), tcp);
    servicer.engine_startup_timeout = Duration::from_secs(10);
    servicer.engine_startup_ceiling = None;
    VllmServicerConfig {
        servicer,
        model: VllmModelInfo {
            model_path: "org/inproc-tcp".to_string(),
            served_model_name: "inproc-tcp".to_string(),
            is_generation: true,
            max_context_length: 1024,
            data_parallel_size: 1,
            ..Default::default()
        },
        parallel_config: Default::default(),
        media_processor: None,
    }
}

pub(super) async fn connect_channel(addr: std::net::SocketAddr) -> Channel {
    Channel::from_shared(format!("http://{addr}"))
        .expect("channel uri")
        .connect()
        .bounded()
        .await
        .expect("connect channel")
}

pub(super) async fn wait_started(
    server: &JoinHandle<Result<(), ServicerError>>,
    rt_slot: &RuntimeSlot,
) {
    while !matches!(*rt_slot.lock().expect("rt"), RuntimeState::Serving(_)) {
        assert!(!server.is_finished(), "servicer exited before starting");
        tokio::task::yield_now().await;
    }
}

pub(super) async fn connect_mock_engine(
    handshake: &str,
    handle: &VllmInProcessHandle,
) -> MockEngine {
    let engine = connect_to_frontend(
        handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("handshake");
    async {
        while !handle.engine_ready() {
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    engine
}

async fn health_status(client: &mut HealthClient<Channel>, service: &str) -> ServingStatus {
    let response = client
        .check(HealthCheckRequest {
            service: service.to_string(),
        })
        .bounded()
        .await
        .expect("health check")
        .into_inner();
    ServingStatus::try_from(response.status).expect("valid serving status")
}

#[tokio::test]
async fn cancel_io_forwards_io_and_returns_broken_pipe_after_cancel() {
    let (cancel_tx, mut cancel_rx) = watch::channel(());
    let (conn_tx, mut conn_rx) = mpsc::unbounded_channel();
    let cancel = Some(Box::pin(async move { _ = cancel_rx.changed().await }) as CancelFut);
    let mut io = CancelIo(
        RecordingIo {
            read_data: b"ping".to_vec(),
            written: Vec::new(),
            flushed: false,
            shutdown: false,
        },
        cancel,
        conn_tx,
    );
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

#[test]
fn new_rejects_media_processor_and_clears_metrics_bind_address() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut with_media = test_config(dir.path());
    with_media.media_processor = Some(Arc::new(NoopMediaProcessor));
    match VllmInProcessServicer::new(with_media, None) {
        Err(ServicerError::InvalidConfig(msg)) => assert!(msg.contains("media_processor"), "{msg}"),
        other => panic!(
            "expected InvalidConfig for media_processor, got {}",
            other.is_ok()
        ),
    }

    let mut with_metrics = test_config(dir.path());
    with_metrics.servicer.metrics_bind_address = Some("not-host-port".to_string());
    let servicer = VllmInProcessServicer::new(with_metrics, None).expect("ignores metrics addr");
    assert!(!servicer.state.shared.metrics.enabled());
    assert!(servicer.state.media.is_none());
}

#[tokio::test]
async fn into_routes_serves_health_without_starting_connect_or_relay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (mut pub_socket, pub_endpoint) = bound_publisher().await;
    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
    let handle = servicer.handle();
    let relay = KvEventRelay::new(RelayConfig::for_publisher(&pub_endpoint, None, "kv", 1));
    assert!(handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("pre-serve install")
        .is_none());
    let routes = servicer.into_routes();

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer::grpc_server_builder()
            .add_routes(routes)
            .serve_with_incoming_shutdown(VllmInProcessServicer::tcp_incoming(listener), async {
                let _ = stop_rx.await;
            })
            .await
    });

    let channel = connect_channel(addr).await;
    let mut health = HealthClient::new(channel.clone());
    assert_eq!(
        health_status(&mut health, "").await,
        ServingStatus::NotServing
    );
    assert_eq!(
        health_status(&mut health, SERVICE_NAME).await,
        ServingStatus::NotServing
    );
    let mut client = VllmEngineClient::new(channel);
    let info = client
        .get_model_info(vllm::GetModelInfoRequest {})
        .bounded()
        .await
        .expect("model info")
        .into_inner();
    assert_eq!(info.model_path, "org/inproc-unit");
    assert!(!handle.engine_ready());
    assert!(handle.last_error().is_none());
    assert!(!dir.path().join("handshake").exists());
    assert!(!relay.tasks_started_for_test());
    pub_socket
        .send(golden::frame(b"kv", 0, &golden::bytes(golden::BATCH1)))
        .await
        .expect("publish");
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(relay.counts().relayed, 0);

    drop(client);
    drop(health);
    let _ = stop_tx.send(());
    server
        .bounded()
        .await
        .expect("join")
        .expect("routes server clean stop");
    drop(pub_socket);
}

#[tokio::test]
async fn tcp_lifecycle_handshake_health_generate_kv_relay_and_clean_shutdown() {
    let probe_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind probe");
    let probe_addr = probe_listener.local_addr().expect("probe addr");
    let mut probe_incoming = Box::pin(VllmInProcessServicer::tcp_incoming(probe_listener));
    let _probe_client = TcpStream::connect(probe_addr).await.expect("connect probe");
    let accepted = probe_incoming
        .next()
        .bounded()
        .await
        .expect("accepted item")
        .expect("accepted stream");
    assert!(accepted.nodelay().expect("nodelay query"));

    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let ipc_base = dir.path().join("engine");
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);

    let (mut boot_pub, boot_ep) = bound_publisher().await;
    let boot_relay = KvEventRelay::new(RelayConfig::for_publisher(&boot_ep, None, "kv", 1));
    let pre_handle = handle.clone();
    let pre_relay = Arc::clone(&boot_relay);
    // Installing from a plain OS thread before serve proves `start_at_boot` is deferred.
    assert!(
        std::thread::spawn(move || pre_handle.install_kv_relay(pre_relay))
            .join()
            .expect("pre-serve os thread join")
            .expect("pre-serve install")
            .is_none()
    );
    assert!(!boot_relay.tasks_started_for_test());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(VllmInProcessServicer::tcp_incoming(listener), async {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });

    let channel = connect_channel(addr).await;
    let mut health = HealthClient::new(channel.clone());
    let mut client = VllmEngineClient::new(channel);
    assert!(!handle.engine_ready());
    assert!(handle.last_error().is_none());
    assert_eq!(
        health_status(&mut health, "").await,
        ServingStatus::NotServing
    );

    let batch1 = golden::bytes(golden::BATCH1);
    async {
        let mut attempt = 0u32;
        while boot_relay.counts().relayed < 1 {
            if attempt.is_multiple_of(64) {
                boot_pub
                    .send(golden::frame(b"kv", 0, &batch1))
                    .await
                    .expect("publish boot seq 0");
            }
            attempt = attempt.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(boot_relay.tasks_started_for_test());

    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("mock engine handshake");
    async {
        while !handle.engine_ready() {
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(Path::new(&format!("{}-out.sock", ipc_base.display())).exists());
    assert_eq!(health_status(&mut health, "").await, ServingStatus::Serving);
    assert_eq!(
        health_status(&mut health, SERVICE_NAME).await,
        ServingStatus::Serving
    );

    handle.set_ready(false);
    assert_eq!(
        health_status(&mut health, "").await,
        ServingStatus::NotServing
    );
    let warming = client
        .health_check(vllm::HealthCheckRequest {})
        .bounded()
        .await
        .expect("warming")
        .into_inner();
    assert!(!warming.healthy);
    assert_eq!(warming.message, "Warming up");
    handle.set_ready(true);
    assert_eq!(health_status(&mut health, "").await, ServingStatus::Serving);

    handle.set_serving(false);
    assert_eq!(
        health_status(&mut health, "").await,
        ServingStatus::NotServing
    );
    let draining = client
        .health_check(vllm::HealthCheckRequest {})
        .bounded()
        .await
        .expect("draining")
        .into_inner();
    assert!(!draining.healthy);
    assert_eq!(draining.message, "Draining");
    handle.set_serving(true);
    assert_eq!(health_status(&mut health, "").await, ServingStatus::Serving);

    let (mut engine_in, mut engine_out) = engine.split();
    let req = vllm::GenerateRequest {
        request_id: "inproc-req-1".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(4),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let mut rpc = client
        .generate(req)
        .bounded()
        .await
        .expect("start generate")
        .into_inner();
    let inbound = engine_in.recv().bounded().await.expect("engine request");
    let EngineInbound::Add(added) = inbound else {
        panic!("expected Add request");
    };
    let req_id = added.request_id;
    engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: req_id.clone().into(),
                new_token_ids: vec![9, 10],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from([req_id])),
            ..Default::default()
        }))
        .bounded()
        .await
        .expect("send batch");
    let mut got_complete = false;
    while let Some(resp) = rpc.message().bounded().await.expect("generate chunk") {
        if let Some(vllm::generate_response::Response::Complete(done)) = resp.response {
            assert_eq!(done.output_ids, vec![9, 10]);
            got_complete = true;
        }
    }
    assert!(got_complete);

    let (mut mid_pub, mid_ep) = bound_publisher().await;
    let mid_relay = KvEventRelay::new(RelayConfig::for_publisher(&mid_ep, None, "kv", 1));
    let handle_for_thread = handle.clone();
    let mid_for_thread = Arc::clone(&mid_relay);
    let prev = std::thread::spawn(move || handle_for_thread.install_kv_relay(mid_for_thread))
        .join()
        .expect("os thread join")
        .expect("mid-serve install from os thread")
        .expect("previous relay returned");
    assert!(Arc::ptr_eq(&prev, &boot_relay));
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("mid relay"),
        &mid_relay
    ));
    async {
        let mut attempt = 0u32;
        while mid_relay.counts().relayed < 1 {
            if attempt.is_multiple_of(64) {
                mid_pub
                    .send(golden::frame(b"kv", 0, &batch1))
                    .await
                    .expect("publish mid seq 0");
            }
            attempt = attempt.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(matches!(
        handle.install_kv_relay(Arc::clone(&boot_relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("still mid"),
        &mid_relay
    ));

    drop(rpc);
    drop(client);
    drop(health);
    drop(engine_in);
    drop(engine_out);
    let _ = shutdown_tx.send(Duration::from_millis(50));
    server.bounded().await.expect("join").expect("clean stop");

    assert!(matches!(
        *rt_slot.lock().expect("rt lock"),
        RuntimeState::Stopped
    ));
    assert_eq!(weak.strong_count(), 0);
    assert!(!handle.engine_ready());
    assert!(handle.last_error().is_none());
    assert!(handle.kv_relay().is_none());
    assert!(!dir.path().join("handshake").exists());
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());

    let post_stop = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&post_stop))
        .expect("post-stop no-op")
        .is_none());
    assert!(!post_stop.is_bound_or_revoked());
    drop((boot_pub, mid_pub));
}

#[tokio::test]
async fn force_closes_open_stream_after_zero_drain_grace_and_releases_ipc_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let ipc_base = dir.path().join("engine");
    let (mut pub_socket, pub_ep) = bound_publisher().await;
    let relay = KvEventRelay::new(RelayConfig::for_publisher(&pub_ep, None, "kv", 1));

    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);
    handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("install relay");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(VllmInProcessServicer::tcp_incoming(listener), async {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;

    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("handshake");
    async {
        while !handle.engine_ready() || !relay.subscribed() {
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;

    let batch1 = golden::bytes(golden::BATCH1);
    async {
        let mut attempt = 0u32;
        while relay.counts().relayed < 1 {
            if attempt.is_multiple_of(64) {
                pub_socket
                    .send(golden::frame(b"kv", 0, &batch1))
                    .await
                    .expect("publish");
            }
            attempt = attempt.wrapping_add(1);
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;

    let mut client = VllmEngineClient::new(connect_channel(addr).await);
    let mut stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: false,
            ..Default::default()
        })
        .bounded()
        .await
        .expect("subscribe")
        .into_inner();
    let first = next_batch(&mut stream).await;
    assert_eq!(first.sequence_number, 0);

    let _ = shutdown_tx.send(Duration::ZERO);
    server
        .bounded()
        .await
        .expect("join")
        .expect("force-close clean stop");

    let ended = stream.message().bounded().await;
    assert!(
        matches!(ended, Ok(None) | Err(_)),
        "open stream must close on CancelIo BrokenPipe"
    );
    assert_eq!(weak.strong_count(), 0);
    assert!(!dir.path().join("handshake").exists());
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());
    drop((stream, client, pub_socket));
}

#[tokio::test]
async fn aborting_mid_handshake_cleans_tasks_ipc_sockets_and_revokes_relay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = test_config(dir.path());
    // Exceed MOCK_DEADLINE so dropping `connect_task.abort()` in TeardownGuard genuinely fails.
    config.servicer.engine_startup_timeout = Duration::from_secs(60);
    let handshake_path = dir.path().join("handshake");
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let ext_state = Arc::clone(&servicer.state);
    let weak = Arc::downgrade(&servicer.state);
    let signal = servicer.state.shared.engine.load_signal.clone();
    let (_reg, mut cancel_rx) = ext_state
        .shared
        .registry
        .register("inflight-mid-handshake")
        .expect("register active request");

    let relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("install relay");

    let live_dir = tempfile::tempdir().expect("live engine tempdir");
    let live_ipc = format!("ipc://{}", live_dir.path().join("live").display());
    let live_handshake = handshake_address(live_dir.path());
    let (live_client, _live_engine) = tokio::join!(
        engine_zmq_adapter::connect_with_eos(
            &live_ipc,
            "org/inproc-unit".to_string(),
            openai_protocol::worker::RuntimeType::Vllm,
            engine_zmq_adapter::Handshake::TcpOrIpc(&live_handshake),
            engine_zmq_client::HandshakeConfig {
                engine_count: 1usize.into(),
                parallel_config: Default::default(),
            },
            engine_zmq_adapter::EosTokenIds::default(),
            engine_zmq_client::StartupBudget {
                silence: Duration::from_secs(10),
                ceiling: None,
                liveness: None,
            },
        ),
        connect_to_frontend(
            &live_handshake,
            EngineId::from_engine_index(0),
            default_ready_response(),
        ),
    );
    let _ = ext_state
        .shared
        .engine
        .client
        .set(live_client.expect("live client"));
    let _live_engine = _live_engine.expect("live mock engine");
    assert!(relay.load_for_test(None).is_none());

    let (incoming_tx, incoming_rx) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (_shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(
        clippy::disallowed_methods,
        reason = "aborted intentionally to test TeardownGuard"
    )]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });

    let (mut client_io, server_io) = tokio::io::duplex(4096);
    incoming_tx.send(Ok(server_io)).expect("send duplex");
    // HTTP/2 client connection preface + empty SETTINGS frame keeps hyper's connection task alive.
    client_io
        .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00")
        .await
        .expect("write h2 preface");
    let mut settings = [0u8; 9];
    client_io
        .read_exact(&mut settings)
        .bounded()
        .await
        .expect("server h2 settings");

    async {
        while !matches!(*rt_slot.lock().expect("rt"), RuntimeState::Serving(_))
            || !handshake_path.exists()
        {
            assert!(!server.is_finished(), "servicer exited before handshake");
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(relay.load_for_test(None).is_some());

    server.abort();
    let _ = server.await;

    assert!(matches!(
        *rt_slot.lock().expect("rt"),
        RuntimeState::Stopped
    ));
    assert!(handle.last_error().is_none());
    assert!(!ext_state.shared.registry.is_accepting());
    assert_eq!(
        cancel_rx.try_recv().expect("cancelled"),
        CancelReason::Shutdown
    );
    assert!(ext_state.shared.kv_relay().is_none());
    assert!(ext_state.shared.live_engine().is_ok());
    assert!(relay.load_for_test(None).is_none());
    let mut tail = [0u8; 64];
    async {
        loop {
            match client_io.read(&mut tail).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
    }
    .bounded()
    .await;

    drop((_reg, ext_state, _live_engine));
    async {
        while let (v, true) = (signal.version(), weak.strong_count() > 0) {
            signal.changed(v).await;
        }
    }
    .bounded()
    .await;
    assert_eq!(weak.strong_count(), 0);
    assert!(
        servicer::await_handshake_release(
            &handshake_path.display().to_string(),
            servicer::HANDSHAKE_RELEASE_BOUND,
        )
        .await
    );
    drop(incoming_tx);
}

#[tokio::test]
async fn graceful_mid_handshake_stop_cleans_tasks_and_ipc_sockets() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = test_config(dir.path());
    config.servicer.engine_startup_timeout = Duration::from_secs(60);
    let handshake_path = dir.path().join("handshake");
    let ipc_base = dir.path().join("engine");
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);
    let (_incoming_tx, incoming_rx) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    async {
        while !matches!(*rt_slot.lock().expect("rt"), RuntimeState::Serving(_))
            || !handshake_path.exists()
        {
            assert!(!server.is_finished(), "servicer exited before handshake");
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;

    let _ = shutdown_tx.send(Duration::ZERO);
    server
        .bounded()
        .await
        .expect("join")
        .expect("graceful mid-handshake stop");
    assert!(!handshake_path.exists());
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());
    assert_eq!(weak.strong_count(), 0);
}

#[tokio::test(start_paused = true)]
async fn paused_clock_last_error_state_release_and_stop_timeout() {
    // Sub-case A: handshake timeout records `last_error` under paused clock and stays readable.
    {
        let mut config = tcp_test_config();
        config.servicer.engine_startup_timeout = Duration::from_millis(50);
        let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
        let handle = servicer.handle();
        let rt_slot = Arc::clone(&servicer.runtime);
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        wait_started(&server, &rt_slot).await;
        assert!(handle.last_error().is_none());
        let err = timeout(Duration::from_secs(1), async {
            loop {
                if let Some(msg) = handle.last_error() {
                    return msg;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("last_error populated");
        assert!(err.contains("connection failed"), "{err}");
        let _ = shutdown_tx.send(Duration::ZERO);
        server.await.expect("join").expect("clean stop");
        assert_eq!(
            handle
                .last_error()
                .expect("last_error must remain readable after shutdown"),
            err
        );
    }

    // Sub-case B: external `Arc<State>` released at 10ms wakes immediately (not at 500ms bound).
    {
        let servicer = VllmInProcessServicer::new(tcp_test_config(), None).expect("servicer");
        let rt_slot = Arc::clone(&servicer.runtime);
        let held = Arc::clone(&servicer.state);
        let weak = Arc::downgrade(&servicer.state);
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        wait_started(&server, &rt_slot).await;
        let started = Instant::now();
        let _ = shutdown_tx.send(Duration::ZERO);
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let dropper = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            drop(held);
        });
        server
            .await
            .expect("join")
            .expect("must wake when state drops");
        dropper.await.expect("dropper join");
        assert_eq!(started.elapsed(), Duration::from_millis(10));
        assert_eq!(weak.strong_count(), 0);
    }

    // Sub-case C: lingering `Arc<State>` past bound returns `StopTimeout`.
    {
        let servicer = VllmInProcessServicer::new(tcp_test_config(), None).expect("servicer");
        let rt_slot = Arc::clone(&servicer.runtime);
        let _held = Arc::clone(&servicer.state);
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        wait_started(&server, &rt_slot).await;
        let started = Instant::now();
        let _ = shutdown_tx.send(Duration::ZERO);
        let err = server.await.expect("join").expect_err("must time out");
        assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
        assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn ipc_data_path_ownership_replaces_stale_ignores_regular_and_times_out_retained_socket() {
    use std::os::unix::net::UnixListener;

    // Sub-case A: stale Unix sockets are replaced by connect_with_eos and removed at shutdown.
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let stale_in = format!("{}-in.sock", dir.path().join("engine").display());
        let stale_out = format!("{}-out.sock", dir.path().join("engine").display());
        let handshake_path = dir.path().join("handshake");
        drop(UnixListener::bind(&stale_in).expect("bind stale -in.sock"));
        drop(UnixListener::bind(&stale_out).expect("bind stale -out.sock"));
        assert!(own_ipc_data_path(&stale_in).is_some_and(|prior| prior.is_some()));
        assert!(own_ipc_data_path(&stale_out).is_some_and(|prior| prior.is_some()));
        assert!(own_ipc_data_path(&dir.path().display().to_string()).is_none());

        let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
        let handle = servicer.handle();
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        async {
            while !handshake_path.exists() {
                assert!(!server.is_finished(), "servicer exited before handshake");
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;
        assert!(handle.last_error().is_none());
        let _ = shutdown_tx.send(Duration::ZERO);
        server
            .bounded()
            .await
            .expect("join")
            .expect("clean stop after replacing stale sockets");
        assert!(!handshake_path.exists());
        assert!(!Path::new(&stale_in).exists());
        assert!(!Path::new(&stale_out).exists());
    }

    // Sub-case B: unowned pre-existing regular file fails connect and does not fail shutdown.
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let pre_existing_in = format!("{}-in.sock", dir.path().join("engine").display());
        std::fs::write(&pre_existing_in, b"unowned").expect("create pre-existing regular file");
        assert!(own_ipc_data_path(&pre_existing_in).is_none());
        assert!(own_ipc_data_path(&format!("{pre_existing_in}/child.sock")).is_none());

        let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
        let handle = servicer.handle();
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        let err = async {
            loop {
                if let Some(msg) = handle.last_error() {
                    return msg;
                }
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;
        assert!(err.contains("not a socket"), "{err}");
        let _ = shutdown_tx.send(Duration::ZERO);
        server
            .bounded()
            .await
            .expect("join")
            .expect("shutdown must succeed when unowned regular file stays");
        assert_eq!(
            std::fs::read(&pre_existing_in).expect("regular file untouched"),
            b"unowned"
        );
    }

    // Sub-case C: retaining a connected `ZmqEngineClient` keeps the servicer's own bound data
    // sockets alive past `HANDSHAKE_RELEASE_BOUND` without retaining `Arc<State>`.
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = test_config(dir.path());
        let handshake = config.servicer.handshake_address.clone();
        let retained_in = format!("{}-in.sock", dir.path().join("engine").display());
        let retained_out = format!("{}-out.sock", dir.path().join("engine").display());

        let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
        let handle = servicer.handle();
        let rt_slot = Arc::clone(&servicer.runtime);
        let weak = Arc::downgrade(&servicer.state);
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        wait_started(&server, &rt_slot).bounded().await;

        let _engine = connect_mock_engine(&handshake, &handle).await;
        let retained_client = weak
            .upgrade()
            .expect("state live")
            .shared
            .engine
            .client
            .get()
            .cloned()
            .expect("connected client");
        assert!(Path::new(&retained_in).exists());
        assert!(Path::new(&retained_out).exists());

        tokio::time::pause();
        let started = Instant::now();
        let _ = shutdown_tx.send(Duration::ZERO);
        let err = server.await.expect("join").expect_err("must time out");
        assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
        assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
        assert_eq!(weak.strong_count(), 0);

        tokio::time::resume();
        drop((retained_client, _engine));
        assert!(
            servicer::await_handshake_release(&retained_in, servicer::HANDSHAKE_RELEASE_BOUND)
                .await
        );
        assert!(
            servicer::await_handshake_release(&retained_out, servicer::HANDSHAKE_RELEASE_BOUND)
                .await
        );
    }
}

#[cfg(unix)]
#[tokio::test(start_paused = true)]
async fn immediate_stop_with_unreplaced_stale_ipc_sockets_returns_ok_without_timeout() {
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir().expect("tempdir");
    let missing = format!("{}-missing.sock", dir.path().join("engine").display());
    assert!(matches!(own_ipc_data_path(&missing), Some(None)));
    assert!(path_file_id(&missing).is_none());

    let handshake_path = dir.path().join("handshake");
    let handshake_str = handshake_path.display().to_string();
    let stale_in = format!("{}-in.sock", dir.path().join("engine").display());
    let stale_out = format!("{}-out.sock", dir.path().join("engine").display());
    drop(UnixListener::bind(&handshake_path).expect("bind stale handshake"));
    drop(UnixListener::bind(&stale_in).expect("bind stale -in.sock"));
    drop(UnixListener::bind(&stale_out).expect("bind stale -out.sock"));
    let prior_hs = path_file_id(&handshake_str);
    let prior_in = path_file_id(&stale_in);
    let prior_out = path_file_id(&stale_out);
    let pin_in = own_ipc_data_path(&stale_in)
        .expect("owned stale -in.sock")
        .expect("pinned stale -in.sock");
    assert!(prior_hs.is_some());
    assert!(prior_in.is_some());
    assert!(prior_out.is_some());
    assert_ne!(prior_in, prior_out);
    assert!(is_unchanged_prior(&stale_in, Some(&pin_in)));

    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let started = Instant::now();
    servicer
        .serve_with_incoming_shutdown(
            UnboundedReceiverStream::new(rx),
            std::future::ready(Duration::ZERO),
        )
        .await
        .expect("unreplaced stale sockets must not trigger StopTimeout");
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(path_file_id(&handshake_str), prior_hs);
    assert_eq!(path_file_id(&stale_in), prior_in);
    assert_eq!(path_file_id(&stale_out), prior_out);

    for _ in 0..16 {
        std::fs::remove_file(&stale_in).expect("unlink stale -in.sock");
        drop(UnixListener::bind(&stale_in).expect("immediately rebind -in.sock"));
        assert!(!is_unchanged_prior(&stale_in, Some(&pin_in)));
    }
    std::fs::remove_file(&stale_in).expect("remove rebound -in.sock");
    assert!(!is_unchanged_prior(&stale_in, Some(&pin_in)));
}

#[tokio::test(start_paused = true)]
async fn stopped_handle_ignores_mutations_and_does_not_consume_fresh_relay_while_state_lingers() {
    let servicer = VllmInProcessServicer::new(tcp_test_config(), None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let ext_state = Arc::clone(&servicer.state);
    let pre_relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused-pre-stop",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&pre_relay))
        .expect("pre-serve install")
        .is_none());
    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).await;
    assert!(ext_state.shared.kv_relay().is_some());

    let _ = shutdown_tx.send(Duration::ZERO);
    let err = server
        .await
        .expect("join")
        .expect_err("lingering state times out");
    assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
    assert!(matches!(
        *rt_slot.lock().expect("rt"),
        RuntimeState::Stopped
    ));
    assert!(ext_state.shared.kv_relay().is_none());
    assert!(matches!(
        ext_state.shared.kv_relay_state(),
        servicer::KvRelayState::Disabled
    ));
    assert!(pre_relay.load_for_test(None).is_none());

    handle.set_serving(true);
    assert!(!ext_state.shared.registry.is_accepting());
    handle.set_ready(true);
    assert_eq!(ext_state.shared.health_message("Health"), "Draining");

    let fresh = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&fresh))
        .expect("stopped handle install is a no-op")
        .is_none());
    assert!(!fresh.is_bound_or_revoked());
    assert!(handle.kv_relay().is_none());

    let probe = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    assert!(ext_state
        .shared
        .store_kv_relay(probe)
        .expect("store probe on lingering state")
        .is_none());
    assert!(handle.kv_relay().is_none());

    let replacement_servicer =
        VllmInProcessServicer::new(tcp_test_config(), None).expect("new servicer");
    let replacement_handle = replacement_servicer.handle();
    assert!(replacement_handle
        .install_kv_relay(Arc::clone(&fresh))
        .expect("fresh relay still installable on a new Shared")
        .is_none());
    assert!(Arc::ptr_eq(
        &replacement_handle.kv_relay().expect("installed on new"),
        &fresh
    ));
}

pub(super) fn simple_generate_req(id: &str) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(8),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    }
}

#[tokio::test]
async fn drain_hook_ends_open_generate_stream_with_unavailable_promptly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(VllmInProcessServicer::tcp_incoming(listener), async {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });

    let engine = connect_mock_engine(&handshake, &handle).await;

    let (mut engine_in, mut engine_out) = engine.split();
    let mut client = VllmEngineClient::new(connect_channel(addr).await);
    let mut rpc = client
        .generate(simple_generate_req("inproc-drain-1"))
        .bounded()
        .await
        .expect("start generate")
        .into_inner();
    let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add") else {
        panic!("expected Add request");
    };
    let req_id = added.request_id;
    engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: req_id.clone().into(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            ..Default::default()
        }))
        .bounded()
        .await
        .expect("send chunk");
    let first = rpc
        .message()
        .bounded()
        .await
        .expect("first chunk ok")
        .expect("first chunk");
    assert!(matches!(
        first.response,
        Some(vllm::generate_response::Response::Chunk(_))
    ));

    let _ = shutdown_tx.send(Duration::from_secs(5));
    let status = timeout(Duration::from_secs(2), rpc.message())
        .await
        .expect("drain hook must end stream promptly before 5s grace")
        .expect_err("open generate stream must receive Unavailable on shutdown");
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(status.message().contains("shutting down"), "{status}");

    drop((rpc, client));
    timeout(Duration::from_secs(2), server)
        .await
        .expect("server must finish promptly before 5s grace")
        .expect("join")
        .expect("clean stop");
    match engine_in.recv().bounded().await.expect("engine abort") {
        EngineInbound::Abort(ids) => assert_eq!(ids, vec![req_id]),
        other => panic!("expected EngineInbound::Abort, got {other:?}"),
    }
    drop((engine_in, engine_out));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn force_close_shutdown_flushes_engine_abort_for_open_generate_stream() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let ipc_base = dir.path().join("engine");
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let weak = Arc::downgrade(&servicer.state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(VllmInProcessServicer::tcp_incoming(listener), async {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });

    let engine = connect_mock_engine(&handshake, &handle).await;

    let (mut engine_in, mut engine_out) = engine.split();
    let mut client = VllmEngineClient::new(connect_channel(addr).await);
    let mut rpc = client
        .generate(simple_generate_req("inproc-force-abort-1"))
        .bounded()
        .await
        .expect("start generate")
        .into_inner();
    let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add") else {
        panic!("expected Add request");
    };
    let req_id = added.request_id;
    engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: req_id.clone().into(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            ..Default::default()
        }))
        .bounded()
        .await
        .expect("send chunk");
    let first = rpc
        .message()
        .bounded()
        .await
        .expect("first chunk ok")
        .expect("first chunk");
    assert!(matches!(
        first.response,
        Some(vllm::generate_response::Response::Chunk(_))
    ));

    // Zero drain grace force-closes the still-open Generate stream while engine_in stays live.
    let _ = shutdown_tx.send(Duration::ZERO);
    server
        .bounded()
        .await
        .expect("join")
        .expect("clean stop with abort flush");
    match engine_in.recv().bounded().await.expect("engine abort") {
        EngineInbound::Abort(ids) => assert_eq!(ids, vec![req_id]),
        other => panic!("expected EngineInbound::Abort, got {other:?}"),
    }
    assert_eq!(weak.strong_count(), 0);
    assert!(!dir.path().join("handshake").exists());
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());
    drop((rpc, client, engine_in, engine_out));
}

#[tokio::test]
async fn stream_dropped_during_state_wait_flushes_abort_before_shutdown_drops_client() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let ipc_base = dir.path().join("engine");
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let ext_state = Arc::clone(&servicer.state);
    let weak = Arc::downgrade(&servicer.state);
    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;

    let engine = connect_mock_engine(&handshake, &handle).await;

    let (mut engine_in, _engine_out) = engine.split();
    let before = weak.strong_count();
    let gen_stream = Box::pin(
        super::super::generate::generate(
            &ext_state,
            simple_generate_req("inproc-late-abort"),
            None,
        )
        .bounded(),
    )
    .await
    .expect("start generate");
    let stream_refs = weak.strong_count() - before;
    assert!(stream_refs > 0);
    drop(ext_state);
    let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add") else {
        panic!("expected Add request");
    };
    let req_id = added.request_id;

    let _ = shutdown_tx.send(Duration::ZERO);
    async {
        while weak.strong_count() > stream_refs {
            tokio::task::yield_now().await;
        }
        tokio::task::yield_now().await;
    }
    .bounded()
    .await;
    assert!(
        !server.is_finished(),
        "servicer must still await last State"
    );

    drop(gen_stream);
    server
        .bounded()
        .await
        .expect("join")
        .expect("clean stop after flushing late stream abort");
    assert_eq!(weak.strong_count(), 0);
    assert!(!dir.path().join("handshake").exists());
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());

    match timeout(Duration::from_secs(1), engine_in.recv()).await {
        Ok(Ok(EngineInbound::Abort(ids))) => assert_eq!(ids, vec![req_id]),
        other => panic!("expected EngineInbound::Abort flushed before Client::drop, got {other:?}"),
    }
    drop((engine_in, _engine_out));
}

#[tokio::test]
async fn idle_connected_paused_stop_advances_zero_virtual_time() {
    let config = tcp_test_config();
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);
    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;

    let _engine = connect_mock_engine(&handshake, &handle).await;

    tokio::time::pause();
    let started = Instant::now();
    let _ = shutdown_tx.send(Duration::ZERO);
    server.await.expect("join").expect("idle connected stop");
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(weak.strong_count(), 0);
    drop(_engine);
}

#[tokio::test]
async fn drain_grace_window_keeps_admission_closed_despite_handle_set_serving() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let ext_state = Arc::clone(&servicer.state);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(VllmInProcessServicer::tcp_incoming(listener), async {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });

    let engine = connect_mock_engine(&handshake, &handle).await;

    let (mut engine_in, mut engine_out) = engine.split();
    let mut client = VllmEngineClient::new(connect_channel(addr).await);
    let loads_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .bounded()
        .await
        .expect("open loads stream")
        .into_inner();
    let mut rpc = client
        .generate(simple_generate_req("inproc-drain-reopen-1"))
        .bounded()
        .await
        .expect("start generate")
        .into_inner();
    let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add") else {
        panic!("expected Add request");
    };
    engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: added.request_id.into(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            ..Default::default()
        }))
        .bounded()
        .await
        .expect("send chunk");
    let _ = rpc
        .message()
        .bounded()
        .await
        .expect("first chunk ok")
        .expect("first chunk");

    let _ = shutdown_tx.send(Duration::from_secs(5));
    async {
        while ext_state.shared.registry.is_accepting() {
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(!server.is_finished(), "must still be in drain grace window");
    assert!(matches!(
        *rt_slot.lock().expect("rt"),
        RuntimeState::Stopped
    ));

    handle.set_serving(true);
    handle.set_ready(true);
    assert!(!ext_state.shared.registry.is_accepting());
    assert!(!ext_state.shared.is_serving());
    assert_eq!(ext_state.shared.health_message("Health"), "Draining");
    let fresh = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&fresh))
        .expect("drain install is a no-op")
        .is_none());
    assert!(!fresh.is_bound_or_revoked());

    let rejected = super::super::generate::generate(
        &ext_state,
        simple_generate_req("inproc-drain-reopen-2"),
        None,
    )
    .await
    .err()
    .expect("new generate request must stay rejected during drain");
    assert_eq!(rejected.code(), tonic::Code::Unavailable);
    assert!(rejected.message().contains("draining"), "{rejected}");

    let status = timeout(Duration::from_secs(2), rpc.message())
        .await
        .expect("open generate stream must end promptly")
        .expect_err("open generate stream must receive Unavailable");
    assert_eq!(status.code(), tonic::Code::Unavailable);

    drop((ext_state, loads_stream, rpc, client, engine_in, engine_out));
    timeout(Duration::from_secs(2), server)
        .await
        .expect("server must finish promptly once streams drop")
        .expect("join")
        .expect("clean stop");
}

#[tokio::test]
async fn install_kv_relay_from_advanced_paused_runtime_uses_servicer_clock() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;

    let _engine = connect_mock_engine(&handshake, &handle).await;

    let unbound = format!("ipc://{}", dir.path().join("clock-unused.ipc").display());
    let mut relay_cfg = RelayConfig::for_publisher(&unbound, None, "kv", 1);
    relay_cfg.load_tick = Duration::from_millis(50);
    relay_cfg.heartbeat_interval = Duration::from_secs(1);
    relay_cfg.heartbeat_backoff = Duration::from_secs(5);
    let relay = KvEventRelay::new(relay_cfg);

    tokio::time::pause();
    let t0 = Instant::now();
    let handle_b = handle.clone();
    let relay_b = Arc::clone(&relay);
    let installed = std::thread::spawn(move || {
        let rt_b = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("second paused runtime");
        rt_b.block_on(async move {
            tokio::time::advance(Duration::from_secs(10)).await;
            handle_b.install_kv_relay(relay_b)
        })
    })
    .join()
    .expect("second runtime thread join")
    .expect("install from second paused runtime");
    assert!(installed.is_none());
    assert_eq!(t0.elapsed(), Duration::ZERO);
    assert!(relay.tasks_started_for_test());

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .expect("subscribe");
    let first = timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("first load heartbeat must arrive on servicer clock without 10s delay")
        .expect("heartbeat item")
        .expect("heartbeat ok");
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    let load = first.load.expect("heartbeat load record");
    assert!(load.load_only);
    assert_eq!(load.sample, 1);

    drop((stream, relay, _engine));
    tokio::time::resume();
    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_connect_task_still_closes_connections_and_returns_stop_timeout() {
    struct ReleaseOnDrop(Option<std_mpsc::Sender<()>>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let (entered_tx, entered_rx) = std_mpsc::channel::<()>();
    let (release_tx, release_rx) = std_mpsc::channel::<()>();
    let _release_guard = ReleaseOnDrop(Some(release_tx));

    let servicer = VllmInProcessServicer::new(config, None)
        .expect("servicer")
        .with_connect_hook_for_test(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        });
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);
    let signal = servicer.state.shared.engine.load_signal.clone();
    let (incoming_tx, incoming_rx) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;

    let (mut client_io, server_io) = tokio::io::duplex(4096);
    incoming_tx.send(Ok(server_io)).expect("send duplex");
    client_io
        .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00")
        .await
        .expect("write h2 preface");
    let mut settings = [0u8; 9];
    client_io
        .read_exact(&mut settings)
        .bounded()
        .await
        .expect("server h2 settings");

    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("handshake");
    tokio::task::spawn_blocking(move || entered_rx.recv_timeout(Duration::from_secs(10)))
        .await
        .expect("wait blocking hook")
        .expect("connect hook entered");

    let _ = shutdown_tx.send(Duration::ZERO);
    let mut tail = [0u8; 64];
    timeout(servicer::HANDSHAKE_RELEASE_BOUND / 2, async {
        loop {
            match client_io.read(&mut tail).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
    })
    .await
    .expect("CancelIo must close open connections before connect_task bound expires");
    assert!(!server.is_finished());

    let err = timeout(servicer::HANDSHAKE_RELEASE_BOUND * 4, server)
        .await
        .expect("stalled connect_task must bound shutdown instead of hanging")
        .expect("join")
        .expect_err("stalled connect_task must return StopTimeout");
    assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
    assert!(matches!(
        *rt_slot.lock().expect("rt"),
        RuntimeState::Stopped
    ));

    drop(_release_guard);
    drop((_engine, incoming_tx));
    async {
        while let (v, true) = (signal.version(), weak.strong_count() > 0) {
            signal.changed(v).await;
        }
    }
    .bounded()
    .await;
    assert_eq!(weak.strong_count(), 0);
}

#[tokio::test]
async fn panicking_connect_task_completes_cleanup_and_propagates_panic() {
    struct NotifyOnDrop(Option<oneshot::Sender<()>>);
    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let ipc_base = dir.path().join("engine");
    let (panicked_tx, panicked_rx) = oneshot::channel::<()>();

    let servicer = VllmInProcessServicer::new(config, None)
        .expect("servicer")
        .with_connect_hook_for_test(move || {
            let _notify = NotifyOnDrop(Some(panicked_tx));
            panic!("boom inside connect_task");
        });
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);
    let relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused",
        None,
        "kv",
        1,
    ));
    handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("install relay");

    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;

    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .bounded()
    .await
    .expect("handshake");
    panicked_rx.bounded().await.expect("connect_task panicked");
    let err = async {
        loop {
            if let Some(msg) = handle.last_error() {
                return msg;
            }
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(err.contains("panicked"), "{err}");
    assert_eq!(
        weak.upgrade()
            .expect("state live before shutdown")
            .shared
            .engine
            .error()
            .as_deref(),
        Some(err.as_str())
    );
    assert!(handle.engine_ready());
    assert!(relay.load_for_test(None).is_some());
    assert!(Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(Path::new(&format!("{}-out.sock", ipc_base.display())).exists());

    let _ = shutdown_tx.send(Duration::ZERO);
    let join_err = server
        .bounded()
        .await
        .expect_err("connect_task panic must propagate");
    assert!(join_err.is_panic());
    let payload = join_err.into_panic();
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("boom inside connect_task")
    );
    assert!(matches!(
        *rt_slot.lock().expect("rt"),
        RuntimeState::Stopped
    ));
    assert_eq!(weak.strong_count(), 0);
    assert_eq!(handle.last_error().as_deref(), Some(err.as_str()));
    assert!(handle.kv_relay().is_none());
    assert!(relay.load_for_test(None).is_none());
    assert!(!dir.path().join("handshake").exists());
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());
}
