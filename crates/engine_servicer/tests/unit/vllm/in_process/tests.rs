use std::{
    collections::BTreeSet,
    io,
    path::Path,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, EngineInbound},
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

fn test_config(dir: &Path) -> VllmServicerConfig {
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

fn tcp_test_config() -> VllmServicerConfig {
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

async fn connect_channel(addr: std::net::SocketAddr) -> Channel {
    Channel::from_shared(format!("http://{addr}"))
        .expect("channel uri")
        .connect()
        .bounded()
        .await
        .expect("connect channel")
}

async fn wait_started(server: &JoinHandle<Result<(), ServicerError>>, rt_slot: &RuntimeSlot) {
    while rt_slot.lock().expect("rt").is_none() {
        assert!(!server.is_finished(), "servicer exited before starting");
        tokio::task::yield_now().await;
    }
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

    assert!(conn_rx.try_recv().is_err());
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

    assert!(rt_slot.lock().expect("rt lock").is_none());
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
    let config = test_config(dir.path());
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
        while rt_slot.lock().expect("rt").is_none() || !handshake_path.exists() {
            assert!(!server.is_finished(), "servicer exited before handshake");
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;

    server.abort();
    let _ = server.await;

    assert!(rt_slot.lock().expect("rt").is_none());
    assert!(!ext_state.shared.registry.is_accepting());
    assert_eq!(
        cancel_rx.try_recv().expect("cancelled"),
        CancelReason::Shutdown
    );
    assert!(ext_state.shared.kv_relay().is_none());
    assert!(relay.is_bound_or_revoked());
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

    drop((_reg, ext_state));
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

#[tokio::test(start_paused = true)]
async fn paused_clock_last_error_state_release_and_stop_timeout() {
    // Sub-case A: handshake timeout records `last_error` under paused clock.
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

    // Sub-case D: persistent owned IPC path returns `StopTimeout`.
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
        let rt_slot = Arc::clone(&servicer.runtime);
        let persistent_out = format!("{}-out.sock", dir.path().join("engine").display());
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
        std::fs::write(&persistent_out, b"stuck").expect("create persistent ipc file");
        let _ = shutdown_tx.send(Duration::ZERO);
        let err = server.await.expect("join").expect_err("must time out");
        assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
    }
}
