use std::sync::mpsc;

use super::*;
use crate::{metrics::Identity, record_error};

fn shared() -> Shared {
    let metrics = ServicerMetrics::new(
        &Identity {
            model: "m".to_string(),
            wire: "test",
            ranks: 1,
            max_model_len: 8,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
        },
        false,
    )
    .expect("metrics without a listener");
    Shared::new(None, metrics, None, None)
}

#[test]
fn the_handshake_readers_fall_back_to_the_launcher_before_the_engine_is_up() {
    let shared = shared();
    assert!(shared.ready().is_none());
    assert_eq!(shared.kv_capacity_tokens(), 0);
    assert_eq!(shared.running_window(64), 64);
    assert_eq!(shared.running_window(0), 0);
    assert_eq!(shared.engine_version("0.5.1", "wire-"), "0.5.1");
    assert_eq!(shared.engine_version("", "wire-"), "unknown");
    assert_eq!(shared.rank_count(4), 4);
    assert_eq!(shared.rank_count(0), 1);
    assert_eq!(shared.rank_count(-2), 1);
}

#[tokio::test]
async fn the_stop_waits_only_for_a_handshake_endpoint_of_its_own() {
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("handshake");
    let address = format!("ipc://{}", path.display());
    assert_eq!(
        own_handshake_endpoint(&address).await,
        Some(path.display().to_string())
    );

    std::fs::write(&path, b"").expect("an earlier process's file");
    assert_eq!(own_handshake_endpoint(&address).await, None);
    assert_eq!(own_handshake_endpoint("tcp://127.0.0.1:5555").await, None);

    std::fs::remove_file(&path).expect("the file goes");
    let listener = UnixListener::bind(&path).expect("a listener");
    assert_eq!(
        own_handshake_endpoint(&address).await,
        None,
        "a socket a listener answers at is a live process's"
    );
    drop(listener);
    // The bind sequence sweeps a leftover on Linux alone.
    let swept = cfg!(target_os = "linux").then(|| path.display().to_string());
    assert_eq!(
        own_handshake_endpoint(&address).await,
        swept,
        "a leftover socket reads as free where the bind sequence sweeps it"
    );
}

#[test]
fn the_two_switches_differ_in_admission() {
    let shared = shared();
    assert!(shared.registry.is_accepting());
    assert!(!shared.is_serving(), "no engine link yet");
    assert_eq!(shared.health_message("healthy"), "Engine is starting");
    assert_eq!(shared.snapshot().state, Some(ServicerState::Starting));

    shared.set_ready(false);
    assert!(
        shared.registry.is_accepting(),
        "readiness held: a hold is not a drain"
    );
    assert_eq!(shared.health_message("healthy"), "Warming up");
    let refused = shared
        .registry
        .register("chatcmpl-1")
        .err()
        .expect("a foreign request is refused while readiness is held");
    assert_eq!(refused.message(), "servicer is warming up");
    let (own, _cancel) = shared
        .registry
        .register("smg-warmup-1")
        .expect("the warm-up's own request is admitted");
    drop(own);

    shared.set_serving(false);
    assert!(!shared.registry.is_accepting(), "a drain closes admission");
    assert_eq!(shared.health_message("healthy"), "Draining");
    assert_eq!(shared.snapshot().state, Some(ServicerState::Draining));

    shared.set_serving(true);
    assert!(shared.registry.is_accepting());
    assert_eq!(shared.health_message("healthy"), "Engine is starting");
    assert_eq!(
        shared
            .registry
            .register("chatcmpl-2")
            .err()
            .expect("lifting the drain does not lift the readiness hold")
            .message(),
        "servicer is warming up"
    );

    shared.set_ready(true);
    let (foreign, _cancel) = shared
        .registry
        .register("chatcmpl-2")
        .expect("the release admits every request again");
    drop(foreign);
}

#[test]
fn the_engine_error_reads_the_link() {
    let shared = shared();
    assert!(!shared.engine_ready());
    let status = shared.engine().err().expect("no client yet");
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(status.message(), "engine is still connecting");

    shared.engine.fail("refused".to_string());
    let status = shared.engine().err().expect("still no client");
    assert_eq!(status.message(), "engine connection failed: refused");
    assert_eq!(
        shared
            .serving_engine()
            .err()
            .expect("no serving client")
            .message(),
        "engine connection failed: refused"
    );
    assert_eq!(
        shared
            .loads_engine()
            .err()
            .expect("no loads client")
            .message(),
        "engine connection failed: refused"
    );
    assert_eq!(shared.health_message("healthy"), "Engine connection failed");
    assert_eq!(shared.snapshot().state, Some(ServicerState::EngineDown));
}

struct TestState(Shared);

impl WireState for TestState {
    fn shared(&self) -> &Shared {
        &self.0
    }
}

impl RankLoads for TestState {
    fn rank_load_with_status(
        &self,
        _dp_rank: Option<i32>,
    ) -> Option<(
        smg_grpc_client::common_proto::EngineLoad,
        crate::load_report::Sample,
    )> {
        None
    }

    fn engine_link(&self) -> &EngineLink {
        &self.0.engine
    }

    fn rank_count(&self) -> usize {
        1
    }
}

#[test]
fn the_start_hands_the_connect_the_configurations_inputs_once_bound() {
    let state = Arc::new(TestState(shared()));
    let mut config = ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "tcp://127.0.0.1:1");
    config.engine_count = 3;
    config.engine_startup_timeout = Duration::from_secs(7);
    config.engine_startup_ceiling = None;
    config.engine_silence_timeout = Duration::from_secs(11);
    config.engine_prefill_tokens_per_sec = 500;
    let (seen_tx, seen_rx) = mpsc::channel();
    let server = Server::start(
        "smg-test-servicer",
        config,
        "test.Service",
        "Test",
        &state,
        Routes::default(),
        move |inputs| async move {
            record_error(&inputs.last_error, "the test's connect failed".to_string());
            let _ = seen_tx.send((
                inputs.ipc_base_url,
                inputs.handshake_address,
                inputs.engine_count,
                inputs.startup_timeout,
                inputs.startup_ceiling,
                inputs.silence.window,
                inputs.silence.prefill_tokens_per_sec,
                std::thread::current().name().map(str::to_string),
            ));
        },
    )
    .expect("the server starts");
    let (ipc, handshake, engines, timeout, ceiling, window, rate, thread) = seen_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the connect ran");
    assert_eq!(ipc, "ipc:///tmp/engine");
    assert_eq!(handshake, "tcp://127.0.0.1:1");
    assert_eq!(engines, 3);
    assert_eq!(timeout, Duration::from_secs(7));
    assert_eq!(ceiling, None);
    assert_eq!(window, Duration::from_secs(11));
    assert_eq!(rate, 500);
    assert_eq!(
        thread.as_deref(),
        Some("smg-servicer-rt"),
        "the server runtime"
    );
    assert!(server.running());
    assert_eq!(
        server
            .last_error()
            .expect("the slot is readable")
            .as_deref(),
        Some("the test's connect failed")
    );
    server
        .stop(&state.0, Duration::from_secs(5))
        .expect("the server stops");
}

#[test]
fn store_kv_relay_replaces_previous_and_rejects_already_bound_relay() {
    struct StubLoadSource;
    impl LoadSource for StubLoadSource {
        fn load(&self, _dp_rank: Option<i32>) -> Option<smg_grpc_client::common_proto::EngineLoad> {
            None
        }
    }

    let state = shared();
    let cfg = || crate::kv_events::RelayConfig::for_publisher("ipc:///tmp/unused", None, "kv", 1);
    let first = KvEventRelay::new(cfg());
    let second = KvEventRelay::new(cfg());
    assert!(state
        .store_kv_relay(Arc::clone(&first))
        .expect("store first")
        .is_none());
    assert!(Arc::ptr_eq(&state.kv_relay().expect("first"), &first));
    let replaced = state
        .store_kv_relay(Arc::clone(&second))
        .expect("store second")
        .expect("replaced first");
    assert!(Arc::ptr_eq(&replaced, &first));
    assert!(Arc::ptr_eq(&state.kv_relay().expect("second"), &second));

    let bound_shared = shared();
    bound_shared.set_kv_load_source(Arc::new(StubLoadSource));
    let third = KvEventRelay::new(cfg());
    assert!(bound_shared
        .store_kv_relay(Arc::clone(&third))
        .expect("store unbound relay")
        .is_none());
    assert!(Arc::ptr_eq(
        &bound_shared.kv_relay().expect("third"),
        &third
    ));
    assert!(matches!(
        bound_shared.store_kv_relay(Arc::clone(&third)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &bound_shared.kv_relay().expect("unchanged"),
        &third
    ));

    let other_shared = shared();
    other_shared.set_kv_load_source(Arc::new(StubLoadSource));
    assert!(matches!(
        other_shared.store_kv_relay(Arc::clone(&third)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(other_shared.kv_relay().is_none());
}

#[tokio::test]
async fn tcp_incoming_sets_nodelay_on_accepted_connections() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let mut incoming = std::pin::pin!(tcp_incoming(listener));
    let (client, accepted) = tokio::join!(tokio::net::TcpStream::connect(addr), incoming.next());
    let _client = client.expect("connect");
    let stream = accepted
        .expect("stream yielded")
        .expect("accepted connection");
    assert!(stream.nodelay().expect("read TCP_NODELAY"));
}

#[tokio::test]
async fn grpc_server_builder_advertises_16_mib_stream_window() {
    use smg_grpc_client::h2;
    use tokio::sync::{mpsc, oneshot};
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tonic::codegen::http;

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    incoming_tx
        .send(Ok::<_, std::io::Error>(server_io))
        .expect("send io");
    let health = HealthReporter::new(&[""], Arc::new(|| true));
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let server = tokio::spawn(
        grpc_server_builder()
            .add_service(HealthServer::new(health))
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                let _ = shutdown_rx.await;
            }),
    );

    let (send, conn) = h2::client::Builder::new()
        .max_send_buffer_size(16_777_216)
        .handshake::<_, bytes::Bytes>(client_io)
        .await
        .expect("h2 handshake");
    #[expect(clippy::disallowed_methods, reason = "aborted on client drop")]
    let driver = tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut ready = send.clone().ready().await.expect("h2 ready");
    let probe = http::Request::builder()
        .method(http::Method::POST)
        .uri("http://inproc.test/probe")
        .header("content-type", "application/grpc")
        .body(())
        .expect("probe request");
    let (resp, _) = ready.send_request(probe, true).expect("send probe");
    let _ = resp.await.expect("probe response");

    let mut ready = send.clone().ready().await.expect("h2 ready");
    let check = http::Request::builder()
        .method(http::Method::POST)
        .uri("http://inproc.test/grpc.health.v1.Health/Check")
        .header("content-type", "application/grpc")
        .body(())
        .expect("window request");
    let (resp, mut body) = ready.send_request(check, false).expect("send check");
    body.reserve_capacity(16_777_216);
    let granted = std::future::poll_fn(|cx| body.poll_capacity(cx))
        .await
        .expect("stream open")
        .expect("capacity");
    assert_eq!(granted, 16_777_216);

    drop(resp);
    drop(body);
    drop(send);
    driver.abort();
    let _ = driver.await;
    drop(incoming_tx);
    let _ = shutdown_tx.send(());
    server.await.expect("server join").expect("clean exit");
}

#[tokio::test(start_paused = true)]
async fn await_handshake_release_waits_for_endpoint_removal_up_to_bound() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("handshake");
    let path_str = path.display().to_string();
    std::fs::write(&path, b"").expect("create endpoint file");

    let remove_path = path.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited at the end of the test")]
    let remover = tokio::spawn(async move {
        tokio::task::yield_now().await;
        std::fs::remove_file(&remove_path).expect("remove endpoint file");
    });
    let started = tokio::time::Instant::now();
    await_handshake_release(&path_str, HANDSHAKE_RELEASE_BOUND).await;
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert!(std::fs::metadata(&path).is_err());
    remover.await.expect("remover join");

    std::fs::write(&path, b"").expect("recreate persistent file");
    let started = tokio::time::Instant::now();
    await_handshake_release(&path_str, Duration::from_millis(20)).await;
    assert!(started.elapsed() >= Duration::from_millis(20));
    assert!(std::fs::metadata(&path).is_ok());
}
