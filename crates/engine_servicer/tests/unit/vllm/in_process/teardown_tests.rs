use std::{
    io,
    sync::{mpsc as std_mpsc, Arc},
    time::Duration,
};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, EngineInbound},
    protocol::vllm::output::{EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs},
    EngineId,
};
use futures::StreamExt;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient},
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot},
    time::{timeout, Instant},
};
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::{
    tests::{
        connect_channel, connect_mock_engine, simple_generate_req, tcp_test_config, test_config,
        wait_started,
    },
    *,
};
use crate::{
    kv_events::RelayConfig,
    testing::{handshake_address, Bounded},
};

fn connect_helper() -> (
    engine_zmq_adapter::ZmqEngineClient,
    oneshot::Sender<()>,
    std::thread::JoinHandle<()>,
) {
    let (tx, rx) = std_mpsc::channel();
    let (done_tx, done_rx) = oneshot::channel::<()>();
    let thread = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("helper rt");
        rt.block_on(async move {
            let dir = tempfile::tempdir().expect("helper tempdir");
            let ipc = format!("ipc://{}", dir.path().join("live").display());
            let hs = handshake_address(dir.path());
            let (client, engine) = tokio::join!(
                engine_zmq_adapter::connect_with_eos(
                    &ipc,
                    "org/inproc-unit".to_string(),
                    openai_protocol::worker::RuntimeType::Vllm,
                    engine_zmq_adapter::Handshake::TcpOrIpc(&hs),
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
                    &hs,
                    EngineId::from_engine_index(0),
                    default_ready_response(),
                ),
            );
            let _engine = engine.expect("helper engine");
            tx.send(client.expect("helper client"))
                .expect("send client");
            let _ = done_rx.await;
        });
    });
    (rx.recv().expect("recv helper client"), done_tx, thread)
}

#[tokio::test(start_paused = true)]
async fn pre_serve_relay_binds_serving_paused_clock_for_exact_first_heartbeat() {
    let (live_client, done_tx, helper) = connect_helper();
    let mut config = tcp_test_config();
    config.servicer.engine_startup_timeout = Duration::from_secs(60);
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let _ = servicer.state.shared.engine.client.set(live_client);

    let load_tick = Duration::from_millis(50);
    let mut relay_cfg = RelayConfig::for_publisher("ipc:///tmp/unused-pre", None, "kv", 1);
    relay_cfg.load_tick = load_tick;
    relay_cfg.heartbeat_interval = Duration::from_secs(1);
    relay_cfg.heartbeat_backoff = Duration::from_secs(5);
    let relay = KvEventRelay::new(relay_cfg);

    let h2 = handle.clone();
    let r2 = Arc::clone(&relay);
    assert!(std::thread::spawn(move || {
        let rt_b = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("advanced rt");
        rt_b.block_on(async move {
            tokio::time::advance(Duration::from_secs(10)).await;
            h2.install_kv_relay(r2)
        })
    })
    .join()
    .expect("join")
    .expect("pre-serve install")
    .is_none());
    assert!(relay.load_for_test(None).is_none());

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
    assert!(relay.load_for_test(None).is_some());

    let t_sub = Instant::now();
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .expect("subscribe");
    let first = timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("first heartbeat must arrive at exact load_tick without 10s offset")
        .expect("heartbeat item")
        .expect("heartbeat ok");
    assert_eq!(t_sub.elapsed(), load_tick);
    let load = first.load.expect("load record");
    assert!(load.load_only && load.sample == 1);

    drop((stream, relay));
    tokio::time::resume();
    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
    let _ = done_tx.send(());
    helper.join().expect("helper join");
}

#[tokio::test(start_paused = true)]
async fn boot_relay_binds_serving_paused_clock_for_exact_first_heartbeat() {
    let (live_client, done_tx, helper) = connect_helper();
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = test_config(dir.path());
    config.servicer.engine_startup_timeout = Duration::from_secs(60);
    config.model.kv_events_endpoint = format!("ipc://{}", dir.path().join("boot-kv.ipc").display());
    let servicer = std::thread::spawn(move || {
        let rt_b = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("advanced rt");
        rt_b.block_on(async move {
            tokio::time::advance(Duration::from_secs(10)).await;
            VllmInProcessServicer::new(config, None)
        })
    })
    .join()
    .expect("join")
    .expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let _ = servicer.state.shared.engine.client.set(live_client);
    let boot_relay = handle.kv_relay().expect("boot relay configured");
    assert!(boot_relay.load_for_test(None).is_none());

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
    assert!(boot_relay.load_for_test(None).is_some());

    let t_sub = Instant::now();
    let mut stream = boot_relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .expect("subscribe");
    let first = timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("boot relay heartbeat must arrive at exact DEFAULT_LOAD_TICK")
        .expect("heartbeat item")
        .expect("heartbeat ok");
    assert_eq!(t_sub.elapsed(), crate::kv_events::DEFAULT_LOAD_TICK);
    let load = first.load.expect("load record");
    assert!(load.load_only && load.sample == 1);

    drop((stream, boot_relay));
    tokio::time::resume();
    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
    let _ = done_tx.send(());
    helper.join().expect("helper join");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aborting_serving_future_flushes_engine_abort_for_open_generate_stream() {
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = test_config(dir.path());
        let handshake = config.servicer.handshake_address.clone();
        let ipc_base = dir.path().join("engine");
        let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
        let handle = servicer.handle();
        let weak = Arc::downgrade(&servicer.state);
        let signal = servicer.state.shared.engine.load_signal.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (_shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "aborted intentionally")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(
                    VllmInProcessServicer::tcp_incoming(listener),
                    async { shutdown_rx.await.unwrap_or(Duration::ZERO) },
                )
                .await
        });

        let engine = connect_mock_engine(&handshake, &handle).await;
        let (mut engine_in, mut engine_out) = engine.split();
        let mut client = VllmEngineClient::new(connect_channel(addr).await);
        let mut rpc = client
            .generate(simple_generate_req("inproc-cancel-abort-1"))
            .bounded()
            .await
            .expect("start generate")
            .into_inner();
        let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add")
        else {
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

        server.abort();
        let _ = server.await;
        match timeout(Duration::from_secs(2), engine_in.recv()).await {
            Ok(Ok(EngineInbound::Abort(ids))) => assert_eq!(ids, vec![req_id]),
            other => panic!("expected EngineInbound::Abort after server.abort(), got {other:?}"),
        }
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
                &format!("{}-in.sock", ipc_base.display()),
                servicer::HANDSHAKE_RELEASE_BOUND,
            )
            .await
        );
        assert!(
            servicer::await_handshake_release(
                &format!("{}-out.sock", ipc_base.display()),
                servicer::HANDSHAKE_RELEASE_BOUND,
            )
            .await
        );
        drop((rpc, client, engine_in, engine_out));
    }

    tokio::task::spawn_blocking(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("temp rt");
        rt.block_on(async {
            let servicer = VllmInProcessServicer::new(tcp_test_config(), None).expect("servicer");
            let rt_slot = Arc::clone(&servicer.runtime);
            let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
            let (_shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
            #[expect(clippy::disallowed_methods, reason = "dropped with runtime")]
            let server = tokio::spawn(async move {
                servicer
                    .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                        shutdown_rx.await.unwrap_or(Duration::ZERO)
                    })
                    .await
            });
            wait_started(&server, &rt_slot).await;
            drop(server);
        });
        drop(rt);
    })
    .bounded()
    .await
    .expect("runtime shutdown must not panic");
}

#[tokio::test]
async fn stream_dropped_after_server_abort_waits_for_state_and_flushes_abort() {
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
    let (_shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "aborted intentionally")]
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
    let gen_stream = Box::pin(
        super::super::generate::generate(
            &ext_state,
            simple_generate_req("inproc-cancel-late-abort"),
            None,
        )
        .bounded(),
    )
    .await
    .expect("start generate");
    drop(ext_state);
    let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add") else {
        panic!("expected Add request");
    };
    let req_id = added.request_id;

    tokio::time::pause();
    server.abort();
    let _ = server.await;
    tokio::time::advance(Duration::from_millis(10)).await;
    tokio::time::advance(Duration::from_millis(10)).await;
    tokio::task::yield_now().await;
    drop(gen_stream);

    tokio::time::resume();
    match timeout(Duration::from_secs(1), engine_in.recv()).await {
        Ok(Ok(EngineInbound::Abort(ids))) => assert_eq!(ids, vec![req_id]),
        other => panic!("expected EngineInbound::Abort for late drop, got {other:?}"),
    }
    assert_eq!(weak.strong_count(), 0);
    assert!(
        servicer::await_handshake_release(
            &format!("{}-in.sock", ipc_base.display()),
            servicer::HANDSHAKE_RELEASE_BOUND,
        )
        .await
    );
    assert!(
        servicer::await_handshake_release(
            &format!("{}-out.sock", ipc_base.display()),
            servicer::HANDSHAKE_RELEASE_BOUND,
        )
        .await
    );
    drop((engine_in, _engine_out));
}

#[cfg(unix)]
#[tokio::test]
async fn reused_handshake_address_after_handshake_does_not_cause_stop_timeout() {
    use std::{
        os::unix::net::{UnixListener, UnixStream},
        path::Path,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let handshake_path = dir.path().join("handshake");
    let handshake_str = handshake_path.display().to_string();
    let ipc_base = dir.path().join("engine");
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
    assert!(
        servicer::await_handshake_release(&handshake_str, servicer::HANDSHAKE_RELEASE_BOUND).await
    );
    let replacement = UnixListener::bind(&handshake_path).expect("bind replacement listener");
    replacement
        .set_nonblocking(true)
        .expect("nonblocking replacement");
    let replacement_id = path_file_id(&handshake_str).expect("replacement id");

    let _ = shutdown_tx.send(Duration::ZERO);
    server
        .bounded()
        .await
        .expect("join")
        .expect("clean stop must ignore post-handshake replacement at handshake_address");

    assert_eq!(weak.strong_count(), 0);
    assert!(!Path::new(&format!("{}-in.sock", ipc_base.display())).exists());
    assert!(!Path::new(&format!("{}-out.sock", ipc_base.display())).exists());
    assert!(handshake_path.exists());
    assert_eq!(path_file_id(&handshake_str), Some(replacement_id));
    let _client_conn = UnixStream::connect(&handshake_path).expect("connect to replacement");
    let (_accepted, _) = replacement
        .accept()
        .expect("replacement listener still alive");
    drop((replacement, _engine));
}

#[tokio::test]
async fn tcp_none_reported_fallback_preserves_pre_installed_handle_relay() {
    let mut config = tcp_test_config();
    config.model.kv_events_endpoint = "tcp://127.0.0.1:5557".to_string();
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused-tcp-fallback",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&relay))
        .expect("install handle relay")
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
    wait_started(&server, &rt_slot).bounded().await;

    let _engine = connect_mock_engine(&handshake, &handle).await;
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("handle relay preserved"),
        &relay
    ));
    assert!(relay.load_for_test(None).is_some());

    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
    drop(_engine);
}

#[tokio::test(start_paused = true)]
async fn incoming_eof_without_shutdown_stops_serving_cancels_requests_and_disables_relay() {
    let servicer = VllmInProcessServicer::new(tcp_test_config(), None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let ext_state = Arc::clone(&servicer.state);
    let (_reg, mut cancel_rx) = ext_state
        .shared
        .registry
        .register("eof-inflight")
        .expect("register active request");
    let pre_relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused-eof",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&pre_relay))
        .expect("pre-serve install")
        .is_none());

    let (incoming_tx, incoming_rx) =
        mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (_shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).await;
    assert!(ext_state.shared.registry.is_accepting());
    assert!(ext_state.shared.kv_relay().is_some());

    drop(incoming_tx);
    let err = server
        .await
        .expect("join")
        .expect_err("lingering state times out after incoming EOF");
    assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
    assert!(!ext_state.shared.registry.is_accepting());
    assert_eq!(ext_state.shared.health_message("ok"), "Draining");
    assert_eq!(
        cancel_rx.try_recv().expect("cancelled on incoming EOF"),
        crate::requests::CancelReason::Shutdown
    );
    assert!(ext_state.shared.kv_relay().is_none());
    assert!(matches!(
        ext_state.shared.kv_relay_state(),
        servicer::KvRelayState::Disabled
    ));
    assert!(pre_relay.load_for_test(None).is_none());
}

#[tokio::test]
async fn idle_install_kv_relay_claims_relay_against_reinstall_and_second_servicer() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config_a = tcp_test_config();
    let handshake_a = config_a.servicer.handshake_address.clone();
    let servicer_a = VllmInProcessServicer::new(config_a, None).expect("servicer A");
    let handle_a = servicer_a.handle();
    let rt_slot_a = Arc::clone(&servicer_a.runtime);
    let servicer_b = VllmInProcessServicer::new(tcp_test_config(), None).expect("servicer B");
    let handle_b = servicer_b.handle();

    let relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused-idle-claim",
        None,
        "kv",
        1,
    ));
    assert!(handle_a
        .install_kv_relay(Arc::clone(&relay))
        .expect("initial idle install")
        .is_none());
    assert!(matches!(
        handle_a.install_kv_relay(Arc::clone(&relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &handle_a.kv_relay().expect("active relay preserved"),
        &relay
    ));
    assert!(!relay.is_bound_or_revoked());
    assert!(matches!(
        handle_b.install_kv_relay(Arc::clone(&relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(handle_b.kv_relay().is_none());

    let mut boot_cfg = test_config(dir.path());
    boot_cfg.model.kv_events_endpoint = format!("ipc://{}", dir.path().join("boot.ipc").display());
    let boot_servicer = VllmInProcessServicer::new(boot_cfg, None).expect("boot servicer");
    let boot_handle = boot_servicer.handle();
    let boot_relay = boot_handle.kv_relay().expect("boot relay");
    assert!(matches!(
        boot_handle.install_kv_relay(Arc::clone(&boot_relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(matches!(
        handle_b.install_kv_relay(Arc::clone(&boot_relay)),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(Arc::ptr_eq(
        &boot_handle.kv_relay().expect("boot relay preserved"),
        &boot_relay
    ));

    let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(async move {
        servicer_a
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot_a).bounded().await;
    assert!(relay.is_bound_or_revoked());
    let _engine = connect_mock_engine(&handshake_a, &handle_a).await;
    assert!(relay.load_for_test(None).is_some());

    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
    drop((_engine, servicer_b, boot_servicer));
}

#[cfg(unix)]
#[tokio::test]
async fn stale_data_socket_rebound_on_connect_still_triggers_stop_timeout_if_retained() {
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir().expect("tempdir");
    let stale_in = format!("{}-in.sock", dir.path().join("engine").display());
    let stale_out = format!("{}-out.sock", dir.path().join("engine").display());
    drop(UnixListener::bind(&stale_in).expect("bind stale -in.sock"));
    drop(UnixListener::bind(&stale_out).expect("bind stale -out.sock"));

    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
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

    tokio::time::pause();
    let started = Instant::now();
    let _ = shutdown_tx.send(Duration::ZERO);
    let err = server.await.expect("join").expect_err("must time out");
    assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
    assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
    tokio::time::resume();

    drop((retained_client, _engine));
    assert!(servicer::await_handshake_release(&stale_in, servicer::HANDSHAKE_RELEASE_BOUND).await);
    assert!(servicer::await_handshake_release(&stale_out, servicer::HANDSHAKE_RELEASE_BOUND).await);
}

#[cfg(unix)]
#[tokio::test]
async fn handshake_watch_and_post_handshake_own_socket_release() {
    use std::os::unix::net::UnixListener;

    {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("watch-hs");
        let path_str = path.display().to_string();
        drop(UnixListener::bind(&path).expect("bind stale prior"));
        let watch = HandshakeWatch {
            path: path_str.clone(),
            prior: capture_prior(&path_str),
            bound: Mutex::new(None),
        };
        watch.observe();
        assert!(watch.bound.lock().expect("bound").is_none());

        std::fs::remove_file(&path).expect("unlink stale prior");
        let live = UnixListener::bind(&path).expect("bind own handshake");
        watch.observe();
        let captured = path_file_id(&path_str).expect("own file id");
        assert!(is_unchanged_prior(
            &path_str,
            watch.bound.lock().expect("bound").as_ref()
        ));

        drop(live);
        std::fs::remove_file(&path).expect("unlink own handshake");
        watch.observe();
        assert!(watch.bound.lock().expect("bound").is_some());
        assert!(!is_unchanged_prior(
            &path_str,
            watch.bound.lock().expect("bound").as_ref()
        ));

        let replacement = UnixListener::bind(&path).expect("bind replacement");
        watch.observe();
        assert_ne!(path_file_id(&path_str), Some(captured));
        assert!(!is_unchanged_prior(
            &path_str,
            watch.bound.lock().expect("bound").as_ref()
        ));
        drop(replacement);
    }

    #[cfg(target_os = "linux")]
    for keep_stuck in [true, false] {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = test_config(dir.path());
        let handshake = config.servicer.handshake_address.clone();
        let handshake_path = dir.path().join("handshake");
        let handshake_str = handshake_path.display().to_string();
        let saved_path = dir.path().join("handshake-saved");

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
        async {
            while !matches!(*rt_slot.lock().expect("rt"), RuntimeState::Serving(_))
                || !handshake_path.exists()
            {
                assert!(!server.is_finished(), "servicer exited before bind");
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;
        std::fs::hard_link(&handshake_path, &saved_path).expect("pin own handshake inode");

        let _engine = connect_mock_engine(&handshake, &handle).await;
        assert!(
            servicer::await_handshake_release(&handshake_str, servicer::HANDSHAKE_RELEASE_BOUND)
                .await
        );
        std::fs::hard_link(&saved_path, &handshake_path).expect("restore own handshake inode");

        if keep_stuck {
            tokio::time::pause();
            let started = Instant::now();
            let _ = shutdown_tx.send(Duration::ZERO);
            let err = server
                .await
                .expect("join")
                .expect_err("stuck own handshake socket must cause StopTimeout");
            assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
            assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
            tokio::time::resume();
            let _ = std::fs::remove_file(&handshake_path);
        } else {
            let unlink_path = handshake_path.clone();
            #[expect(clippy::disallowed_methods, reason = "awaited below")]
            let remover = tokio::spawn(async move {
                for _ in 0..4 {
                    tokio::task::yield_now().await;
                }
                std::fs::remove_file(&unlink_path).expect("async unlink own handshake");
            });
            let _ = shutdown_tx.send(Duration::ZERO);
            server
                .bounded()
                .await
                .expect("join")
                .expect("clean stop once own handshake socket unlinks");
            assert!(!handshake_path.exists());
            remover.bounded().await.expect("remover join");
        }
        let _ = std::fs::remove_file(&saved_path);
        drop(_engine);
    }
}
