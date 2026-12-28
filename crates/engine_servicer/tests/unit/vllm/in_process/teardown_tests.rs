use std::{
    io,
    path::Path,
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
        connect_channel, connect_mock_engine, connect_mock_rank, relay_for_ranks,
        simple_generate_req, test_config, wait_started,
    },
    *,
};
use crate::{
    kv_events::RelayConfig,
    testing::{handshake_address, Bounded},
};

#[cfg(unix)]
fn bound_id(path: &str) -> FileId {
    path_file_id(path)
        .expect("inspect socket path")
        .expect("a file at the socket path")
}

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
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = test_config(dir.path());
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
        let _engine = rt.block_on(async {
            let dir = tempfile::tempdir().expect("tempdir");
            let config = test_config(dir.path());
            let handshake = config.servicer.handshake_address.clone();
            let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
            let handle = servicer.handle();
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
            let engine = connect_mock_engine(&handshake, &handle).await;
            assert!(handle.engine_ready());
            drop(server);
            engine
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
    let replacement_id = bound_id(&handshake_str);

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
    assert_eq!(bound_id(&handshake_str), replacement_id);
    let _client_conn = UnixStream::connect(&handshake_path).expect("connect to replacement");
    let (_accepted, _) = replacement
        .accept()
        .expect("replacement listener still alive");
    drop((replacement, _engine));
}

#[tokio::test]
async fn cancelling_server_during_state_wait_flushes_abort_and_logs_detached_timeout() {
    {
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
        let before = weak.strong_count();
        let gen_stream = Box::pin(
            super::super::generate::generate(
                &ext_state,
                simple_generate_req("inproc-cancel-state-wait"),
                None,
            )
            .bounded(),
        )
        .await
        .expect("start generate");
        let stream_refs = weak.strong_count() - before;
        assert!(stream_refs > 0);
        drop(ext_state);
        let EngineInbound::Add(added) = engine_in.recv().bounded().await.expect("engine add")
        else {
            panic!("expected Add request");
        };
        let req_id = added.request_id;

        let (logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
        let _ = shutdown_tx.send(Duration::ZERO);
        async {
            while weak.strong_count() > stream_refs {
                tokio::task::yield_now().await;
            }
            tokio::task::yield_now().await;
        }
        .bounded()
        .await;
        tokio::time::pause();
        tokio::time::advance(Duration::from_millis(50)).await;
        assert!(
            !server.is_finished(),
            "server must be waiting in wait_state_drop"
        );
        server.abort();
        let _ = server.await;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(20)).await;
        tokio::task::yield_now().await;
        drop(gen_stream);

        tokio::time::resume();
        match timeout(Duration::from_secs(1), engine_in.recv()).await {
            Ok(Ok(EngineInbound::Abort(ids))) => assert_eq!(ids, vec![req_id]),
            other => panic!("expected EngineInbound::Abort after state-wait cancel, got {other:?}"),
        }
        assert_eq!(weak.strong_count(), 0);
        assert!(logs.lines_containing("state outlived").is_empty());
        drop(_sub);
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

    {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = test_config(dir.path());
        let handshake = config.servicer.handshake_address.clone();
        let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
        let handle = servicer.handle();
        let rt_slot = Arc::clone(&servicer.runtime);
        let _held_state = Arc::clone(&servicer.state);
        let weak = Arc::downgrade(&servicer.state);
        let (_tx, rx) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "aborted intentionally")]
        let server = tokio::spawn(async move {
            servicer
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx), async move {
                    shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        wait_started(&server, &rt_slot).bounded().await;
        let _engine = connect_mock_engine(&handshake, &handle).await;

        let (logs, _sub) = crate::testing::thread_logs(tracing::Level::WARN);
        let _ = shutdown_tx.send(Duration::ZERO);
        async {
            while weak.strong_count() > 1 {
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;
        tokio::time::pause();
        server.abort();
        let _ = server.await;
        tokio::task::yield_now().await;
        tokio::time::advance(servicer::HANDSHAKE_RELEASE_BOUND + Duration::from_millis(50)).await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        tokio::time::resume();
        assert!(!logs
            .lines_containing("in-process servicer state outlived cancelled shutdown")
            .is_empty());
        drop((_sub, _held_state, _engine));
    }
}

#[tokio::test]
async fn incoming_eof_with_live_health_watch_exits_within_grace_and_tears_down() {
    use tonic_health::pb::{
        health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
    let handshake = config.servicer.handshake_address.clone();
    let servicer = VllmInProcessServicer::new(config, None).expect("servicer");
    let handle = servicer.handle();
    let rt_slot = Arc::clone(&servicer.runtime);
    let weak = Arc::downgrade(&servicer.state);
    let (_reg, mut cancel_rx) = servicer
        .state
        .shared
        .registry
        .register("eof-watch-inflight")
        .expect("register request");
    let pre_relay = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused-eof-watch",
        None,
        "kv",
        1,
    ));
    assert!(handle
        .install_kv_relay(Arc::clone(&pre_relay))
        .expect("pre-serve install")
        .is_none());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (incoming_tx, incoming_rx) = mpsc::unbounded_channel::<io::Result<tokio::net::TcpStream>>();
    let (_shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server = tokio::spawn(async move {
        servicer
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(incoming_rx), async move {
                shutdown_rx.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    wait_started(&server, &rt_slot).bounded().await;
    let _engine = connect_mock_engine(&handshake, &handle).await;

    let accept_tx = incoming_tx.clone();
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let accept_once = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let _ = stream.set_nodelay(true);
        accept_tx.send(Ok(stream)).expect("send accepted conn");
    });
    let channel = connect_channel(addr).await;
    accept_once.bounded().await.expect("accept join");

    let mut health = HealthClient::new(channel);
    let mut watch_stream = health
        .watch(HealthCheckRequest {
            service: String::new(),
        })
        .bounded()
        .await
        .expect("open health watch")
        .into_inner();
    let first = watch_stream
        .message()
        .bounded()
        .await
        .expect("watch ok")
        .expect("first watch status");
    assert_eq!(first.status, ServingStatus::Serving as i32);

    drop(incoming_tx);
    timeout(Duration::from_secs(2), server)
        .await
        .expect("incoming EOF must not hang with live Health::Watch")
        .expect("join")
        .expect("clean stop on incoming EOF");

    assert_eq!(weak.strong_count(), 0);
    assert_eq!(
        cancel_rx.try_recv().expect("cancelled on incoming EOF"),
        crate::requests::CancelReason::Shutdown
    );
    assert!(handle.kv_relay().is_none());
    assert!(pre_relay.load_for_test(None).is_none());
    let mut ended = false;
    for _ in 0..4 {
        match watch_stream.message().bounded().await {
            Ok(Some(_)) => {}
            Ok(None) | Err(_) => {
                ended = true;
                break;
            }
        }
    }
    assert!(
        ended,
        "live Health::Watch stream must terminate on EOF shutdown"
    );
    drop((watch_stream, health, _engine));
}

#[tokio::test(start_paused = true)]
async fn incoming_eof_without_shutdown_stops_serving_cancels_requests_and_disables_relay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let servicer = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer");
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
    struct ForeignLoads;
    impl crate::kv_events::LoadSource for ForeignLoads {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            Some(common::EngineLoad {
                running_requests: 99,
                dp_rank_count: Some(1),
                ..Default::default()
            })
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let config_a = test_config(dir.path());
    let handshake_a = config_a.servicer.handshake_address.clone();
    let servicer_a = VllmInProcessServicer::new(config_a, None).expect("servicer A");
    let handle_a = servicer_a.handle();
    let rt_slot_a = Arc::clone(&servicer_a.runtime);
    let servicer_b = VllmInProcessServicer::new(test_config(dir.path()), None).expect("servicer B");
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
    relay.set_load_source(Arc::new(ForeignLoads));
    assert!(relay.load_for_test(None).is_none());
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

    let pre_set = KvEventRelay::new(RelayConfig::for_publisher(
        "ipc:///tmp/unused-pre-set",
        None,
        "kv",
        1,
    ));
    pre_set.set_load_source(Arc::new(ForeignLoads));
    assert_eq!(
        pre_set
            .load_for_test(None)
            .expect("foreign bound")
            .running_requests,
        99
    );
    assert!(matches!(
        handle_b.install_kv_relay(pre_set),
        Err(ServicerError::InvalidConfig(_))
    ));
    assert!(handle_b.kv_relay().is_none());

    let mut boot_cfg = test_config(dir.path());
    boot_cfg.model.kv_events_endpoint = format!("ipc://{}", dir.path().join("boot.ipc").display());
    let boot_servicer = VllmInProcessServicer::new(boot_cfg, None).expect("boot servicer");
    let boot_handle = boot_servicer.handle();
    let boot_relay = boot_handle.kv_relay().expect("boot relay");
    boot_relay.set_load_source(Arc::new(ForeignLoads));
    assert!(boot_relay.load_for_test(None).is_none());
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
    assert_eq!(
        relay
            .load_for_test(None)
            .expect("servicer load source")
            .running_requests,
        0
    );

    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
    assert!(relay.load_for_test(None).is_none());
    drop((_engine, servicer_b, boot_servicer));
}

#[tokio::test]
async fn handle_refuses_a_relay_that_omits_the_connected_rank() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = test_config(dir.path());
    config.model.kv_events_endpoint = format!("ipc://{}", dir.path().join("kv").display());
    let handshake = config.servicer.handshake_address.clone();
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
    wait_started(&server, &rt_slot).bounded().await;

    let early = relay_for_ranks(&[0]);
    assert!(handle
        .install_kv_relay(Arc::clone(&early))
        .expect("no rank is known before the handshake")
        .is_some());
    let _engine = connect_mock_rank(&handshake, &handle, 1).await;
    let reconciled = handle.kv_relay().expect("reconciled relay");
    assert!(!Arc::ptr_eq(&reconciled, &early));
    assert!(reconciled.covers(&[1]) && !reconciled.covers(&[0]));

    let omits = relay_for_ranks(&[0]);
    match handle.install_kv_relay(Arc::clone(&omits)) {
        Err(ServicerError::InvalidConfig(msg)) => assert!(msg.contains("omits"), "{msg}"),
        other => panic!("expected InvalidConfig, got ok={}", other.is_ok()),
    }
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("reconciled relay kept"),
        &reconciled
    ));
    assert!(reconciled.load_for_test(Some(1)).is_some());
    assert!(omits.claim(), "a refused relay stays unclaimed");

    let covering = relay_for_ranks(&[0, 1]);
    let previous = handle
        .install_kv_relay(Arc::clone(&covering))
        .expect("a relay with rank 1 installs")
        .expect("previous relay");
    assert!(Arc::ptr_eq(&previous, &reconciled));
    assert!(Arc::ptr_eq(
        &handle.kv_relay().expect("covering relay"),
        &covering
    ));
    assert!(covering.load_for_test(Some(1)).is_some());

    let _ = shutdown_tx.send(Duration::ZERO);
    server.bounded().await.expect("join").expect("clean stop");
}

#[tokio::test]
async fn idle_connected_paused_stop_ends_well_before_the_release_bound() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = test_config(dir.path());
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
    // A loaded host can spend a few 10 ms polls on the socket unlinks.
    let elapsed = started.elapsed();
    assert!(elapsed < Duration::from_millis(100), "{elapsed:?}");
    assert_eq!(weak.strong_count(), 0);
    drop(_engine);
}

#[cfg(unix)]
struct LockedDir<'a>(&'a Path);

#[cfg(unix)]
impl<'a> LockedDir<'a> {
    fn set_mode(&self, mode: u32) -> io::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(mode))
    }

    fn lock(path: &'a Path) -> Self {
        let locked = Self(path);
        locked.set_mode(0o000).expect("remove search permission");
        locked
    }
}

#[cfg(unix)]
impl Drop for LockedDir<'_> {
    fn drop(&mut self) {
        let _ = self.set_mode(0o700);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn sockets_in_an_unsearchable_dir_are_not_taken_for_released() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sockets = dir.path().join("sockets");
    std::fs::create_dir(&sockets).expect("socket dir");
    let config = test_config(&sockets);
    let handshake = config.servicer.handshake_address.clone();
    let in_path = sockets.join("engine-in.sock");
    let in_str = in_path.display().to_string();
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
    wait_started(&server, &rt_slot).bounded().await;
    let _engine = connect_mock_engine(&handshake, &handle).await;
    let exact = record_bound(&in_str).expect("bound -in.sock");
    assert!(matches!(exact, BoundRecord::Exact(_)));

    let locked = LockedDir::lock(&sockets);
    if std::fs::symlink_metadata(&in_path).is_ok() {
        return; // Root searches the directory whatever its mode.
    }
    let error = path_file_id(&in_str).expect_err("unsearchable dir");
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    assert!(is_same_bound(&in_str, &exact));
    let fallback = record_bound(&in_str).expect("an unidentified socket is still recorded");
    assert!(matches!(fallback, BoundRecord::Fallback));
    assert!(is_same_bound(&in_str, &fallback));

    tokio::time::pause();
    let started = Instant::now();
    let _ = shutdown_tx.send(Duration::ZERO);
    let err = server.await.expect("join").expect_err("must time out");
    assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
    assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
    tokio::time::resume();

    drop(locked);
    assert!(in_path.exists(), "the socket is still linked");
    assert!(is_same_bound(&in_str, &exact));
    assert!(is_same_bound(&in_str, &fallback));
    std::fs::remove_file(&in_path).expect("unlink -in.sock");
    assert!(!is_same_bound(&in_str, &exact));
    assert!(!is_same_bound(&in_str, &fallback));
    assert!(record_bound(&in_str).is_none());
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
        assert!(open_bound_file(&path_str).is_err());

        let live = UnixListener::bind(&path).expect("bind own handshake");
        let bound = record_bound(&path_str).expect("capture bound handshake");
        let captured = bound_id(&path_str);
        assert!(is_same_bound(&path_str, &bound));

        drop(live);
        std::fs::remove_file(&path).expect("unlink own handshake");
        assert!(!is_same_bound(&path_str, &bound));

        let replacement = UnixListener::bind(&path).expect("bind replacement");
        assert_ne!(bound_id(&path_str), captured);
        assert!(!is_same_bound(&path_str, &bound));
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

        drop(UnixListener::bind(&handshake_path).expect("bind leftover handshake"));
        let leftover = open_bound_file(&handshake_str).expect("pin leftover handshake");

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
                || path_file_id(&handshake_str)
                    .expect("inspect handshake path")
                    .is_none_or(|id| id == leftover.id)
            {
                assert!(!server.is_finished(), "servicer exited before bind");
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;
        drop(leftover);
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

#[cfg(unix)]
#[tokio::test]
async fn racing_servicers_on_free_handshake_address_loser_stops_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");
    let handshake = handshake_address(dir.path());
    let handshake_path = dir.path().join("handshake");

    let mut cfg_a = test_config(dir.path());
    cfg_a.servicer.ipc_base_url = format!("ipc://{}", dir.path().join("engine-a").display());
    cfg_a.servicer.handshake_address = handshake.clone();
    let mut cfg_b = test_config(dir.path());
    cfg_b.servicer.ipc_base_url = format!("ipc://{}", dir.path().join("engine-b").display());
    cfg_b.servicer.handshake_address = handshake.clone();

    let servicer_a = VllmInProcessServicer::new(cfg_a, None).expect("servicer A");
    let handle_a = servicer_a.handle();
    let servicer_b = VllmInProcessServicer::new(cfg_b, None).expect("servicer B");
    let handle_b = servicer_b.handle();

    let (_tx_a, rx_a) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_a, shutdown_rx_a) = oneshot::channel::<Duration>();
    let (_tx_b, rx_b) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
    let (shutdown_b, shutdown_rx_b) = oneshot::channel::<Duration>();

    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server_a = tokio::spawn(async move {
        servicer_a
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx_a), async move {
                shutdown_rx_a.await.unwrap_or(Duration::ZERO)
            })
            .await
    });
    #[expect(clippy::disallowed_methods, reason = "awaited below")]
    let server_b = tokio::spawn(async move {
        servicer_b
            .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx_b), async move {
                shutdown_rx_b.await.unwrap_or(Duration::ZERO)
            })
            .await
    });

    let a_lost = async {
        loop {
            if handshake_path.exists() {
                if handle_a.last_error().is_some() {
                    return true;
                }
                if handle_b.last_error().is_some() {
                    return false;
                }
            }
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;

    let (loser_shutdown, loser_server, winner_handle, winner_shutdown, winner_server) = if a_lost {
        (shutdown_a, server_a, handle_b, shutdown_b, server_b)
    } else {
        (shutdown_b, server_b, handle_a, shutdown_a, server_a)
    };
    assert!(winner_handle.last_error().is_none());

    let _ = loser_shutdown.send(Duration::ZERO);
    loser_server
        .bounded()
        .await
        .expect("loser join")
        .expect("loser must stop cleanly without waiting on winner's live handshake socket");
    assert!(handshake_path.exists());

    let _engine = connect_mock_engine(&handshake, &winner_handle).await;
    assert!(winner_handle.engine_ready());
    let _ = winner_shutdown.send(Duration::ZERO);
    winner_server
        .bounded()
        .await
        .expect("winner join")
        .expect("winner clean stop");
    drop(_engine);
}

#[cfg(unix)]
#[tokio::test]
async fn failed_connect_with_replacement_data_sockets_stops_cleanly() {
    use std::os::unix::net::{UnixListener, UnixStream};

    let dir = tempfile::tempdir().expect("tempdir");
    let mut config = test_config(dir.path());
    config.servicer.engine_startup_timeout = Duration::from_millis(30);
    let in_path = format!("{}-in.sock", dir.path().join("engine").display());
    let out_path = format!("{}-out.sock", dir.path().join("engine").display());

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
    wait_started(&server, &rt_slot).bounded().await;

    async {
        while handle.last_error().is_none() {
            tokio::task::yield_now().await;
        }
    }
    .bounded()
    .await;
    assert!(servicer::await_handshake_release(&in_path, servicer::HANDSHAKE_RELEASE_BOUND).await);
    assert!(servicer::await_handshake_release(&out_path, servicer::HANDSHAKE_RELEASE_BOUND).await);

    let repl_in = UnixListener::bind(&in_path).expect("bind replacement -in.sock");
    let repl_out = UnixListener::bind(&out_path).expect("bind replacement -out.sock");
    repl_in.set_nonblocking(true).expect("nonblocking in");
    repl_out.set_nonblocking(true).expect("nonblocking out");

    let _ = shutdown_tx.send(Duration::ZERO);
    server
        .bounded()
        .await
        .expect("join")
        .expect("clean stop must ignore replacement data sockets after failed connect");

    let _c_in = UnixStream::connect(&in_path).expect("connect replacement -in.sock");
    let _ = repl_in.accept().expect("replacement -in.sock alive");
    let _c_out = UnixStream::connect(&out_path).expect("connect replacement -out.sock");
    let _ = repl_out.accept().expect("replacement -out.sock alive");
    drop((repl_in, repl_out));
}

#[cfg(unix)]
#[tokio::test]
async fn racing_loser_stopped_before_connect_finishes_does_not_hit_stop_timeout() {
    use std::os::unix::net::{UnixListener, UnixStream};

    {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = test_config(dir.path());
        config.servicer.ipc_base_url =
            format!("ipc://{}", dir.path().join("engine-loser").display());
        let handshake_path = dir.path().join("handshake");
        let handshake_str = handshake_path.display().to_string();
        let loser_in = dir.path().join("engine-loser-in.sock");
        let loser_out = dir.path().join("engine-loser-out.sock");

        let servicer = VllmInProcessServicer::new(config, None).expect("loser servicer");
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
        let winner = UnixListener::bind(&handshake_path).expect("winner binds handshake");
        winner
            .set_nonblocking(true)
            .expect("nonblocking winner listener");
        let winner_id = bound_id(&handshake_str);

        tokio::task::yield_now().await;
        assert!(handle.last_error().is_none());
        assert!(!server.is_finished());

        let _ = shutdown_tx.send(Duration::ZERO);
        server
            .bounded()
            .await
            .expect("loser join")
            .expect("loser stopped before connect finishes must not hit StopTimeout");

        assert_eq!(weak.strong_count(), 0);
        assert!(!loser_in.exists());
        assert!(!loser_out.exists());
        assert_eq!(bound_id(&handshake_str), winner_id);
        let _conn = UnixStream::connect(&handshake_path).expect("connect to winner");
        let (_accepted, _) = winner.accept().expect("winner listener still alive");
        drop(winner);
    }

    {
        let dir = tempfile::tempdir().expect("tempdir");
        let handshake = handshake_address(dir.path());
        let handshake_path = dir.path().join("handshake");
        let loser_in = dir.path().join("engine-loser-in.sock");
        let loser_out = dir.path().join("engine-loser-out.sock");

        let mut winner_cfg = test_config(dir.path());
        winner_cfg.servicer.ipc_base_url =
            format!("ipc://{}", dir.path().join("engine-winner").display());
        winner_cfg.servicer.handshake_address = handshake.clone();
        let winner = VllmInProcessServicer::new(winner_cfg, None).expect("winner servicer");
        let winner_handle = winner.handle();
        let winner_rt = Arc::clone(&winner.runtime);
        let (_tx_w, rx_w) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (winner_shutdown, winner_shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let winner_server = tokio::spawn(async move {
            winner
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx_w), async move {
                    winner_shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        async {
            while !matches!(*winner_rt.lock().expect("rt"), RuntimeState::Serving(_))
                || !handshake_path.exists()
            {
                assert!(!winner_server.is_finished(), "winner exited before bind");
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;

        let mut loser_cfg = test_config(dir.path());
        loser_cfg.servicer.ipc_base_url =
            format!("ipc://{}", dir.path().join("engine-loser").display());
        loser_cfg.servicer.handshake_address = handshake.clone();
        let loser = VllmInProcessServicer::new(loser_cfg, None).expect("loser servicer");
        let loser_handle = loser.handle();
        let (_tx_l, rx_l) = mpsc::unbounded_channel::<io::Result<tokio::io::DuplexStream>>();
        let (loser_shutdown, loser_shutdown_rx) = oneshot::channel::<Duration>();
        #[expect(clippy::disallowed_methods, reason = "awaited below")]
        let loser_server = tokio::spawn(async move {
            loser
                .serve_with_incoming_shutdown(UnboundedReceiverStream::new(rx_l), async move {
                    loser_shutdown_rx.await.unwrap_or(Duration::ZERO)
                })
                .await
        });
        async {
            while !loser_in.exists() && loser_handle.last_error().is_none() {
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;

        let _ = loser_shutdown.send(Duration::ZERO);
        loser_server
            .bounded()
            .await
            .expect("loser join")
            .expect("loser stopped against live winner must return Ok");
        assert!(!loser_in.exists());
        assert!(!loser_out.exists());
        assert!(handshake_path.exists());

        let _engine = connect_mock_engine(&handshake, &winner_handle).await;
        assert!(winner_handle.engine_ready());
        let _ = winner_shutdown.send(Duration::ZERO);
        winner_server
            .bounded()
            .await
            .expect("winner join")
            .expect("winner clean stop");
        drop(_engine);
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn failed_connect_still_awaits_own_bound_sockets_until_unlinked() {
    #[derive(Clone, Copy)]
    enum Mode {
        StuckIn,
        StuckHandshake,
        AsyncUnlink,
    }

    for mode in [Mode::StuckIn, Mode::StuckHandshake, Mode::AsyncUnlink] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = test_config(dir.path());
        config.servicer.engine_startup_timeout = Duration::from_secs(5);
        let handshake_path = dir.path().join("handshake");
        let handshake_str = handshake_path.display().to_string();
        let in_path = dir.path().join("engine-in.sock");
        let in_str = in_path.display().to_string();
        let out_path = dir.path().join("engine-out.sock");
        let out_str = out_path.display().to_string();
        let saved_in = dir.path().join("in-saved");
        let saved_hs = dir.path().join("hs-saved");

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
                || !in_path.exists()
                || !out_path.exists()
            {
                assert!(!server.is_finished(), "servicer exited before bind");
                tokio::task::yield_now().await;
            }
        }
        .bounded()
        .await;
        assert!(handle.last_error().is_none());

        std::fs::hard_link(&in_path, &saved_in).expect("pin own -in.sock inode");
        std::fs::hard_link(&handshake_path, &saved_hs).expect("pin own handshake inode");

        tokio::time::pause();
        let err = timeout(Duration::from_secs(10), async {
            loop {
                if let Some(msg) = handle.last_error() {
                    return msg;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        })
        .await
        .expect("connect should record startup error within 10s");
        assert!(err.contains("connection failed"), "{err}");
        tokio::time::resume();

        assert!(
            servicer::await_handshake_release(&in_str, servicer::HANDSHAKE_RELEASE_BOUND).await
        );
        assert!(
            servicer::await_handshake_release(&out_str, servicer::HANDSHAKE_RELEASE_BOUND).await
        );
        assert!(
            servicer::await_handshake_release(&handshake_str, servicer::HANDSHAKE_RELEASE_BOUND)
                .await
        );

        match mode {
            Mode::StuckIn => {
                std::fs::hard_link(&saved_in, &in_path).expect("restore own -in.sock inode");
                tokio::time::pause();
                let started = Instant::now();
                let _ = shutdown_tx.send(Duration::ZERO);
                let err = server
                    .await
                    .expect("join")
                    .expect_err("stuck own -in.sock after failed connect must cause StopTimeout");
                assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
                assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
                tokio::time::resume();
                let _ = std::fs::remove_file(&in_path);
            }
            Mode::StuckHandshake => {
                std::fs::hard_link(&saved_hs, &handshake_path)
                    .expect("restore own handshake inode");
                tokio::time::pause();
                let started = Instant::now();
                let _ = shutdown_tx.send(Duration::ZERO);
                let err = server
                    .await
                    .expect("join")
                    .expect_err("stuck own handshake after failed connect must cause StopTimeout");
                assert!(matches!(err, ServicerError::StopTimeout), "{err:?}");
                assert!(started.elapsed() >= servicer::HANDSHAKE_RELEASE_BOUND);
                tokio::time::resume();
                let _ = std::fs::remove_file(&handshake_path);
            }
            Mode::AsyncUnlink => {
                std::fs::hard_link(&saved_in, &in_path).expect("restore own -in.sock inode");
                std::fs::hard_link(&saved_hs, &handshake_path)
                    .expect("restore own handshake inode");
                let unlink_in = in_path.clone();
                let unlink_hs = handshake_path.clone();
                #[expect(clippy::disallowed_methods, reason = "awaited below")]
                let remover = tokio::spawn(async move {
                    for _ in 0..4 {
                        tokio::task::yield_now().await;
                    }
                    std::fs::remove_file(&unlink_in).expect("async unlink own -in.sock");
                    std::fs::remove_file(&unlink_hs).expect("async unlink own handshake");
                });
                let _ = shutdown_tx.send(Duration::ZERO);
                server
                    .bounded()
                    .await
                    .expect("join")
                    .expect("clean stop once own bound inodes unlink after failed connect");
                assert!(!in_path.exists());
                assert!(!handshake_path.exists());
                remover.bounded().await.expect("remover join");
            }
        }
        let _ = std::fs::remove_file(&saved_in);
        let _ = std::fs::remove_file(&saved_hs);
    }
}

#[tokio::test(start_paused = true)]
async fn immediate_stop_with_unreplaced_stale_ipc_sockets_returns_ok_without_timeout() {
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir().expect("tempdir");
    let missing = format!("{}-missing.sock", dir.path().join("engine").display());
    assert!(open_bound_file(&missing).is_err());
    assert!(record_bound(&missing).is_none());
    assert!(path_file_id(&missing).expect("missing path").is_none());

    let handshake_path = dir.path().join("handshake");
    let handshake_str = handshake_path.display().to_string();
    let stale_in = format!("{}-in.sock", dir.path().join("engine").display());
    let stale_out = format!("{}-out.sock", dir.path().join("engine").display());
    drop(UnixListener::bind(&handshake_path).expect("bind stale handshake"));
    drop(UnixListener::bind(&stale_in).expect("bind stale -in.sock"));
    drop(UnixListener::bind(&stale_out).expect("bind stale -out.sock"));
    let current_id = |path: &str| path_file_id(path).expect("inspect socket path");
    let prior_hs = current_id(&handshake_str);
    let prior_in = current_id(&stale_in);
    let prior_out = current_id(&stale_out);
    let pin_in = record_bound(&stale_in).expect("pinned stale -in.sock");
    assert!(prior_hs.is_some());
    assert!(prior_in.is_some());
    assert!(prior_out.is_some());
    assert_ne!(prior_in, prior_out);
    assert!(is_same_bound(&stale_in, &pin_in));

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
    assert_eq!(current_id(&handshake_str), prior_hs);
    assert_eq!(current_id(&stale_in), prior_in);
    assert_eq!(current_id(&stale_out), prior_out);

    for _ in 0..16 {
        std::fs::remove_file(&stale_in).expect("unlink stale -in.sock");
        drop(UnixListener::bind(&stale_in).expect("immediately rebind -in.sock"));
        assert!(!is_same_bound(&stale_in, &pin_in));
    }
    std::fs::remove_file(&stale_in).expect("remove rebound -in.sock");
    assert!(!is_same_bound(&stale_in, &pin_in));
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
