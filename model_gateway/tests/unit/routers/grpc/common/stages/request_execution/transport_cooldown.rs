use std::time::Duration;

use axum::http::StatusCode;
use smg_worker::{
    identity::basic::ConnectionMode,
    test_support::{no_health_check, RefusedAddress},
};

use super::*;
use crate::routers::grpc::{
    backend_client::BasicWorkerBuilder,
    client::GrpcClient,
    common::stages::acquire_clients,
    testing::{peer_ending, PeerEnd},
};

/// A connected client whose worker died before its next call.
async fn client_of_a_dead_worker() -> ClientSelection {
    let address = RefusedAddress::reserve();
    let listener = address.listen();
    let url = format!("http://{}", address.addr());
    let (client, accepted) = tokio::join!(GrpcClient::connect(&url, "vllm"), listener.accept());
    drop((accepted.expect("a connection"), listener));
    ClientSelection::Single {
        client: BackendClient::Grpc(client.expect("a client")),
    }
}

fn sole_worker(url: &str, runtime: RuntimeType) -> (Arc<dyn Worker>, WorkerSelection) {
    let builder = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(runtime)
        .health_config(no_health_check());
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    let workers = WorkerSelection::Single {
        worker: Arc::clone(&worker).into(),
    };
    (worker, workers)
}

#[tokio::test]
async fn a_failed_dial_takes_its_worker_out_and_a_refusal_leaves_it_in() {
    use smg_worker::runtime::StallReason;

    let nobody = RefusedAddress::reserve();
    let url = format!("grpc://{}", nobody.addr());
    // A failed dial (503) starts cooldown; a runtime with no client (500) stays in even with a
    // pending transport failure from another rank's load poll.
    for (runtime, expected_status, cools_down) in [
        (RuntimeType::Vllm, StatusCode::SERVICE_UNAVAILABLE, true),
        (
            RuntimeType::Generic,
            StatusCode::INTERNAL_SERVER_ERROR,
            false,
        ),
    ] {
        let (worker, workers) = sole_worker(&url, runtime);
        let state = worker.runtime_state().expect("a basic worker's runtime");
        state.note_transport_failure();
        assert!(state.transport_failure_pending(), "{runtime}");
        let refusal = acquire_clients(&workers, "m", false).await.err();
        let refusal = refusal.expect("nobody answers the connect");
        assert_eq!(refusal.status(), expected_status, "{runtime}");
        let code = &refusal.headers()[error::HEADER_X_SMG_ERROR_CODE];
        assert_eq!(code, "get_backend_client_failed", "{runtime}");
        let expected_stall = cools_down.then_some(StallReason::Unreachable);
        assert_eq!(state.stall_reason(), expected_stall, "{runtime}");
        assert_eq!(worker.is_available(), !cools_down, "{runtime}");
    }
}

#[tokio::test]
async fn an_embedding_batch_takes_its_worker_out_before_its_last_answer() {
    let url = peer_ending(PeerEnd::Dies).await;
    let client = GrpcClient::connect(&url, "vllm").await.expect("a client");
    let mut clients = ClientSelection::Single {
        client: BackendClient::Grpc(client),
    };
    let (worker, workers) = sole_worker("grpc://engine:1", RuntimeType::Vllm);
    let ledger = AttemptLedger::default();
    // The call past the window starts behind a failed one, and nobody answers its connection.
    let requests = (0..=MAX_IN_FLIGHT_EMBED_CALLS)
        .map(|_| ProtoEmbedRequest::Vllm(Box::default()))
        .collect();
    let batch = execute_embed(requests, &mut clients, &workers, &ledger);
    let out = async {
        while worker.is_available() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::select! {
        _ = batch => panic!("a call of the batch waits for its answer"),
        left = tokio::time::timeout(Duration::from_secs(5), out) => {
            left.expect("a call failed, and the worker stays in the rotation");
        }
    }
}

#[tokio::test]
async fn a_call_that_cannot_reach_its_worker_takes_the_worker_out() {
    for embeds in [false, true] {
        let (worker, workers) = sole_worker("grpc://engine:1", RuntimeType::Vllm);
        let ledger = AttemptLedger::default();
        let mut clients = client_of_a_dead_worker().await;
        let sent = if embeds {
            let request = ProtoEmbedRequest::Vllm(Box::default());
            execute_embed(vec![request], &mut clients, &workers, &ledger).await
        } else {
            execute_single(
                ProtoGenerateRequest::Vllm(Box::default()),
                &mut clients,
                &workers,
                workers.take_count(),
                &ledger,
                Instant::now(),
                &CacheSessionHeaders::new(None),
            )
            .await
        };
        assert!(sent.is_err(), "embeds {embeds}");
        assert!(!worker.is_available(), "embeds {embeds}");
    }
}

async fn wait_dp_cooled(w: &Arc<dyn Worker>) {
    use smg_worker::runtime::WorkerReadinessObserver;
    use tokio::sync::Notify;

    #[derive(Debug)]
    struct ReadyWake(Arc<Notify>);
    impl WorkerReadinessObserver for ReadyWake {
        fn on_readiness_changed(&self) {
            self.0.notify_one();
        }
    }

    let wake = Arc::new(Notify::new());
    let n = wake.notified();
    tokio::pin!(n);
    n.as_mut().enable();
    let _obs = w
        .runtime_state()
        .unwrap()
        .register_readiness_observer(Arc::new(ReadyWake(Arc::clone(&wake))));
    tokio::time::timeout(Duration::from_secs(2), async {
        while w.is_available() {
            n.as_mut().await;
            n.set(wake.notified());
            n.as_mut().enable();
        }
    })
    .await
    .expect("sibling rank cooled via worker manager");
}

#[tokio::test]
async fn a_failed_call_on_one_dp_rank_cools_every_matching_rank_and_skips_rekeyed_or_other_engines()
{
    use smg_worker::{
        health::manager::{WorkerManager, WorkerManagerConfig},
        model_card::ModelCard,
        runtime::StallReason,
        settings::UnhealthyRemovalScope,
    };

    use crate::routers::common::snapshot::WorkerRegistry;

    for embeds in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let mut manager = WorkerManager::start(
            Arc::clone(&registry),
            WorkerManagerConfig {
                default_check_interval_secs: 600,
                remove_unhealthy: UnhealthyRemovalScope::Disabled,
            },
            None,
        );
        let build = |url: &str, rank: usize, key: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .dp_config(rank, 3)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .model(ModelCard::new("m"))
                    .api_key(key)
                    .connect_signal_tx(registry.connect_signal_sender())
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let r0 = build("grpc://dp-engine:30000", 0, "key-1");
        let r1 = build("grpc://dp-engine:30000", 1, "key-1");
        let r2_rekeyed = build("grpc://dp-engine:30000", 2, "key-2");
        let other = build("grpc://other-engine:30000", 1, "key-1");
        for w in [&r0, &r1, &r2_rekeyed, &other] {
            registry.register(Arc::clone(w)).expect("register");
        }
        let workers = WorkerSelection::Single {
            worker: Arc::clone(&r0).into(),
        };
        let ledger = AttemptLedger::default();
        let mut clients = client_of_a_dead_worker().await;
        let sent = if embeds {
            execute_embed(
                vec![ProtoEmbedRequest::Vllm(Box::default())],
                &mut clients,
                &workers,
                &ledger,
            )
            .await
        } else {
            execute_single(
                ProtoGenerateRequest::Vllm(Box::default()),
                &mut clients,
                &workers,
                workers.take_count(),
                &ledger,
                Instant::now(),
                &CacheSessionHeaders::new(None),
            )
            .await
        };
        assert!(sent.is_err(), "embeds {embeds}");
        assert!(!r0.is_available(), "embeds {embeds}: failing rank cools");
        wait_dp_cooled(&r1).await;
        assert_eq!(r1.stall_reason(), Some(StallReason::Unreachable));
        assert!(r2_rekeyed.is_available(), "embeds {embeds}: rekeyed stays");
        assert!(other.is_available(), "embeds {embeds}: other engine stays");
        manager.shutdown().await;
    }
}

#[tokio::test]
async fn a_keep_alive_timeout_cools_one_dp_rank_and_a_following_refused_redial_cools_siblings() {
    use smg_grpc_client::keep_alive_timeout_status;
    use smg_worker::{
        health::manager::{WorkerManager, WorkerManagerConfig},
        model_card::ModelCard,
        runtime::StallReason,
        settings::UnhealthyRemovalScope,
    };

    use crate::routers::common::snapshot::WorkerRegistry;

    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = WorkerManager::start(
        Arc::clone(&registry),
        WorkerManagerConfig {
            default_check_interval_secs: 600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    let build = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://ka-dp:30000")
                .dp_config(rank, 3)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("m"))
                .connect_signal_tx(registry.connect_signal_sender())
                .health_config(no_health_check())
                .build(),
        )
    };
    let r0 = build(0);
    let r1 = build(1);
    registry.batch_membership(2, || {
        registry.register(Arc::clone(&r0)).expect("register r0");
        registry.register(Arc::clone(&r1)).expect("register r1");
    });

    // 1. Keep-alive timeout is channel-local: cools only r0, leaving r1 in rotation.
    cool_down_if_disconnected(Some(&r0), &keep_alive_timeout_status());
    assert!(!r0.is_available(), "keep-alive timeout cools its own rank");
    tokio::task::yield_now().await;
    assert!(
        r1.is_available(),
        "keep-alive timeout leaves sibling rank in rotation"
    );

    // 2. A refused redial on already-cooling r0 must still wake WorkerManager and cool r1.
    let workers = WorkerSelection::Single {
        worker: Arc::clone(&r0).into(),
    };
    let mut clients = client_of_a_dead_worker().await;
    let res = execute_single(
        ProtoGenerateRequest::Vllm(Box::default()),
        &mut clients,
        &workers,
        workers.take_count(),
        &AttemptLedger::default(),
        Instant::now(),
        &CacheSessionHeaders::new(None),
    )
    .await;
    assert!(res.is_err());
    wait_dp_cooled(&r1).await;
    assert_eq!(r1.stall_reason(), Some(StallReason::Unreachable));
    manager.shutdown().await;
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; mock engine task is aborted before exit"
)]
async fn live_mock_client(
    wire: mock_worker::config::SchedulerWire,
    runtime: &str,
) -> (BackendClient, tokio::task::JoinHandle<()>) {
    use mock_worker::{config::Config as MockConfig, grpc::serve_with_listener, overrides};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock worker");
    let port = listener.local_addr().expect("addr").port();
    let config = Arc::new(MockConfig {
        admin_port: None,
        host: "127.0.0.1".to_owned(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: wire,
        zmq_handshake: None,
        zmq_count: 0,
        zmq_start_index: 0,
        model_id: "m".to_owned(),
        tokenizer_path: "m".to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: 2,
        realistic: false,
        ..MockConfig::default()
    });
    overrides::fresh_for_port(port);
    let task = tokio::spawn(serve_with_listener(config, listener));
    let url = format!("http://127.0.0.1:{port}");
    let client = GrpcClient::connect(&url, runtime).await.expect("connect");
    (BackendClient::Grpc(client), task)
}

async fn dead_client_of(runtime: &str) -> BackendClient {
    let address = RefusedAddress::reserve();
    let listener = address.listen();
    let url = format!("http://{}", address.addr());
    let (client, accepted) = tokio::join!(GrpcClient::connect(&url, runtime), listener.accept());
    drop((accepted.expect("a connection"), listener));
    BackendClient::Grpc(client.expect("a client"))
}

#[tokio::test]
async fn a_dead_pd_side_leaves_rotation_while_its_partner_stays() {
    use mock_worker::config::SchedulerWire;
    use smg_worker::{
        identity::basic::{WorkerLoadGuard, WorkerType},
        model_card::ModelCard,
        runtime::StallReason,
    };

    use crate::routers::common::snapshot::WorkerRegistry;

    for (name, runtime, rt_str, wire, connector) in [
        (
            "parallel sglang",
            RuntimeType::Sglang,
            "sglang",
            SchedulerWire::Sglang,
            None,
        ),
        (
            "sequential vllm",
            RuntimeType::Vllm,
            "vllm",
            SchedulerWire::Vllm,
            Some("NixlConnector"),
        ),
    ] {
        for kill_prefill in [true, false] {
            let build = |url: &str, wt: WorkerType| -> Arc<dyn Worker> {
                let mut b = BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .worker_type(wt)
                    .runtime_type(runtime)
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check());
                if let Some(c) = connector {
                    b = b.kv_connector(c);
                }
                Arc::new(b.build())
            };
            let prefill = build("grpc://p:30001", WorkerType::Prefill);
            let decode = build("grpc://d:30002", WorkerType::Decode);
            let registry = WorkerRegistry::new();
            registry.register(Arc::clone(&prefill)).expect("reg p");
            registry.register(Arc::clone(&decode)).expect("reg d");

            let (live_client, live_task) = live_mock_client(wire, rt_str).await;
            let dead_client = dead_client_of(rt_str).await;
            let (prefill_client, decode_client) = if kill_prefill {
                (dead_client, live_client)
            } else {
                (live_client, dead_client)
            };
            let mut clients = ClientSelection::Disaggregated {
                prefill: prefill_client,
                decode: decode_client,
            };
            let workers = WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill: Arc::clone(&prefill),
                decode: Arc::clone(&decode).into(),
                runtime_type: runtime,
            };
            let request = match runtime {
                RuntimeType::Sglang => ProtoGenerateRequest::Sglang(Box::default()),
                _ => ProtoGenerateRequest::Vllm(Box::default()),
            };
            let ledger = AttemptLedger::default();
            let prefill_guard = PrefillLoadGuard::Unbounded {
                _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
            };
            let result = execute_pd_dispatch(
                request,
                &mut clients,
                &workers,
                "m",
                SubRequestLoad(prefill_guard, CountAtSend::default(), Instant::now()),
                &ledger,
                None,
                None,
                None,
                None,
                false,
                &registry,
            )
            .await;
            live_task.abort();
            assert!(result.is_err(), "{name} kill_prefill={kill_prefill}");
            let (dead, partner) = if kill_prefill {
                (&prefill, &decode)
            } else {
                (&decode, &prefill)
            };
            assert!(
                !dead.is_available(),
                "{name} kill_prefill={kill_prefill}: dead side must cool down"
            );
            assert_eq!(
                dead.stall_reason(),
                Some(StallReason::Unreachable),
                "{name} kill_prefill={kill_prefill}"
            );
            assert!(
                partner.is_available(),
                "{name} kill_prefill={kill_prefill}: live partner must stay in"
            );
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded loopback test peer; awaited before test returns"
)]
#[tokio::test]
async fn a_single_dispatch_stream_disconnect_cools_matching_dp_siblings() {
    use axum::http::Response;
    use smg_grpc_client::h2;
    use smg_worker::{
        health::manager::{WorkerManager, WorkerManagerConfig},
        model_card::ModelCard,
        runtime::StallReason,
        settings::UnhealthyRemovalScope,
    };
    use tokio::sync::oneshot;

    use crate::routers::common::snapshot::WorkerRegistry;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (drop_tx, drop_rx) = oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut peer = h2::server::handshake(socket).await.unwrap();
        let (_, mut respond) = peer.accept().await.unwrap().unwrap();
        let resp = Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .unwrap();
        let body = respond.send_response(resp, false).unwrap();
        tokio::select! {
            _ = std::future::poll_fn(|cx| peer.poll_closed(cx)) => {}
            _ = drop_rx => {}
        }
        drop((body, peer));
    });
    let client = GrpcClient::connect(&url, "vllm").await.unwrap();
    let registry = Arc::new(WorkerRegistry::new());
    let mut manager = WorkerManager::start(
        Arc::clone(&registry),
        WorkerManagerConfig {
            default_check_interval_secs: 600,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    let build = |rank: usize, key: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://dp-stream-booked:30000")
                .dp_config(rank, 3)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("m"))
                .api_key(key)
                .connect_signal_tx(registry.connect_signal_sender())
                .health_config(no_health_check())
                .build(),
        )
    };
    let r0 = build(0, "k1");
    let r1 = build(1, "k1");
    let r2_rekeyed = build(2, "k2");
    for w in [&r0, &r1, &r2_rekeyed] {
        registry.register(Arc::clone(w)).unwrap();
    }
    let mut backend = BackendClient::Grpc(client);
    let call = backend.generate_with_cache_session(
        ProtoGenerateRequest::Vllm(Box::default()),
        None,
        CountAtSend::default(),
    );
    let mut stream = dispatch_single_booked(call, Some(&r0), 16, true, Instant::now())
        .await
        .expect("stream opens with headers");
    let _ = drop_tx.send(());
    assert!(stream.next().await.expect("disconnect error").is_err());
    assert!(
        !r0.is_available(),
        "failing rank cools on open-stream disconnect"
    );
    wait_dp_cooled(&r1).await;
    assert_eq!(r1.stall_reason(), Some(StallReason::Unreachable));
    assert!(r2_rekeyed.is_available(), "rekeyed rank stays in");
    manager.shutdown().await;
    let _ = server.await;
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded loopback h2 peer for PD read-ahead test; ends with test runtime"
)]
async fn h2_stream_peer(mode: &'static str) -> String {
    use smg_grpc_client::h2;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    tokio::spawn(async move {
        let Ok((socket, _)) = listener.accept().await else {
            return;
        };
        let Ok(mut peer) = h2::server::handshake(socket).await else {
            return;
        };
        let Some(Ok((_req, mut respond))) = peer.accept().await else {
            return;
        };
        match mode {
            "stall_head" => {
                // Keep socket open without sending headers so the caller stays pending on send.
                let _ = std::future::poll_fn(|cx| peer.poll_closed(cx)).await;
            }
            "head_then_die" => {
                let resp = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .body(())
                    .expect("resp");
                let _body = respond.send_response(resp, false).expect("headers");
                // Drive the handshake/write buffer once so headers flush, then drop connection.
                let _ = tokio::time::timeout(
                    Duration::from_millis(20),
                    std::future::poll_fn(|cx| peer.poll_closed(cx)),
                )
                .await;
                drop(peer);
            }
            _ => {
                // Send headers, then hold stream open without yielding any response frame.
                let resp = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .body(())
                    .expect("resp");
                let _body = respond.send_response(resp, false).expect("headers");
                let _ = std::future::poll_fn(|cx| peer.poll_closed(cx)).await;
            }
        }
    });
    url
}

#[tokio::test]
async fn a_prefill_read_ahead_disconnect_and_dropped_decode_handoff_disconnect_both_cool() {
    use smg_worker::{
        identity::basic::{WorkerLoadGuard, WorkerType},
        model_card::ModelCard,
        runtime::{StallReason, WorkerReadinessObserver},
    };
    use tokio::sync::Notify;

    use crate::routers::common::snapshot::WorkerRegistry;

    #[derive(Debug)]
    struct ReadySignal(Arc<Notify>);
    impl WorkerReadinessObserver for ReadySignal {
        fn on_readiness_changed(&self) {
            self.0.notify_one();
        }
    }

    let make = |url: &str, wt: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(wt)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };

    // Case 1 (prefill_failed_ahead): prefill returns Ok(stream) and disconnects on its first
    // frame while decode is still pending on its response headers.
    let p_url = h2_stream_peer("head_then_die").await;
    let d_url = h2_stream_peer("stall_head").await;
    let p_client = BackendClient::Grpc(GrpcClient::connect(&p_url, "sglang").await.unwrap());
    let d_client = BackendClient::Grpc(GrpcClient::connect(&d_url, "sglang").await.unwrap());
    let prefill = make("grpc://p-ahead:30001", WorkerType::Prefill);
    let decode = make("grpc://d-stall:30002", WorkerType::Decode);
    let registry = WorkerRegistry::new();
    registry.register(Arc::clone(&prefill)).unwrap();
    registry.register(Arc::clone(&decode)).unwrap();
    let mut clients = ClientSelection::Disaggregated {
        prefill: p_client,
        decode: d_client,
    };
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&decode).into(),
        runtime_type: RuntimeType::Sglang,
    };
    let prefill_guard = PrefillLoadGuard::Unbounded {
        _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
    };
    let res = execute_pd_dispatch(
        ProtoGenerateRequest::Sglang(Box::default()),
        &mut clients,
        &workers,
        "m",
        SubRequestLoad(prefill_guard, CountAtSend::default(), Instant::now()),
        &AttemptLedger::default(),
        None,
        None,
        None,
        None,
        false,
        &registry,
    )
    .await;
    assert!(res.is_err());
    assert!(!prefill.is_available(), "prefill cooled during read-ahead");
    assert_eq!(prefill.stall_reason(), Some(StallReason::Unreachable));
    assert!(decode.is_available(), "pending decode partner stays in");

    // Case 2 (decode_handed_off): drive real parallel PD dispatch where prefill stays open and
    // silent while decode disconnects on its first frame; decode must cool via production dispatch
    // wiring before the request is dropped untracked.
    let p_silent = h2_stream_peer("silent_stream").await;
    let d_die = h2_stream_peer("head_then_die").await;
    let p_c = BackendClient::Grpc(GrpcClient::connect(&p_silent, "sglang").await.unwrap());
    let d_c = BackendClient::Grpc(GrpcClient::connect(&d_die, "sglang").await.unwrap());
    let prefill2 = make("grpc://p-silent:30001", WorkerType::Prefill);
    let decode2 = make("grpc://d-handoff:30002", WorkerType::Decode);
    let cooled = Arc::new(Notify::new());
    let _obs = decode2
        .runtime_state()
        .unwrap()
        .register_readiness_observer(Arc::new(ReadySignal(Arc::clone(&cooled))));
    let registry2 = WorkerRegistry::new();
    registry2.register(Arc::clone(&prefill2)).unwrap();
    registry2.register(Arc::clone(&decode2)).unwrap();
    let mut clients2 = ClientSelection::Disaggregated {
        prefill: p_c,
        decode: d_c,
    };
    let workers2 = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill2),
        decode: Arc::clone(&decode2).into(),
        runtime_type: RuntimeType::Sglang,
    };
    let prefill_guard2 = PrefillLoadGuard::Unbounded {
        _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill2), None),
    };
    let ledger2 = AttemptLedger::default();
    {
        let notified = cooled.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let dispatch = execute_pd_dispatch(
            ProtoGenerateRequest::Sglang(Box::default()),
            &mut clients2,
            &workers2,
            "m",
            SubRequestLoad(prefill_guard2, CountAtSend::default(), Instant::now()),
            &ledger2,
            None,
            None,
            None,
            None,
            false,
            &registry2,
        );
        tokio::pin!(dispatch);
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                biased;
                res = &mut dispatch => {
                    panic!("dispatch ended before decode cooled (ok={})", res.is_ok())
                }
                () = &mut notified => {}
            }
        })
        .await
        .expect("decode must cool while prefill stays held open");
        assert!(
            !decode2.is_available(),
            "decode cooled via production dispatch wrap while prefill stayed open"
        );
        assert_eq!(decode2.stall_reason(), Some(StallReason::Unreachable));
    }
    assert!(
        !decode2.is_available(),
        "decode stays cooled after untracked drop"
    );
}
