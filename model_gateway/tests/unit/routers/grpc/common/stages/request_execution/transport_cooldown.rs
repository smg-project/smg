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
async fn a_first_connect_that_fails_leaves_its_worker_in() {
    let nobody = RefusedAddress::reserve();
    let url = format!("grpc://{}", nobody.addr());
    // One dial is refused (503), and one runtime has no client to dial with (500).
    for (runtime, expected_status) in [
        (RuntimeType::Vllm, StatusCode::SERVICE_UNAVAILABLE),
        (RuntimeType::Generic, StatusCode::INTERNAL_SERVER_ERROR),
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
        assert_eq!(state.stall_reason(), None, "{runtime}");
        assert!(worker.is_available(), "{runtime}");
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
    let batch = execute_embed(requests, &mut clients, &workers, &ledger, None);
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
            execute_embed(vec![request], &mut clients, &workers, &ledger, None).await
        } else {
            execute_single(
                ProtoGenerateRequest::Vllm(Box::default()),
                &mut clients,
                &workers,
                workers.take_count(),
                &ledger,
                Instant::now(),
                &CacheSessionHeaders::new(None),
                None,
            )
            .await
        };
        assert!(sent.is_err(), "embeds {embeds}");
        assert!(!worker.is_available(), "embeds {embeds}");
    }
}

#[tokio::test]
async fn a_failed_call_on_one_dp_rank_cools_every_matching_rank_and_skips_rekeyed_or_other_engines()
{
    use smg_worker::{model_card::ModelCard, runtime::StallReason};

    use crate::routers::common::snapshot::WorkerRegistry;

    for embeds in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let build = |url: &str, rank: usize, key: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .dp_config(rank, 3)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .model(ModelCard::new("m"))
                    .api_key(key)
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
                Some(&registry),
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
                Some(&registry),
            )
            .await
        };
        assert!(sent.is_err(), "embeds {embeds}");
        assert!(!r0.is_available(), "embeds {embeds}: failing rank cools");
        assert!(
            !r1.is_available(),
            "embeds {embeds}: matching sibling rank cools"
        );
        assert_eq!(r1.stall_reason(), Some(StallReason::Unreachable));
        assert!(
            r2_rekeyed.is_available(),
            "embeds {embeds}: rekeyed rank stays in"
        );
        assert!(
            other.is_available(),
            "embeds {embeds}: other engine stays in"
        );
    }
}

#[tokio::test]
async fn a_dp_failure_during_registration_batch_cools_indexed_siblings_and_keep_alive_stays_local()
{
    use smg_grpc_client::keep_alive_timeout_status;
    use smg_worker::{model_card::ModelCard, registry::Generation as _, runtime::StallReason};

    use crate::routers::{
        common::snapshot::WorkerRegistry,
        grpc::testing::{call_ended, PeerEnd},
    };

    let build = |url: &str, rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .dp_config(rank, 3)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        )
    };

    // Case 1: inside batch_membership, model_index exposes ranks before global_generation publishes.
    let lost = call_ended(PeerEnd::Dies).await;
    let registry = Arc::new(WorkerRegistry::new());
    let r0 = build("grpc://batch-dp:30000", 0);
    let r1 = build("grpc://batch-dp:30000", 1);
    registry.batch_membership(3, || {
        registry.register(Arc::clone(&r0)).expect("register r0");
        registry.register(Arc::clone(&r1)).expect("register r1");
        assert!(
            registry.global_generation().members().is_empty(),
            "fleet snapshot stays deferred during batch_membership"
        );
        cool_down_if_disconnected(Some(&r0), Some(&registry), &lost);
        assert!(!r0.is_available(), "failing rank cools inside batch");
        assert!(
            !r1.is_available(),
            "already-indexed sibling cools inside batch before fleet publication"
        );
    });
    assert!(!r1.is_available(), "sibling stays cooled after publication");
    assert_eq!(r1.stall_reason(), Some(StallReason::Unreachable));

    // Case 2: keep-alive timeout is channel-local and cools only the failing rank.
    let registry2 = Arc::new(WorkerRegistry::new());
    let k0 = build("grpc://ka-dp:30000", 0);
    let k1 = build("grpc://ka-dp:30000", 1);
    registry2.register(Arc::clone(&k0)).expect("register k0");
    registry2.register(Arc::clone(&k1)).expect("register k1");
    cool_down_if_disconnected(Some(&k0), Some(&registry2), &keep_alive_timeout_status());
    assert!(!k0.is_available(), "keep-alive timeout cools its own rank");
    assert!(
        k1.is_available(),
        "keep-alive timeout leaves sibling rank in rotation"
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded loopback test peer; awaited before test returns"
)]
#[tokio::test]
async fn a_single_dispatch_stream_disconnect_cools_matching_dp_siblings() {
    use axum::http::Response;
    use smg_grpc_client::h2;
    use smg_worker::{model_card::ModelCard, runtime::StallReason};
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
    let build = |rank: usize, key: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://dp-stream-booked:30000")
                .dp_config(rank, 3)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("m"))
                .api_key(key)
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
    let mut stream =
        dispatch_single_booked(call, Some(&r0), Some(&registry), 16, true, Instant::now())
            .await
            .expect("stream opens with headers");
    let _ = drop_tx.send(());
    assert!(stream.next().await.expect("disconnect error").is_err());
    assert!(
        !r0.is_available(),
        "failing rank cools on open-stream disconnect"
    );
    assert!(
        !r1.is_available(),
        "matching sibling cools via dispatch_single_booked"
    );
    assert_eq!(r1.stall_reason(), Some(StallReason::Unreachable));
    assert!(r2_rekeyed.is_available(), "rekeyed rank stays in");
    let _ = server.await;
}
