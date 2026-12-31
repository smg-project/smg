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
