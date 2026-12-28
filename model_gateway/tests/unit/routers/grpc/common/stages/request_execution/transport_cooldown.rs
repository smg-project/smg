use std::time::Duration;

use async_trait::async_trait;
use smg_worker::{
    connection::engine::{EngineConnection, EngineConnector, ZmqLink},
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
    test_support::{no_health_check, NoEngine, RefusedAddress},
};

use super::*;
use crate::routers::grpc::{
    backend_client::{BackendConnector, BasicWorkerBuilder, Fronting},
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

fn sole_worker() -> (Arc<dyn Worker>, WorkerSelection) {
    let builder = BasicWorkerBuilder::new("grpc://engine:1").health_config(no_health_check());
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    let workers = WorkerSelection::Single {
        worker: Arc::clone(&worker).into(),
    };
    (worker, workers)
}

#[tokio::test]
async fn an_embedding_batch_takes_its_worker_out_before_its_last_answer() {
    let url = peer_ending(PeerEnd::Dies).await;
    let client = GrpcClient::connect(&url, "vllm").await.expect("a client");
    let mut clients = ClientSelection::Single {
        client: BackendClient::Grpc(client),
    };
    let (worker, workers) = sole_worker();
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
        let (worker, workers) = sole_worker();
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

/// A host whose own connection stands, so only the gateway's client behind it dials, or one that
/// refuses to connect.
#[derive(Debug)]
struct Host {
    refuses: bool,
}

#[async_trait]
impl EngineConnector for Host {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        if self.refuses {
            return Err("no slot for this engine".to_owned());
        }
        Ok(Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("no ZMQ".to_owned())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn only_a_first_connect_whose_connection_failed_takes_its_regular_worker_out() {
    let nobody = RefusedAddress::reserve();
    let refused = format!("grpc://{}", nobody.addr());
    let to = |url: &str| {
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .engine_connector(Arc::new(BackendConnector))
    };
    let hosted = |url: &str, refuses| {
        let host = Arc::new(Host { refuses });
        to(url).engine_connector(Fronting::around(host))
    };
    let behind = async |end| hosted(&peer_ending(end).await, false);
    let (prefill, zmq) = (WorkerType::Prefill, ConnectionMode::Zmq);
    let mut wrong = Vec::new();
    for (name, worker, out) in [
        ("refused", to(&refused), true),
        ("refused behind a host", hosted(&refused, false), true),
        ("lost behind a host", behind(PeerEnd::Dies).await, true),
        ("reset", behind(PeerEnd::ResetsTheStream).await, false),
        ("GOAWAY", behind(PeerEnd::RefusesByGoaway).await, false),
        ("the host's own refusal", hosted(&refused, true), false),
        (
            "a runtime with no client",
            to(&refused).runtime_type(RuntimeType::Generic),
            false,
        ),
        ("a key no header takes", to(&refused).api_key("a\nb"), false),
        ("prefill", to(&refused).worker_type(prefill), false),
        ("ZMQ", to(&refused).connection_mode(zmq), false),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(worker.build());
        if *worker.connection_mode() == zmq {
            // As its load poll leaves it: no dial of a request's failed.
            worker.runtime_state().unwrap().note_transport_failure();
        }
        assert!(worker.is_available(), "{name}");
        let placed = WorkerSelection::Single {
            worker: Arc::clone(&worker).into(),
        };
        assert!(
            acquire_clients(&placed, "m", false).await.is_err(),
            "{name}"
        );
        if worker.is_available() == out {
            wrong.push(name);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}
