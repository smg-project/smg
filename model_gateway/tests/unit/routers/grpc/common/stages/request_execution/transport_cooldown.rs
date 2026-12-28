use smg_worker::test_support::{no_health_check, RefusedAddress};

use super::*;
use crate::routers::grpc::{backend_client::BasicWorkerBuilder, client::GrpcClient};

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

#[tokio::test]
async fn a_call_that_cannot_reach_its_worker_takes_the_worker_out() {
    for embeds in [false, true] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://engine:1")
                .health_config(no_health_check())
                .build(),
        );
        let workers = WorkerSelection::Single {
            worker: Arc::clone(&worker).into(),
        };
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
