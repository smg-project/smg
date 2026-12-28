#![cfg(feature = "test-util")]

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use engine_zmq_adapter::{with_bind_observer, BindObserver};
use engine_zmq_client::{
    connect_handshake,
    mock_engine::{connect_to_frontend, default_ready_response},
    EngineId,
};
use tokio::sync::oneshot;

#[tokio::test]
async fn adapter_reexport_observes_bound_endpoints_and_forwards_output() {
    let dir = tempfile::TempDir::new().unwrap();
    let handshake = format!("ipc://{}", dir.path().join("handshake.sock").display());
    let input = format!("ipc://{}", dir.path().join("input.sock").display());
    let output = format!("ipc://{}", dir.path().join("output.sock").display());

    let recorded = Arc::new(Mutex::new(Vec::<String>::new()));
    let (hs_tx, hs_rx) = oneshot::channel::<String>();
    let hs_tx = Mutex::new(Some(hs_tx));

    let sink = Arc::clone(&recorded);
    let observer: BindObserver = Arc::new(move |endpoint: &str| {
        let mut guard = sink.lock().unwrap();
        guard.push(endpoint.to_string());
        if guard.len() == 3 {
            if let Some(tx) = hs_tx.lock().unwrap().take() {
                let _ = tx.send(endpoint.to_string());
            }
        }
    });

    let timeout = Duration::from_secs(5);
    let (transport, engine) = tokio::join!(
        with_bind_observer(
            observer,
            connect_handshake(&handshake, 1, &input, &output, timeout),
        ),
        async {
            let bound = tokio::time::timeout(timeout, hs_rx)
                .await
                .expect("timed out waiting for handshake bind via adapter re-export")
                .expect("handshake bound via adapter re-export");
            connect_to_frontend(
                &bound,
                EngineId::from_engine_index(0),
                default_ready_response(),
            )
            .await
        },
    );
    let transport = transport.expect("adapter re-export handshake");
    engine.expect("mock engine connect");

    assert_eq!(transport.input_address, input);
    assert_eq!(transport.output_address, output);
    assert_eq!(*recorded.lock().unwrap(), vec![input, output, handshake]);
}
