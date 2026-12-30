//! The `mock_worker` server and a test's own scripted engine both bind the port before they hand it
//! out: a port picked first and bound later can be taken by another test in between, and the stub
//! then fails with "address in use".

use std::{net::SocketAddr, sync::Arc, time::Duration};

use mock_worker::config::{ApiKey, Role, SchedulerWire};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::oneshot,
    task::JoinHandle,
};
use tonic::transport::server::{Router, TcpIncoming};

pub(crate) async fn mock_engine(model_id: &str) -> (String, JoinHandle<()>) {
    mock_engine_on_wire(model_id, SchedulerWire::default()).await
}

pub(crate) async fn mock_engine_on_wire(
    model_id: &str,
    wire: SchedulerWire,
) -> (String, JoinHandle<()>) {
    serve_mock_engine(model_id, wire, None, None).await
}

pub(crate) async fn mock_engine_asking(model_id: &str, key: &str) -> (String, JoinHandle<()>) {
    let key = ApiKey(key.to_owned());
    serve_mock_engine(model_id, SchedulerWire::default(), None, Some(key)).await
}

pub(crate) async fn mock_encoder_asking(key: &str) -> (String, JoinHandle<()>) {
    let key = ApiKey(key.to_owned());
    let wire = SchedulerWire::TokenSpeed;
    serve_mock_engine("encoder", wire, Some(Role::Encode), Some(key)).await
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; server task is explicitly aborted"
)]
async fn serve_mock_engine(
    model_id: &str,
    wire: SchedulerWire,
    role: Option<Role>,
    grpc_api_key: Option<ApiKey>,
) -> (String, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock worker");
    let port = listener.local_addr().expect("mock worker address").port();
    let config = Arc::new(mock_worker::config::Config {
        admin_port: None,
        context_length: 32768,
        host: "127.0.0.1".to_string(),
        http_base_port: 0,
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: wire,
        zmq_handshake: None,
        zmq_count: 0,
        zmq_start_index: 0,
        model_id: model_id.to_string(),
        tokenizer_path: model_id.to_string(),
        gen_delay: Duration::ZERO,
        output_tokens: 0,
        realistic: false,
        engine: mock_worker::engine::EngineParams::default(),
        role,
        grpc_api_key,
        ..mock_worker::config::Config::default()
    });
    mock_worker::overrides::fresh_for_port(port);
    let server = tokio::spawn(mock_worker::grpc::serve_with_listener(config, listener));
    (format!("http://127.0.0.1:{port}"), server)
}

/// Accepted connections carry `TCP_NODELAY`, as `serve(addr)` sets it by default; tonic leaves a
/// caller-provided stream as given.
#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; the caller aborts the server task or lets it end with the test"
)]
pub(crate) async fn serve_on_loopback(router: Router) -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    let server = tokio::spawn(async move {
        router
            .serve_with_incoming(TcpIncoming::from(listener).with_nodelay(Some(true)))
            .await
            .expect("the test's engine server");
    });
    (addr, server)
}

#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; the task ends at the caller's signal or with the test"
)]
pub(crate) fn serve_until(
    router: Router,
    listener: TcpListener,
    stopped: oneshot::Receiver<()>,
) -> JoinHandle<()> {
    let address = listener
        .local_addr()
        .expect("the address of the test's engine server");
    tokio::spawn(async move {
        router
            .serve_with_incoming_shutdown(
                TcpIncoming::from(listener).with_nodelay(Some(true)),
                async {
                    let _ = stopped.await;
                },
            )
            .await
            .expect("the test's engine server");
        while TcpStream::connect(address).await.is_ok() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
}
