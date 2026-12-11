//! Engines for the tests of the gRPC routers, on loopback ports: the
//! `mock_worker` crate's gRPC server, so a test's client has an engine to
//! connect to, and the serving of a test's own scripted engine. Both bind the
//! port before they hand it out: a port picked first and bound later is
//! another test's in between on a loaded host, and the stub then fails with
//! "address in use". The test supplies the frames it reads itself, or sends
//! the engine nothing, and aborts the server task when it is done or leaves
//! it to end with the test process.

use std::{net::SocketAddr, sync::Arc, time::Duration};

use mock_worker::config::{ApiKey, Role, SchedulerWire};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::oneshot,
    task::JoinHandle,
};
use tonic::transport::server::{Router, TcpIncoming};

/// A mock engine serving `model_id` on a loopback port, as its URL and its
/// server task.
pub(crate) async fn mock_engine(model_id: &str) -> (String, JoinHandle<()>) {
    mock_engine_on_wire(model_id, SchedulerWire::default()).await
}

/// A mock engine as [`mock_engine`] makes it, on the gRPC wire the test
/// names.
pub(crate) async fn mock_engine_on_wire(
    model_id: &str,
    wire: SchedulerWire,
) -> (String, JoinHandle<()>) {
    serve_mock_engine(model_id, wire, None, None).await
}

/// A mock engine as [`mock_engine`] makes it, whose every gRPC call must
/// carry `key` as `authorization: Bearer KEY`.
pub(crate) async fn mock_engine_asking(model_id: &str, key: &str) -> (String, JoinHandle<()>) {
    let key = ApiKey(key.to_owned());
    serve_mock_engine(model_id, SchedulerWire::default(), None, Some(key)).await
}

/// A TokenSpeed encode worker whose every gRPC call must carry `key` as
/// `authorization: Bearer KEY`.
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
    // A port an earlier test's engine served on keeps that engine's
    // overrides; this engine starts from fresh ones.
    mock_worker::overrides::fresh_for_port(port);
    let server = tokio::spawn(mock_worker::grpc::serve_with_listener(config, listener));
    (format!("http://127.0.0.1:{port}"), server)
}

/// `router` (a tonic server with its services added) served on a loopback
/// port that is bound before this returns, as the address and the server
/// task. A connection made right after this returns waits in the listener's
/// backlog until the task accepts it, so no caller polls for the port. The
/// accepted connections carry `TCP_NODELAY`, as `serve(addr)` sets it through
/// the builder's default; tonic leaves a caller-provided stream as given.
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

/// `router` served on `listener`, a socket the caller bound, until `stopped`
/// resolves (its sender sends or is dropped), as the server task: a worker
/// that goes away in the case. The task then stops listening, closes every
/// connection it serves with a GOAWAY and ends once they are closed and the
/// port refuses a dial, so on a port that stays reserved after it the next
/// dial is refused. The listening socket can outlive the task's own
/// descriptor: a child process the test executable starts holds a copy of it
/// from its fork to its exec, and a dial that copy takes is reset. The task
/// waits such a copy out.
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
