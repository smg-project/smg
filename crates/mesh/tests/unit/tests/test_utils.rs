use std::{
    collections::HashMap,
    io,
    net::{Ipv4Addr, SocketAddr},
    time::Duration,
};

use hyper_util::rt::TokioIo;
use tokio::{
    net::{TcpListener, TcpSocket},
    task::JoinHandle,
};
use tonic::transport::{Channel, Endpoint, Server};
use tower::service_fn;

use crate::{
    gossip_service::GossipService,
    service::gossip::{
        gossip_client::GossipClient, gossip_server::GossipServer, NodeState, NodeStatus,
    },
};

/// The caller must keep the listener alive and pass it to `mesh_run!` to avoid a TOCTOU port race.
pub async fn bind_node() -> (TcpListener, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tracing::debug!("Bound node to {}", addr);
    (listener, addr)
}

/// Holds a loopback port bound without listening so dials fail and no other test can bind it.
pub fn bind_non_listening() -> (TcpSocket, SocketAddr) {
    let socket = TcpSocket::new_v4().unwrap();
    socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .unwrap();
    let addr = socket.local_addr().unwrap();
    (socket, addr)
}

pub fn node_state(name: &str, addr: SocketAddr) -> NodeState {
    NodeState {
        name: name.to_string(),
        address: addr.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::new(),
    }
}

/// Poll `condition` every 100ms until it returns true or `timeout` expires.
/// `msg` is formatted at the timeout, so it can show the state then.
pub async fn wait_for<F>(condition: F, timeout: Duration, msg: impl std::fmt::Display)
where
    F: Fn() -> bool,
{
    let start = std::time::Instant::now();
    while !condition() {
        assert!(
            start.elapsed() <= timeout,
            "Timeout after {timeout:?} waiting for: {msg}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

pub async fn connect_gossip(service: GossipService) -> (GossipClient<Channel>, JoinHandle<()>) {
    let (client_io, server_io) = tokio::io::duplex(4096);
    #[expect(
        clippy::disallowed_methods,
        reason = "the caller owns the server task and aborts and awaits it"
    )]
    let server = tokio::spawn(async move {
        Server::builder()
            .add_service(GossipServer::new(service))
            .serve_with_incoming(tokio_stream::iter([Ok::<_, io::Error>(server_io)]))
            .await
            .unwrap();
    });
    let mut client_io = Some(client_io);
    let channel = Endpoint::from_static("http://mesh.test")
        .connect_with_connector(service_fn(move |_| {
            let io = client_io.take();
            async move {
                io.map(TokioIo::new)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::NotConnected))
            }
        }))
        .await
        .unwrap();
    (GossipClient::new(channel), server)
}
