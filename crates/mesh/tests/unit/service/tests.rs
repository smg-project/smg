use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Once,
    },
};

use rustls::crypto::ring;
use tokio::{net::TcpListener, sync::oneshot};
use tonic::{
    transport::{
        server::TcpIncoming, Certificate, ClientTlsConfig, Endpoint, Identity, Server,
        ServerTlsConfig,
    },
    Request,
};
use tracing as log;
use tracing_subscriber::{
    filter::LevelFilter, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter,
};

use super::{
    gossip::{
        gossip_client, gossip_message, gossip_server::GossipServer, GossipMessage, NodeUpdate,
        Ping, PingReq, StateSync,
    },
    *,
};
use crate::{
    gossip_controller::ROUND_PERIOD,
    membership::{restart_targets, status_of, Probe},
    tests::{
        mtls_certs::MtlsTestCerts,
        test_utils::{bind_node, bind_non_listening, node_state, wait_for},
    },
    transport::limits::MAX_MESSAGE_SIZE,
};

static INIT: Once = Once::new();
fn init() {
    INIT.call_once(|| {
        let _ = tracing_subscriber::registry()
            .with(tracing_subscriber::fmt::layer())
            .with(
                EnvFilter::builder()
                    .with_default_directive(LevelFilter::INFO.into())
                    .from_env_lossy(),
            )
            .try_init();
    });
}

#[tokio::test]
async fn test_ping_advertises_configured_address() {
    init();

    let (listener, bind_addr) = bind_node().await;
    let advertise_addr = SocketAddr::from(([10, 20, 30, 40], bind_addr.port()));
    let (server, handler) =
        MeshServerBuilder::new("A".to_string(), bind_addr, advertise_addr, Vec::new()).build();

    #[expect(
        clippy::disallowed_methods,
        reason = "test server runs in the background for the duration of the assertion"
    )]
    tokio::spawn(async move {
        if let Err(e) = server.start_with_listener(listener).await {
            tracing::error!("Mesh server failed: {}", e);
        }
    });

    wait_for(
        || std::net::TcpStream::connect(bind_addr).is_ok(),
        Duration::from_secs(5),
        "mesh listener started",
    )
    .await;

    let response = Dialer::new(None)
        .ping(
            &NodeState {
                name: "A".to_string(),
                address: bind_addr.to_string(),
                status: NodeStatus::Alive as i32,
                version: 1,
                metadata: HashMap::new(),
            },
            Some(gossip_message::Payload::Ping(Ping {
                state_sync: Some(StateSync { nodes: vec![] }),
            })),
        )
        .await
        .unwrap();

    assert_eq!(response.address, advertise_addr.to_string());
    handler.shutdown();
}

#[tokio::test]
async fn test_state_synchronization() {
    init();
    log::info!("Starting test_state_synchronization");
    let budget = ROUND_PERIOD * 30;

    let (addr_a, handler_a) = plain_node("A").await;
    let (listener_b, addr_b) = bind_node().await;
    let handler_b = mesh_run!("B", listener_b, addr_b, vec![addr_a]);

    wait_for(
        || handler_a.state.read().len() == 2,
        budget,
        "A-B cluster formed",
    )
    .await;

    let (listener_c, addr_c) = bind_node().await;
    let handler_c = mesh_run!("C", listener_c, addr_c, vec![addr_a]);
    wait_for(
        || handler_a.state.read().len() == 3,
        budget,
        "3-node cluster formed",
    )
    .await;

    let (listener_d, addr_d) = bind_node().await;
    let handler_d = mesh_run!("D", listener_d, addr_d, vec![addr_c]);

    wait_for(
        || handler_a.state.read().len() == 4,
        budget,
        "4-node cluster formed",
    )
    .await;

    let proxy_e = SwitchableProxy::start().await;
    let member_e = hard_stoppable_member("E", &proxy_e, addr_d).await;
    for (handler, name) in [
        (&handler_a, "A"),
        (&handler_b, "B"),
        (&handler_c, "C"),
        (&handler_d, "D"),
    ] {
        wait_for(
            || handler.state.read().len() == 5,
            budget,
            &format!("E joined the cluster on node {name}"),
        )
        .await;
    }
    proxy_e.point_to(None);
    member_e.shutdown_background();
    proxy_e.wait_idle().await;

    handler_d.graceful_shutdown().await.unwrap();

    let status_on = |handler: &MeshServerHandler, member: &str| {
        handler.state.read().get(member).map(|n| n.status)
    };
    for (handler, name) in [(&handler_a, "A"), (&handler_b, "B"), (&handler_c, "C")] {
        wait_for(
            || status_on(handler, "D") == Some(NodeStatus::Leaving as i32),
            budget,
            &format!("D=Leaving on node {name}"),
        )
        .await;
        wait_for(
            || status_on(handler, "E").is_some_and(|status| status != NodeStatus::Alive as i32),
            budget,
            &format!("E not Alive on node {name}"),
        )
        .await;
    }

    handler_a.shutdown();
    handler_b.shutdown();
    handler_c.shutdown();
    log::info!("All nodes converged to expected state");
}

#[tokio::test]
async fn a_member_keeps_dialing_its_join_peer_until_it_is_up() {
    init();
    // A's address is held by a bound, non-listening socket so B's dials are refused and no other
    // socket is handed the port before A listens.
    let (socket_a, addr_a) = bind_non_listening();
    let (listener_b, addr_b) = bind_node().await;
    let handler_b = mesh_run!("B", listener_b, addr_b, vec![addr_a]);

    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert_eq!(
        handler_b.state.read().len(),
        1,
        "B found a member while nothing listened on A's address"
    );
    let listener_a = socket_a.listen(1024).expect("A's socket listens");
    let handler_a = mesh_run!("A", listener_a, addr_a, Vec::new());

    wait_for(
        || handler_a.state.read().len() == 2 && handler_b.state.read().len() == 2,
        Duration::from_secs(20),
        "B joins A once A is up",
    )
    .await;
    handler_a.shutdown();
    handler_b.shutdown();
}

async fn gossip_peer_over_tls(loopback: IpAddr, certs: &MtlsTestCerts) -> SocketAddr {
    let listener = TcpListener::bind((loopback, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let service = GossipService::new(Arc::new(RwLock::new(BTreeMap::new())), addr, addr, "peer");
    let identity = Identity::from_pem(
        std::fs::read(&certs.node_cert_path).unwrap(),
        std::fs::read(&certs.node_key_path).unwrap(),
    );
    let server = Server::builder()
        .tls_config(ServerTlsConfig::new().identity(identity))
        .unwrap()
        .add_service(
            GossipServer::new(service)
                .max_decoding_message_size(MAX_MESSAGE_SIZE)
                .max_encoding_message_size(MAX_MESSAGE_SIZE)
                .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
                .send_compressed(tonic::codec::CompressionEncoding::Gzip),
        )
        .serve_with_incoming(TcpIncoming::from(listener));
    #[expect(
        clippy::disallowed_methods,
        reason = "test peer runs in the background for the duration of the assertion"
    )]
    tokio::spawn(server);
    addr
}

/// rustls needs a process-level crypto provider before any TLS config is built; a build with both
/// rustls backends enabled cannot pick one on its own.
fn install_crypto_provider() {
    let _ = ring::default_provider().install_default();
}

async fn mtls_ping(peer: SocketAddr, certs: &MtlsTestCerts) -> Result<NodeUpdate, tonic::Status> {
    install_crypto_provider();
    let mtls = MTLSManager::new(MTLSConfig {
        ca_cert_path: certs.ca_cert_path.clone(),
        server_cert_path: certs.node_cert_path.clone(),
        server_key_path: certs.node_key_path.clone(),
        require_client_cert: false,
    });
    Dialer::new(Some(Arc::new(mtls)))
        .ping(
            &NodeState {
                name: "peer".to_string(),
                address: peer.to_string(),
                status: NodeStatus::Alive as i32,
                version: 1,
                metadata: HashMap::new(),
            },
            Some(gossip_message::Payload::Ping(Ping {
                state_sync: Some(StateSync { nodes: vec![] }),
            })),
        )
        .await
}

#[tokio::test]
async fn mtls_ping_reaches_an_ipv6_peer_by_its_ip_san() {
    init();
    install_crypto_provider();
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        return;
    }
    let certs = MtlsTestCerts::generate();
    let peer = gossip_peer_over_tls(Ipv6Addr::LOCALHOST.into(), &certs).await;

    let update = mtls_ping(peer, &certs)
        .await
        .unwrap_or_else(|e| panic!("ping over TLS to {peer} failed: {e}"));

    assert_eq!(update.address, peer.to_string());
}

#[tokio::test]
async fn mtls_ping_reaches_an_ipv4_peer_by_its_ip_san() {
    init();
    install_crypto_provider();
    let certs = MtlsTestCerts::generate();
    let peer = gossip_peer_over_tls(Ipv4Addr::LOCALHOST.into(), &certs).await;

    let update = mtls_ping(peer, &certs)
        .await
        .unwrap_or_else(|e| panic!("ping over TLS to {peer} failed: {e}"));

    assert_eq!(update.address, peer.to_string());
}

fn mtls_config(certs: &MtlsTestCerts) -> MTLSConfig {
    MTLSConfig {
        ca_cert_path: certs.ca_cert_path.clone(),
        server_cert_path: certs.node_cert_path.clone(),
        server_key_path: certs.node_key_path.clone(),
        require_client_cert: true,
    }
}

async fn wait_for_grpc_ping(dialer: &Dialer, name: &str, addr: SocketAddr) {
    let target = node_state(name, addr);
    let payload = gossip_message::Payload::Ping(Ping { state_sync: None });
    let mut last_err = None;
    let ready = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            match dialer.ping(&target, Some(payload.clone())).await {
                Ok(_) => return,
                Err(err) => {
                    last_err = Some(err);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    })
    .await;
    assert!(
        ready.is_ok(),
        "Timeout waiting for gRPC ping readiness on {name} at {addr} (last error: {last_err:?})"
    );
}

async fn mtls_node(
    name: &str,
    ip: IpAddr,
    init_peers: Vec<SocketAddr>,
    certs: &MtlsTestCerts,
) -> (SocketAddr, MeshServerHandler) {
    let (addr, handler) = mtls_node_with(name, ip, init_peers, mtls_config(certs)).await;
    let dialer = Dialer::new(Some(Arc::new(MTLSManager::new(mtls_config(certs)))));
    wait_for_grpc_ping(&dialer, name, addr).await;
    (addr, handler)
}

async fn mtls_node_with(
    name: &str,
    ip: IpAddr,
    init_peers: Vec<SocketAddr>,
    config: MTLSConfig,
) -> (SocketAddr, MeshServerHandler) {
    let listener = TcpListener::bind((ip, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (server, handler) = MeshServerBuilder::new(name.to_string(), addr, addr, init_peers)
        .with_mtls(config)
        .build();
    let prepared = server
        .prepare_with_listener(listener)
        .await
        .expect("prepare mTLS mesh node");
    let name = name.to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test node runs in the background for the duration of the assertion"
    )]
    tokio::spawn(async move {
        if let Err(e) = prepared.serve().await {
            tracing::error!("Mesh node {name} failed: {e}");
        }
    });
    (addr, handler)
}

async fn mesh_forms_with_mtls_over(ip: IpAddr) {
    init();
    let _ = ring::default_provider().install_default();
    let certs = MtlsTestCerts::generate();
    let (addr_a, handler_a) = mtls_node("A", ip, Vec::new(), &certs).await;
    let (_addr_b, handler_b) = mtls_node("B", ip, vec![addr_a], &certs).await;

    wait_for(
        || handler_a.state.read().len() == 2 && handler_b.state.read().len() == 2,
        Duration::from_secs(20),
        "A and B see each other over mTLS",
    )
    .await;

    handler_a
        .mesh_kv()
        .configs()
        .put("config:tls", b"on".to_vec());
    wait_for(
        || handler_b.mesh_kv().configs().get("config:tls").as_deref() == Some(b"on".as_slice()),
        Duration::from_secs(20),
        "A's value reaches B over the sync stream",
    )
    .await;

    handler_a.shutdown();
    handler_b.shutdown();
}

#[tokio::test]
async fn mesh_forms_with_mtls_over_ipv4() {
    mesh_forms_with_mtls_over(Ipv4Addr::LOCALHOST.into()).await;
}

#[tokio::test]
async fn mesh_forms_with_mtls_over_ipv6() {
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        return;
    }
    mesh_forms_with_mtls_over(Ipv6Addr::LOCALHOST.into()).await;
}

#[tokio::test]
async fn a_leaving_member_tells_its_peers_over_mtls() {
    init();
    let _ = ring::default_provider().install_default();
    let certs = MtlsTestCerts::generate();
    let ip: IpAddr = Ipv4Addr::LOCALHOST.into();
    let (addr_a, handler_a) = mtls_node("A", ip, Vec::new(), &certs).await;
    let (_addr_b, handler_b) = mtls_node("B", ip, vec![addr_a], &certs).await;
    wait_for(
        || handler_a.state.read().len() == 2 && handler_b.state.read().len() == 2,
        Duration::from_secs(20),
        "A and B see each other over mTLS",
    )
    .await;

    handler_b.graceful_shutdown().await.expect("B leaves");

    let b_on_a = handler_a.state.read().get("B").cloned();
    assert_eq!(
        b_on_a.as_ref().map(|node| node.status),
        Some(NodeStatus::Leaving as i32),
        "A does not show B as Leaving after B's broadcast: {b_on_a:?}"
    );
    // B's own table says so too, so a probe B still answers before its
    // loop stops cannot turn a member's view of B back to Alive.
    let b_on_b = handler_b.state.read().get("B").cloned();
    assert_eq!(
        b_on_b.as_ref().map(|node| node.status),
        Some(NodeStatus::Leaving as i32),
        "B's own table does not show B as Leaving: {b_on_b:?}"
    );
    handler_a.shutdown();
}

#[tokio::test]
async fn a_broadcast_counts_the_answers_that_arrived_before_its_deadline() {
    init();
    let (addr_a, handler_a) = plain_node("A").await;
    let dialer = Dialer::new(None);
    wait_for_grpc_ping(&dialer, "A", addr_a).await;
    // Accepted by the kernel, never answered: the dial connects and its
    // ping waits until something bounds it.
    let silent = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr_silent = silent.local_addr().unwrap();
    let mut leaving_b = node_state("B", SocketAddr::from((Ipv4Addr::LOCALHOST, 1)));
    leaving_b.status = NodeStatus::Leaving as i32;
    let deadline = Duration::from_secs(2);

    let started = std::time::Instant::now();
    let counts = broadcast_node_states(
        vec![leaving_b],
        vec![node_state("A", addr_a), node_state("S", addr_silent)],
        Some(deadline),
        dialer,
    )
    .await;
    let elapsed = started.elapsed();

    assert_eq!(
        counts,
        (1, 2),
        "the answer that arrived before the deadline is not counted"
    );
    let b_on_a = handler_a.state.read().get("B").cloned();
    assert_eq!(
        b_on_a.as_ref().map(|node| node.status),
        Some(NodeStatus::Leaving as i32),
        "A did not record B's status from the broadcast: {b_on_a:?}"
    );
    assert!(
        elapsed < Duration::from_secs(9),
        "the broadcast waited past its deadline for the silent peer: {elapsed:?}"
    );
    drop(silent);
    handler_a.shutdown();
}

#[tokio::test]
async fn a_status_broadcast_dials_with_the_node_tls_identity() {
    init();
    let _ = ring::default_provider().install_default();
    let certs = MtlsTestCerts::generate();
    let (addr_a, handler_a) = mtls_node("A", Ipv4Addr::LOCALHOST.into(), Vec::new(), &certs).await;
    let mut leaving_b = node_state("B", SocketAddr::from((Ipv4Addr::LOCALHOST, 1)));
    leaving_b.status = NodeStatus::Leaving as i32;
    let timeout = Some(Duration::from_secs(15));

    let without_identity = broadcast_node_states(
        vec![leaving_b.clone()],
        vec![node_state("A", addr_a)],
        timeout,
        Dialer::new(None),
    )
    .await;
    assert_eq!(
        without_identity,
        (0, 1),
        "a broadcast dialed without the identity was accepted by an mTLS member"
    );
    assert!(
        handler_a.state.read().get("B").is_none(),
        "A recorded a status from a refused dial: {:?}",
        handler_a.state.read().get("B")
    );

    let with_identity = broadcast_node_states(
        vec![leaving_b],
        vec![node_state("A", addr_a)],
        timeout,
        Dialer::new(Some(Arc::new(MTLSManager::new(mtls_config(&certs))))),
    )
    .await;
    assert_eq!(
        with_identity,
        (1, 1),
        "a broadcast dialed with the identity was refused by an mTLS member"
    );
    let b_on_a = handler_a.state.read().get("B").cloned();
    assert_eq!(
        b_on_a.as_ref().map(|node| node.status),
        Some(NodeStatus::Leaving as i32),
        "A did not record B's status from the broadcast: {b_on_a:?}"
    );
    handler_a.shutdown();
}

#[tokio::test]
async fn a_dialer_without_a_client_certificate_is_refused() {
    init();
    let _ = ring::default_provider().install_default();
    let certs = MtlsTestCerts::generate();
    let (addr_a, handler_a) = mtls_node("A", Ipv4Addr::LOCALHOST.into(), Vec::new(), &certs).await;

    let trusting_only = ClientTlsConfig::new()
        .domain_name(addr_a.ip().to_string())
        .ca_certificate(Certificate::from_pem(
            std::fs::read(&certs.ca_cert_path).unwrap(),
        ));
    let endpoint = Endpoint::from_shared(format!("https://{addr_a}"))
        .unwrap()
        .tls_config(trusting_only)
        .unwrap()
        .connect_timeout(Duration::from_secs(5));
    let ping = GossipMessage {
        payload: Some(gossip_message::Payload::Ping(Ping { state_sync: None })),
    };
    let refused = match endpoint.connect().await {
        Err(_) => true,
        Ok(channel) => gossip_client::GossipClient::new(channel)
            .ping_server(Request::new(ping))
            .await
            .is_err(),
    };

    assert!(
        refused,
        "a dialer without a client certificate must be refused"
    );
    handler_a.shutdown();
}

#[tokio::test]
async fn a_dialer_with_a_foreign_ca_is_refused() {
    init();
    let _ = ring::default_provider().install_default();
    let certs = MtlsTestCerts::generate();
    let foreign = MtlsTestCerts::generate();
    let (addr_a, handler_a) = mtls_node("A", Ipv4Addr::LOCALHOST.into(), Vec::new(), &certs).await;

    let result = Dialer::new(Some(Arc::new(MTLSManager::new(mtls_config(&foreign)))))
        .ping(
            &node_state("A", addr_a),
            Some(gossip_message::Payload::Ping(Ping { state_sync: None })),
        )
        .await;

    assert!(result.is_err(), "a foreign CA must be refused: {result:?}");
    handler_a.shutdown();
}

#[tokio::test]
async fn the_sync_stream_runs_on_the_channel_the_probes_keep() {
    init();
    let (listener_b, bind_b) = bind_node().await;
    let (proxy_b, accepted) = counting_proxy(bind_b).await;
    let (server_b, handler_b) =
        MeshServerBuilder::new("B".to_string(), bind_b, proxy_b, Vec::new()).build();
    let prepared_b = server_b
        .prepare_with_listener(listener_b)
        .await
        .expect("prepare B");
    #[expect(
        clippy::disallowed_methods,
        reason = "test node runs in the background for the duration of the assertion"
    )]
    tokio::spawn(async move {
        if let Err(e) = prepared_b.serve().await {
            tracing::error!("Mesh node B failed: {e}");
        }
    });
    wait_for_grpc_ping(&Dialer::new(None), "B", bind_b).await;
    let (listener_a, addr_a) = bind_node().await;
    let handler_a = mesh_run!("A", listener_a, addr_a, vec![proxy_b]);
    handler_a
        .mesh_kv()
        .configs()
        .put("config:shared", b"channel".to_vec());

    wait_for(
        || {
            handler_a.state.read().len() == 2
                && handler_b.state.read().len() == 2
                && handler_b
                    .mesh_kv()
                    .configs()
                    .get("config:shared")
                    .as_deref()
                    == Some(b"channel".as_slice())
        },
        Duration::from_secs(20),
        std::fmt::from_fn(|f| {
            write!(
                f,
                "A's value reaches B over the sync stream: tables A={} B={}, value={:?}",
                handler_a.state.read().len(),
                handler_b.state.read().len(),
                handler_b.mesh_kv().configs().get("config:shared"),
            )
        }),
    )
    .await;

    assert_eq!(
        handler_a.dialer.channel_count(),
        1,
        "A created more than one dialer channel to B"
    );
    assert_eq!(
        accepted.load(Ordering::SeqCst),
        1,
        "A opened more than one connection to B: the stream did not run on the probes' channel"
    );
    handler_a.shutdown();
    handler_b.shutdown();
}

async fn counting_proxy(target: SocketAddr) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let accepted = Arc::new(AtomicUsize::new(0));
    let count = accepted.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "test proxy runs in the background for the duration of the assertion"
    )]
    tokio::spawn(async move {
        while let Ok((mut inbound, _)) = listener.accept().await {
            count.fetch_add(1, Ordering::SeqCst);
            #[expect(
                clippy::disallowed_methods,
                reason = "one proxied connection, copied until either end closes"
            )]
            tokio::spawn(async move {
                if let Ok(mut outbound) = tokio::net::TcpStream::connect(target).await {
                    let _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound).await;
                }
            });
        }
    });
    (addr, accepted)
}

async fn gossip_only_node(name: &str) -> (SocketAddr, ClusterState, tokio::task::JoinHandle<()>) {
    let (listener, addr) = bind_node().await;
    let state = Arc::new(RwLock::new(BTreeMap::from([(
        name.to_string(),
        node_state(name, addr),
    )])));
    let server = GossipService::new(Arc::clone(&state), addr, addr, name)
        .prepare(Some(listener))
        .await
        .expect("prepare gossip service");
    let node_name = name.to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "gossip server runs for the duration of the test and is aborted on teardown"
    )]
    let task = tokio::spawn(async move {
        if let Err(e) = server.serve(std::future::pending()).await {
            tracing::error!("Gossip node {node_name} failed: {e}");
        }
    });
    wait_for_grpc_ping(&Dialer::new(None), name, addr).await;
    (addr, state, task)
}

#[tokio::test]
async fn a_relayed_probe_reaches_its_target_and_brings_back_its_answer() {
    init();
    let (addr_b, state_b, task_b) = gossip_only_node("B").await;
    let (addr_c, state_c, task_c) = gossip_only_node("C").await;
    state_b
        .write()
        .insert("C".to_string(), node_state("C", addr_c));

    let answer = Dialer::new(None)
        .ping(
            &node_state("B", addr_b),
            Some(gossip_message::Payload::PingReq(PingReq {
                node: Some(node_state("C", addr_c)),
            })),
        )
        .await
        .expect("the relayed probe is answered");

    assert_eq!(
        (answer.name, answer.address, answer.status),
        (
            "C".to_string(),
            addr_c.to_string(),
            NodeStatus::Alive as i32
        ),
        "B handed back something other than C's own answer"
    );
    assert_eq!(
        state_c.read().keys().cloned().collect::<Vec<_>>(),
        vec!["C".to_string()],
        "a relayed probe without a table changed C's table"
    );
    task_b.abort();
    task_c.abort();
}

#[tokio::test]
async fn a_relay_uses_the_new_socket_only_while_the_pod_is_ready() {
    use gossip::gossip_server::Gossip;

    let (addr_c, handler_c) = plain_node("C").await;
    let addr_b = SocketAddr::from((Ipv4Addr::LOCALHOST, 1));
    let (server, handler_b) = MeshServerBuilder::new("B".into(), addr_b, addr_b, vec![]).build();
    let relay = server.build_gossip_service();
    let members = MemberTable::new(Arc::clone(&handler_b.state), "B");
    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        ..node_state("C", SocketAddr::from((Ipv4Addr::LOCALHOST, 2)))
    };
    handler_b.state.write().insert("C".into(), leave.clone());
    let caller: ClusterState = Arc::new(RwLock::new(BTreeMap::from([
        (
            "A".into(),
            node_state("A", SocketAddr::from((Ipv4Addr::LOCALHOST, 3))),
        ),
        ("C".into(), leave.clone()),
    ])));
    MemberTable::new(Arc::clone(&caller), "A").pod_ready("C", addr_c.to_string());
    let target = {
        let table = caller.read();
        let (held, socket) = restart_targets(&table, "A").next().expect("Ready socket");
        NodeState {
            address: socket.to_owned(),
            ..held.clone()
        }
    };
    let probe = Probe::start(&target, &caller.read(), "A");
    let request = || {
        Request::new(GossipMessage {
            payload: Some(probe.relay_request()),
        })
    };
    let refused = relay
        .ping_server(request())
        .await
        .expect_err("unknown socket");
    assert_eq!(refused.code(), tonic::Code::NotFound);

    members.pod_ready("C", addr_c.to_string());
    let answer = relay
        .ping_server(request())
        .await
        .expect("known Ready socket");
    assert!(GossipController::record_relayed_answer(
        &caller,
        "A",
        &probe,
        &addr_b.to_string(),
        answer.get_ref(),
    ));
    assert_eq!(status_of(&caller.read()["C"]), NodeStatus::Alive);
    assert_eq!(caller.read()["C"].address, addr_c.to_string());
    assert_eq!(handler_b.state.read()["C"], leave);

    members.pod_not_ready_at("C", None);
    let refused = relay
        .ping_server(request())
        .await
        .expect_err("withdrawn socket");
    assert_eq!(refused.code(), tonic::Code::NotFound);
    handler_c.shutdown();
}

#[tokio::test]
async fn a_relayed_answer_from_a_stale_address_is_not_the_peers() {
    init();
    let (addr_b, handler_b) = plain_node("B").await;
    let (addr_c, handler_c) = plain_node("C").await;
    let (addr_x, handler_x) = plain_node("X").await;
    let stale = NodeState {
        status: NodeStatus::Suspected as i32,
        version: 3,
        ..node_state("C", addr_x)
    };
    let table: ClusterState = Arc::new(RwLock::new(BTreeMap::from([(
        "C".to_string(),
        stale.clone(),
    )])));
    let dialer = Dialer::new(None);
    handler_b
        .state
        .write()
        .insert("C".to_string(), stale.clone());

    let probe = Probe::start(&stale, &table.read(), "A");
    let answer = dialer
        .ping(&node_state("B", addr_b), Some(probe.relay_request()))
        .await
        .expect("B relayed the probe to the stale address");
    assert_eq!(
        answer.name, "X",
        "the node at the stale address answers as itself"
    );
    assert!(
        !GossipController::record_relayed_answer(&table, "A", &probe, &addr_b.to_string(), &answer),
        "X's answer was taken as C's"
    );
    {
        let table = table.read();
        let c = table.get("C").expect("the table still holds C");
        assert_eq!(
            (c.status, c.address.clone(), c.version),
            (NodeStatus::Suspected as i32, addr_x.to_string(), 3),
            "C's entry moved on X's answer"
        );
        assert!(!table.contains_key("X"), "X's answer entered the table");
    }

    let current = NodeState {
        address: addr_c.to_string(),
        ..stale
    };
    table.write().insert("C".to_string(), current.clone());
    handler_b
        .state
        .write()
        .insert("C".to_string(), current.clone());
    let probe = Probe::start(&current, &table.read(), "A");
    let answer = dialer
        .ping(&node_state("B", addr_b), Some(probe.relay_request()))
        .await
        .expect("B relayed the probe to C");
    assert!(
        GossipController::record_relayed_answer(&table, "A", &probe, &addr_b.to_string(), &answer),
        "C's own answer was refused"
    );
    assert_eq!(
        table.read()["C"],
        NodeState {
            status: NodeStatus::Alive as i32,
            ..current
        },
        "C's answer through B should restore the probed entry"
    );
    handler_b.shutdown();
    handler_c.shutdown();
    handler_x.shutdown();
}

#[tokio::test]
async fn two_members_that_cannot_reach_each_other_stay_alive_through_the_one_that_reaches_both() {
    init();
    install_crypto_provider();
    let certs = MtlsTestCerts::generate();
    let other_ca = MtlsTestCerts::generate();
    let both = certs.ca_cert_path.with_file_name("ca-both.pem");
    std::fs::write(
        &both,
        [
            std::fs::read(&certs.ca_cert_path).unwrap(),
            std::fs::read(&other_ca.ca_cert_path).unwrap(),
        ]
        .concat(),
    )
    .unwrap();
    let trusting_both = |member: &MtlsTestCerts| MTLSConfig {
        ca_cert_path: both.clone(),
        server_cert_path: member.node_cert_path.clone(),
        server_key_path: member.node_key_path.clone(),
        require_client_cert: true,
    };
    let ip: IpAddr = Ipv4Addr::LOCALHOST.into();
    let (addr_a, handler_a) = mtls_node_with("A", ip, Vec::new(), trusting_both(&other_ca)).await;
    let (addr_b, handler_b) = mtls_node_with("B", ip, vec![addr_a], trusting_both(&certs)).await;
    let (addr_c, handler_c) = mtls_node_with("C", ip, vec![addr_b], mtls_config(&certs)).await;

    // C reaches B before B's first round, which must still dial its join peer A.
    let c_first = gossip_message::Payload::Ping(Ping {
        state_sync: Some(StateSync {
            nodes: vec![node_state("C", addr_c)],
        }),
    });
    let c_to_b = handler_c
        .dialer
        .ping(&node_state("B", addr_b), Some(c_first))
        .await;
    assert!(c_to_b.is_ok(), "C did not reach B: {c_to_b:?}");

    // The bed: A and C refuse each other, B reaches both.
    let a_to_c = handler_a
        .dialer
        .ping(&node_state("C", addr_c), Some(probe()))
        .await;
    assert!(a_to_c.is_err(), "A reached C directly: {a_to_c:?}");
    let c_to_a = handler_c
        .dialer
        .ping(&node_state("A", addr_a), Some(probe()))
        .await;
    assert!(c_to_a.is_err(), "C reached A directly: {c_to_a:?}");
    for (name, addr) in [("A", addr_a), ("C", addr_c)] {
        let from_b = handler_b
            .dialer
            .ping(&node_state(name, addr), Some(probe()))
            .await;
        assert!(from_b.is_ok(), "B did not reach {name}: {from_b:?}");
    }

    let held = |member: &MeshServerHandler| -> Vec<String> {
        member.state.read().keys().cloned().collect()
    };
    wait_for(
        || {
            [&handler_a, &handler_b, &handler_c]
                .iter()
                .all(|handler| handler.state.read().len() == 3)
        },
        Duration::from_secs(20),
        std::fmt::from_fn(|f| {
            let [a, b, c] = [&handler_a, &handler_b, &handler_c].map(held);
            write!(
                f,
                "the three members know each other: A holds {a:?}, B holds {b:?}, C holds {c:?}"
            )
        }),
    )
    .await;

    let status_on = |holder: &MeshServerHandler, name: &str| {
        holder.state.read().get(name).map(|node| node.status)
    };
    let started = std::time::Instant::now();
    while started.elapsed() < Duration::from_secs(15) {
        for (holder, label, name) in [(&handler_a, "A", "C"), (&handler_c, "C", "A")] {
            let status = status_on(holder, name);
            assert_eq!(
                status,
                Some(NodeStatus::Alive as i32),
                "{label} holds {name} at status {status:?} after {:?} although B reaches {name}",
                started.elapsed()
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // Request the relay here so the loop cannot carry the suspicion through
    // B to C before C answers. Record C's answer over the newer suspicion.
    let peer = handler_a.state.read()["C"].clone();
    let probe = Probe::start(&peer, &handler_a.state.read(), "A");
    let answer = handler_a
        .dialer
        .ping(&node_state("B", addr_b), Some(probe.relay_request()))
        .await
        .expect("B relayed the probe to C");
    assert_eq!(
        (answer.name.as_str(), answer.status),
        ("C", NodeStatus::Alive as i32),
        "C's own answer through B"
    );
    {
        let mut table = handler_a.state.write();
        let entry = table.get_mut("C").expect("A holds C");
        entry.status = NodeStatus::Suspected as i32;
        entry.version += 1;
    }
    GossipController::record_in_table(&handler_a.state, "A", &probe, &answer);
    assert_eq!(
        status_on(&handler_a, "C"),
        Some(NodeStatus::Alive as i32),
        "A holds C Alive again once the relay's answer is recorded"
    );
    handler_a.shutdown();
    handler_b.shutdown();
    handler_c.shutdown();
}

async fn plain_node(name: &str) -> (SocketAddr, MeshServerHandler) {
    let (listener, addr) = bind_node().await;
    let (server, handler) =
        MeshServerBuilder::new(name.to_string(), addr, addr, Vec::new()).build();
    let prepared = server
        .prepare_with_listener(listener)
        .await
        .expect("prepare mesh node");
    let node_name = name.to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test node runs in the background for the duration of the assertion"
    )]
    tokio::spawn(async move {
        if let Err(e) = prepared.serve().await {
            tracing::error!("Mesh node {node_name} failed: {e}");
        }
    });
    wait_for_grpc_ping(&Dialer::new(None), name, addr).await;
    (addr, handler)
}

fn probe() -> gossip_message::Payload {
    gossip_message::Payload::Ping(Ping {
        state_sync: Some(StateSync { nodes: vec![] }),
    })
}

#[tokio::test]
async fn a_dialer_keeps_one_channel_per_peer_address() {
    init();
    let (addr_a, handler_a) = plain_node("A").await;
    let (addr_b, handler_b) = plain_node("B").await;
    let dialer = Dialer::new(None);

    dialer
        .ping(&node_state("A", addr_a), Some(probe()))
        .await
        .expect("A answers");
    dialer
        .ping(&node_state("A", addr_a), Some(probe()))
        .await
        .expect("A answers again");
    assert_eq!(
        dialer.channel_count(),
        1,
        "two dials of one address share one channel"
    );
    dialer
        .ping(&node_state("B", addr_b), Some(probe()))
        .await
        .expect("B answers");
    assert_eq!(
        dialer.channel_count(),
        2,
        "another address gets a channel of its own"
    );

    dialer.retain(|addr| *addr == addr_a);
    assert_eq!(
        dialer.channel_count(),
        1,
        "retain drops the channels of the addresses it refuses"
    );
    handler_a.shutdown();
    handler_b.shutdown();
}

#[tokio::test]
async fn a_node_joins_through_its_second_join_peer_when_the_first_is_dead() {
    init();
    let (_dead_socket, dead) = bind_non_listening();
    let (addr_a, handler_a) = plain_node("A").await;
    let (listener_b, addr_b) = bind_node().await;
    let handler_b = mesh_run!("B", listener_b, addr_b, vec![dead, addr_a]);

    wait_for(
        || handler_a.state.read().len() == 2 && handler_b.state.read().len() == 2,
        Duration::from_secs(20),
        "B joins A through its second join peer",
    )
    .await;
    handler_a.shutdown();
    handler_b.shutdown();
}

#[tokio::test]
async fn a_node_joins_a_peer_given_by_host_name() {
    init();
    let (addr_a, handler_a) = plain_node("A").await;
    let (listener_b, addr_b) = bind_node().await;
    let (server, handler_b) = MeshServerBuilder::new("B".into(), addr_b, addr_b, Vec::new())
        .with_init_peer_names(vec![format!("localhost:{}", addr_a.port())])
        .build();
    assert!(!handler_b.peers_sought(), "a join peer not dialed");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server bounded by handler shutdown"
    )]
    tokio::spawn(server.start_with_listener(listener_b));

    wait_for(
        || handler_a.state.read().len() == 2 && handler_b.state.read().len() == 2,
        Duration::from_secs(20),
        "B joins A by name",
    )
    .await;
    handler_a.shutdown();
    handler_b.shutdown();
}

struct SwitchableProxy {
    addr: SocketAddr,
    backend: watch::Sender<Option<SocketAddr>>,
    active: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl SwitchableProxy {
    async fn start() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (backend, _) = watch::channel(None);
        let active = Arc::new(AtomicUsize::new(0));
        let backend_task = backend.clone();
        let active_task = Arc::clone(&active);
        #[expect(
            clippy::disallowed_methods,
            reason = "test proxy holds the peer address bound across restarts and is aborted on drop"
        )]
        let task = tokio::spawn(async move {
            while let Ok((mut inbound, _)) = listener.accept().await {
                let mut backend_rx = backend_task.subscribe();
                let Some(target) = *backend_rx.borrow_and_update() else {
                    drop(inbound);
                    continue;
                };
                let active_conn = Arc::clone(&active_task);
                active_conn.fetch_add(1, Ordering::SeqCst);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "proxied connection bounded by peer EOF or proxy backend change"
                )]
                tokio::spawn(async move {
                    if let Ok(mut outbound) = tokio::net::TcpStream::connect(target).await {
                        tokio::select! {
                            _ = tokio::io::copy_bidirectional(&mut inbound, &mut outbound) => {}
                            _ = backend_rx.changed() => {}
                        }
                    }
                    active_conn.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        Self {
            addr,
            backend,
            active,
            task,
        }
    }

    fn point_to(&self, target: Option<SocketAddr>) {
        self.backend.send_replace(target);
    }

    async fn wait_idle(&self) {
        wait_for(
            || self.active.load(Ordering::SeqCst) == 0,
            Duration::from_secs(10),
            "switchable proxy closes previous generation connections",
        )
        .await;
    }
}

impl Drop for SwitchableProxy {
    fn drop(&mut self) {
        self.backend.send_replace(None);
        self.task.abort();
    }
}

#[tokio::test]
async fn a_peer_back_on_its_address_answers_through_the_kept_channel() {
    init();
    let proxy = SwitchableProxy::start().await;
    let addr = proxy.addr;
    let (addr_1, handler_1) = plain_node("A").await;
    proxy.point_to(Some(addr_1));

    let dialer = Dialer::new(None);
    dialer
        .ping(&node_state("A", addr), Some(probe()))
        .await
        .expect("the first life answers");

    proxy.point_to(None);
    handler_1.shutdown();
    proxy.wait_idle().await;

    let in_the_gap = dialer.ping(&node_state("A", addr), Some(probe())).await;
    assert!(
        in_the_gap.is_err(),
        "a dial into the gap answered: {in_the_gap:?}"
    );

    let (addr_2, handler_2) = plain_node("A").await;
    proxy.point_to(Some(addr_2));

    let mut answer = None;
    for _ in 0..50 {
        match dialer.ping(&node_state("A", addr), Some(probe())).await {
            Ok(update) => {
                answer = Some(update);
                break;
            }
            Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
        }
    }
    assert_eq!(
        answer.map(|update| update.name).as_deref(),
        Some("A"),
        "the second life never answered through the kept channel"
    );
    assert_eq!(
        dialer.channel_count(),
        1,
        "no second channel was made for the address"
    );
    handler_2.shutdown();
}

#[tokio::test]
async fn unusable_tls_material_fails_the_preparation_before_anything_serves() {
    init();
    install_crypto_provider();
    let certs = MtlsTestCerts::generate();
    std::fs::write(&certs.node_cert_path, "not a certificate\n").unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (server, _handler) = MeshServerBuilder::new("node".to_string(), addr, addr, Vec::new())
        .with_mtls(mtls_config(&certs))
        .build();

    let error = match server.prepare_with_listener(listener).await {
        Ok(_) => panic!("a mesh server was prepared from unusable TLS material"),
        Err(e) => format!("{e:#}"),
    };

    assert!(
        error.contains("mesh TLS material"),
        "the error does not say what is wrong: {error}"
    );
    assert!(
        std::net::TcpStream::connect(addr).is_err(),
        "the mesh port answers after the failed preparation"
    );
}

#[tokio::test]
async fn a_listener_on_another_address_fails_the_preparation() {
    init();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let other = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let configured = other.local_addr().unwrap();
    let (server, _handler) =
        MeshServerBuilder::new("node".to_string(), configured, configured, Vec::new()).build();

    let error = match server.prepare_with_listener(listener).await {
        Ok(_) => panic!("a mesh server was prepared on a listener bound elsewhere"),
        Err(e) => e.to_string(),
    };

    assert!(
        error.contains("mismatch"),
        "the error does not name the mismatch: {error}"
    );
}

#[tokio::test]
async fn watch_membership_advances_on_join_and_leave_and_stays_quiet_when_steady() {
    init();
    let (addr_a, handler_a) = plain_node("A").await;
    let mut watch_a = handler_a.watch_membership();

    let (listener_b, addr_b) = bind_node().await;
    let handler_b = mesh_run!("B", listener_b, addr_b, vec![addr_a]);
    let mut watch_b = handler_b.watch_membership();

    let budget = ROUND_PERIOD * 20;
    tokio::time::timeout(budget, async {
        loop {
            watch_a.changed().await.expect("watch open");
            if handler_a
                .state
                .read()
                .get("B")
                .is_some_and(|n| status_of(n) == NodeStatus::Alive)
            {
                break;
            }
        }
    })
    .await
    .expect("A sees B Alive via membership watch");

    wait_for(
        || {
            handler_b
                .state
                .read()
                .get("A")
                .is_some_and(|n| status_of(n) == NodeStatus::Alive)
        },
        budget,
        "B sees A Alive",
    )
    .await;

    let _ = watch_a.borrow_and_update();
    let _ = watch_b.borrow_and_update();
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert!(
        !watch_a.has_changed().expect("watch open"),
        "A's membership watch woke while steady"
    );
    assert!(
        !watch_b.has_changed().expect("watch open"),
        "B's membership watch woke while steady"
    );

    handler_b
        .graceful_shutdown()
        .await
        .expect("B leaves cleanly");
    assert!(
        watch_b.has_changed().expect("watch open"),
        "B's membership watch woke on its own leave"
    );
    tokio::time::timeout(budget, async {
        loop {
            watch_a.changed().await.expect("watch open");
            if handler_a
                .state
                .read()
                .get("B")
                .is_some_and(|n| status_of(n) == NodeStatus::Leaving)
            {
                break;
            }
        }
    })
    .await
    .expect("A sees B Leaving via membership watch");

    handler_a.shutdown();
}

// A hard stop closes the listener and streams at once, as a process exit does; the handler's
// `shutdown` leaves the listener draining open streams, which a probe meets as a wedge.
async fn hard_stoppable_member(
    name: &str,
    proxy: &SwitchableProxy,
    join_peer: SocketAddr,
) -> tokio::runtime::Runtime {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let (ready_tx, ready_rx) = oneshot::channel();
    let member_name = name.to_string();
    let advertise = proxy.addr;
    let backend = proxy.backend.clone();
    rt.spawn(async move {
        let (listener, bind_addr) = bind_node().await;
        backend.send_replace(Some(bind_addr));
        let _ = ready_tx.send(());
        let (server, _handler) =
            MeshServerBuilder::new(member_name.clone(), bind_addr, advertise, vec![join_peer])
                .build();
        if let Err(e) = server.start_with_listener(listener).await {
            tracing::error!("Mesh server {member_name} failed: {e}");
        }
    });
    ready_rx.await.expect("hard-stoppable member bound");
    wait_for_grpc_ping(&Dialer::new(None), name, proxy.addr).await;
    rt
}

#[tokio::test]
async fn watch_membership_advances_when_a_peer_crashes_without_leaving() {
    init();
    let budget = ROUND_PERIOD * 20;
    let (addr_a, handler_a) = plain_node("A").await;
    let mut watch_a = handler_a.watch_membership();

    let proxy_b = SwitchableProxy::start().await;
    let member_b = hard_stoppable_member("B", &proxy_b, addr_a).await;

    wait_for(
        || {
            handler_a
                .state
                .read()
                .get("B")
                .is_some_and(|n| status_of(n) == NodeStatus::Alive)
        },
        budget,
        "A sees B Alive",
    )
    .await;
    let _ = watch_a.borrow_and_update();

    proxy_b.point_to(None);
    member_b.shutdown_background();
    proxy_b.wait_idle().await;

    tokio::time::timeout(budget, async {
        loop {
            watch_a.changed().await.expect("watch open");
            if handler_a
                .state
                .read()
                .get("B")
                .is_some_and(|n| status_of(n) == NodeStatus::Down)
            {
                break;
            }
        }
    })
    .await
    .expect("A sees crashed B Down via membership watch");

    handler_a.shutdown();
}

#[tokio::test]
async fn shutdown_stops_the_serving_mesh_server() {
    init();
    let proxy = SwitchableProxy::start().await;
    let (listener, addr) = bind_node().await;
    proxy.point_to(Some(addr));
    let (server, handler) = MeshServerBuilder::new("A".to_string(), addr, addr, Vec::new()).build();
    let prepared = server
        .prepare_with_listener(listener)
        .await
        .expect("prepare mesh node");
    #[expect(
        clippy::disallowed_methods,
        reason = "serving task is awaited to completion after handler.shutdown()"
    )]
    let task = tokio::spawn(prepared.serve());
    let dialer = Dialer::new(None);
    wait_for_grpc_ping(&dialer, "A", proxy.addr).await;
    assert!(proxy.active.load(Ordering::SeqCst) >= 1);

    handler.shutdown();

    let result = tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .expect("mesh server task exits after handler.shutdown()")
        .expect("mesh server task does not panic");
    assert!(result.is_ok(), "mesh server exited with error: {result:?}");
    wait_for(
        || proxy.active.load(Ordering::SeqCst) == 0,
        Duration::from_secs(10),
        "the mesh server closes the dialer's connection after shutdown",
    )
    .await;
    drop(dialer);
}

#[tokio::test]
async fn watch_membership_advances_when_initial_peer_search_ends_without_a_peer() {
    init();
    let (_dead_socket, dead) = bind_non_listening();
    let (listener, addr) = bind_node().await;
    let handler = mesh_run!("solo", listener, addr, vec![dead]);
    assert!(!handler.peers_sought());
    assert_eq!(handler.bootstrap_fleet_size().map(NonZeroU32::get), Some(2));
    let mut watch = handler.watch_membership();

    tokio::time::timeout(ROUND_PERIOD * 20, async {
        while handler.bootstrap_fleet_size().is_some() {
            watch.changed().await.expect("watch open");
        }
    })
    .await
    .expect("watch woke once initial peer search finished");
    assert!(handler.peers_sought());
    assert_eq!(handler.bootstrap_fleet_size(), None);

    handler.shutdown();
}

#[test]
fn member_table_from_handler_notifies_membership_watch_only_on_changes() {
    let addr: SocketAddr = "127.0.0.1:39527".parse().expect("valid addr");
    let (_server, handler) = MeshServerBuilder::new("g1".into(), addr, addr, Vec::new()).build();
    let mut watch = handler.watch_membership();
    let table = handler.member_table();

    assert!(table.pod_ready("r2", "10.0.0.2:7000".into()).is_some());
    assert!(watch.has_changed().expect("watch open"));
    let _ = watch.borrow_and_update();

    assert!(table.pod_ready("r2", "10.0.0.2:7000".into()).is_none());
    assert!(!watch.has_changed().expect("watch open"));

    assert!(table.pod_deleted("r2").is_some());
    assert!(watch.has_changed().expect("watch open"));
}
