//! The acceptor's connection accounting, read the way an operator reads
//! it: the text of a Prometheus recorder installed for the test thread
//! (the gateway installs the same recorder type for the process), with
//! the mesh nodes on a current-thread runtime so every task of theirs
//! records into it.

use std::{future::Future, net::SocketAddr, time::Duration};

use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

use crate::{
    service::gossip::{gossip_client::GossipClient, StreamMessage},
    tests::test_utils::{bind_node, wait_for},
    transport::sync_stream::build_heartbeat,
    MeshServerBuilder, MeshServerHandler,
};

const PEER_GAUGE: &str = "router_mesh_peer_connections";

/// Runs `scenario` on a current-thread runtime under a Prometheus
/// recorder installed for this thread; the rendered text, the way
/// `/metrics` serves it, once the scenario is done.
fn metrics_of<F, Fut>(scenario: F) -> String
where
    F: FnOnce(PrometheusHandle) -> Fut,
    Fut: Future<Output = ()>,
{
    let (rendered, ()) = metrics_and_result_of(scenario);
    rendered
}

/// [`metrics_of`] for a scenario with a result of its own: the rendered
/// text and that result.
fn metrics_and_result_of<F, Fut, T>(scenario: F) -> (String, T)
where
    F: FnOnce(PrometheusHandle) -> Fut,
    Fut: Future<Output = T>,
{
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let result = metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        rt.block_on(scenario(handle.clone()))
    });
    (handle.render(), result)
}

/// The peer gauge's lines of a rendered scrape.
fn peer_gauge_lines(rendered: &str) -> Vec<&str> {
    rendered
        .lines()
        .filter(|line| line.starts_with(PEER_GAUGE))
        .collect()
}

/// A mesh node on an ephemeral loopback port, joining `init_peers`.
async fn node(name: &str, init_peers: Vec<SocketAddr>) -> (SocketAddr, MeshServerHandler) {
    let (listener, addr) = bind_node().await;
    let (server, handler) =
        MeshServerBuilder::new(name.to_string(), addr, addr, init_peers).build();
    #[expect(
        clippy::disallowed_methods,
        reason = "test node runs in the background for the duration of the assertion"
    )]
    tokio::spawn(async move {
        if let Err(e) = server.start_with_listener(listener).await {
            tracing::error!("Mesh node failed: {e}");
        }
    });
    (addr, handler)
}

/// Two members: A, the lower name, dials the sync stream; B accepts it
/// and records the peer gauge. The gauge appears under A's name and
/// under nothing else: no series with an empty `peer` for the time
/// before A's first frame named it.
#[test]
fn the_peer_gauge_carries_the_dialers_name_and_no_empty_label() {
    let rendered = metrics_of(|metrics| async move {
        let (addr_a, handler_a) = node("A", Vec::new()).await;
        let (_addr_b, handler_b) = node("B", vec![addr_a]).await;
        wait_for(
            || {
                peer_gauge_lines(&metrics.render())
                    .iter()
                    .any(|line| line.contains("peer=\"A\"") && line.ends_with(" 1"))
            },
            Duration::from_secs(20),
            "B accepts A's sync stream",
        )
        .await;
        handler_a.shutdown();
        handler_b.shutdown();
    });

    let lines = peer_gauge_lines(&rendered);
    assert!(
        !lines.iter().any(|line| line.contains("peer=\"\"")),
        "a peer series without a name: {lines:?}"
    );
}

/// A stream that closes before its first frame named the dialer was
/// never a peer connection: neither the gauge nor the reconnect count is
/// recorded for it, so no series with an empty `peer` is left behind.
#[test]
fn a_stream_closed_before_naming_its_peer_leaves_no_series() {
    let rendered = metrics_of(|_| async move {
        let (addr, handler) = node("A", Vec::new()).await;
        wait_for(
            || std::net::TcpStream::connect(addr).is_ok(),
            Duration::from_secs(5),
            "mesh listener started",
        )
        .await;
        let mut client = GossipClient::connect(format!("http://{addr}"))
            .await
            .expect("connect to the mesh listener");
        // An outbound stream that ends at once: the acceptor reads no
        // frame. Its response stream ends once its handler has run its
        // close path, which is what the assertion is about.
        let response = client
            .sync_stream(tokio_stream::iter(Vec::<StreamMessage>::new()))
            .await
            .expect("open the sync stream");
        let mut inbound = response.into_inner();
        tokio::time::timeout(Duration::from_secs(10), async {
            while inbound.next().await.is_some() {}
        })
        .await
        .expect("the acceptor closes its side of a stream the dialer ended");
        handler.shutdown();
    });

    assert!(
        !rendered.contains("peer=\"\""),
        "a series without a peer name:\n{rendered}"
    );
}

/// A stream whose dialer named itself and then ended: the acceptor's
/// series for that name reads 1 while the stream is open and 0 after,
/// the closed stream is counted under that name, and no series carries
/// an empty `peer` at any point.
#[test]
fn a_named_stream_that_closed_reads_zero_under_its_name() {
    let rendered = metrics_of(|_| async move {
        let (addr, handler) = node("A", Vec::new()).await;
        wait_for(
            || std::net::TcpStream::connect(addr).is_ok(),
            Duration::from_secs(5),
            "mesh listener started",
        )
        .await;
        let mut client = GossipClient::connect(format!("http://{addr}"))
            .await
            .expect("connect to the mesh listener");
        // One heartbeat naming the dialer, then the end of the stream.
        let response = client
            .sync_stream(tokio_stream::iter(vec![build_heartbeat(1, "probe")]))
            .await
            .expect("open the sync stream");
        let mut inbound = response.into_inner();
        tokio::time::timeout(Duration::from_secs(10), async {
            while inbound.next().await.is_some() {}
        })
        .await
        .expect("the acceptor closes its side of a stream the dialer ended");
        handler.shutdown();
    });

    assert!(
        rendered.contains("router_mesh_peer_connections{peer=\"probe\"} 0"),
        "the closed stream's series does not read 0 under its name:\n{rendered}"
    );
    assert!(
        rendered.contains("router_mesh_peer_reconnects_total{peer=\"probe\"} 1"),
        "the closed stream is not counted under its name:\n{rendered}"
    );
    assert!(
        !rendered.contains("peer=\"\""),
        "a series without a peer name:\n{rendered}"
    );
}

/// The peer gauge's line for `peer` in a rendered scrape.
fn peer_gauge_line(rendered: &str, peer: &str) -> Option<String> {
    let prefix = format!("{PEER_GAUGE}{{peer=\"{peer}\"}} ");
    rendered
        .lines()
        .find(|line| line.starts_with(&prefix))
        .map(str::to_owned)
}

/// Two accepted streams from one dialer overlap, as they do when the
/// dialer redials before the acceptor's handler of the old stream has
/// timed out: the gauge counts the open streams, so it reads 2 while
/// both are open and 1 once the first closed, not 0 while a stream is
/// live.
#[test]
fn overlapping_streams_of_one_dialer_add_up() {
    let (_, (while_both_open, after_first_closed)) = metrics_and_result_of(|metrics| async move {
        let (addr, handler) = node("A", Vec::new()).await;
        wait_for(
            || std::net::TcpStream::connect(addr).is_ok(),
            Duration::from_secs(5),
            "mesh listener started",
        )
        .await;
        let mut client = GossipClient::connect(format!("http://{addr}"))
            .await
            .expect("connect to the mesh listener");
        // Each stream names the dialer with one heartbeat; the acceptor's
        // answer to it is the sign that its handler learned the name.
        let mut open = Vec::new();
        for _ in 0..2 {
            let (tx, rx) = mpsc::channel::<StreamMessage>(4);
            let mut inbound = client
                .sync_stream(ReceiverStream::new(rx))
                .await
                .expect("open the sync stream")
                .into_inner();
            tx.send(build_heartbeat(1, "probe"))
                .await
                .expect("send the heartbeat");
            tokio::time::timeout(Duration::from_secs(10), inbound.next())
                .await
                .expect("the acceptor answers the heartbeat")
                .expect("a frame")
                .expect("a frame, not a status");
            open.push((tx, inbound));
        }
        let while_both_open = metrics.render();

        // The first stream ends; its response stream ends once the
        // acceptor's handler has run its close path.
        let (tx_first, mut inbound_first) = open.remove(0);
        drop(tx_first);
        tokio::time::timeout(Duration::from_secs(10), async {
            while inbound_first.next().await.is_some() {}
        })
        .await
        .expect("the acceptor closes its side of a stream the dialer ended");
        let after_first_closed = metrics.render();

        drop(open);
        handler.shutdown();
        (while_both_open, after_first_closed)
    });

    assert_eq!(
        peer_gauge_line(&after_first_closed, "probe").as_deref(),
        Some("router_mesh_peer_connections{peer=\"probe\"} 1"),
        "one stream is still open after the first closed:\n{after_first_closed}"
    );
    assert_eq!(
        peer_gauge_line(&while_both_open, "probe").as_deref(),
        Some("router_mesh_peer_connections{peer=\"probe\"} 2"),
        "two streams were open:\n{while_both_open}"
    );
}

/// A relay refuses an unknown name or a socket it does not know for that name.
#[tokio::test]
async fn a_ping_req_for_an_address_no_member_holds_dials_nothing() {
    use std::{
        collections::BTreeMap,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    use crate::service::gossip::{
        gossip_message::Payload, gossip_server::Gossip, GossipMessage, NodeState, PingReq,
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the named address");
    let named = listener.local_addr().expect("the named address");
    let accepted = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&accepted);
    #[expect(
        clippy::disallowed_methods,
        reason = "the listener lives for the duration of the case"
    )]
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            counted.fetch_add(1, Ordering::SeqCst);
            drop(stream);
        }
    });

    let member = NodeState {
        name: "member".to_string(),
        address: "127.0.0.1:1".to_string(),
        ..Default::default()
    };
    let state = Arc::new(parking_lot::RwLock::new(BTreeMap::from([(
        member.name.clone(),
        member,
    )])));
    let own: SocketAddr = "127.0.0.1:0".parse().expect("an address");
    let service = super::GossipService::new(state, own, own, "self");

    // A name no member holds, then the held member's name at another address.
    for name in ["elsewhere", "member"] {
        let ask = GossipMessage {
            payload: Some(Payload::PingReq(PingReq {
                node: Some(NodeState {
                    name: name.to_string(),
                    address: named.to_string(),
                    ..Default::default()
                }),
            })),
        };
        let answer = tokio::time::timeout(
            Duration::from_secs(10),
            service.ping_server(tonic::Request::new(ask)),
        )
        .await
        .expect("an answer inside the bound");
        let status = answer.expect_err("a refusal");
        assert_eq!(status.code(), tonic::Code::NotFound, "{name}");
    }
    assert_eq!(accepted.load(Ordering::SeqCst), 0);
}

/// A peer's table that names this node at a later version leaves the status
/// and address of this node's own entry as they stand and raises its version
/// one past the peer's; another member of the same table is still taken.
#[test]
fn a_peer_table_leaves_the_status_and_address_of_this_node_as_they_stand() {
    use std::{collections::BTreeMap, sync::Arc};

    use parking_lot::RwLock;

    use super::{ClusterState, GossipService, NodeState, NodeStatus};

    let address: SocketAddr = "127.0.0.1:39527".parse().unwrap();
    let own = NodeState {
        name: "node-a".to_string(),
        address: address.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        ..Default::default()
    };
    let state: ClusterState = Arc::new(RwLock::new(BTreeMap::from([(own.name.clone(), own)])));
    let service = GossipService::new(Arc::clone(&state), address, address, "node-a");

    let updated = service.merge_state(vec![
        NodeState {
            name: "node-a".to_string(),
            address: "127.0.0.1:1".to_string(),
            status: NodeStatus::Leaving as i32,
            version: 7,
            ..Default::default()
        },
        NodeState {
            name: "node-b".to_string(),
            address: "127.0.0.1:39528".to_string(),
            status: NodeStatus::Alive as i32,
            version: 1,
            ..Default::default()
        },
    ]);

    assert!(updated, "the other member joins");
    let table = state.read();
    let entry = &table["node-a"];
    assert_eq!(
        (entry.status, entry.version, entry.address.as_str()),
        (NodeStatus::Alive as i32, 8, "127.0.0.1:39527")
    );
    assert!(table.contains_key("node-b"));
}

/// A node a peer suspected once answers with its own entry one version past
/// the peer's, so the peer holds it `Alive` again, and its leave goes out
/// above that version too, so the peer takes its `Leaving`.
#[tokio::test(start_paused = true)]
async fn a_peer_that_suspected_this_node_takes_its_entry_and_its_leave() {
    use std::sync::Arc;

    use super::{GossipService, NodeState, NodeStatus};

    let address: SocketAddr = "127.0.0.1:39529".parse().unwrap();
    let peer_address: SocketAddr = "127.0.0.1:39530".parse().unwrap();
    let (_node_server, node) =
        MeshServerBuilder::new("node-a".to_string(), address, address, Vec::new()).build();
    let (_peer_server, peer) =
        MeshServerBuilder::new("node-b".to_string(), peer_address, peer_address, Vec::new())
            .build();
    let node_service = GossipService::new(Arc::clone(&node.state), address, address, "node-a");
    let peer_service = GossipService::new(
        Arc::clone(&peer.state),
        peer_address,
        peer_address,
        "node-b",
    );

    // One failed probe: the peer holds node-a `Suspected` one version up, and
    // node-a takes a table of the peer that says so.
    let suspected = NodeState {
        name: "node-a".to_string(),
        address: address.to_string(),
        status: NodeStatus::Suspected as i32,
        version: 2,
        ..Default::default()
    };
    peer_service.merge_state(vec![suspected.clone()]);
    node_service.merge_state(vec![suspected]);

    let own = node.state.read()["node-a"].clone();
    peer_service.merge_state(vec![own]);
    let on_peer = peer.state.read()["node-a"].clone();
    assert_eq!(
        (on_peer.status, on_peer.version),
        (NodeStatus::Alive as i32, 3)
    );

    node.graceful_shutdown().await.expect("node-a leaves");
    let leaving = node.state.read()["node-a"].clone();
    peer_service.merge_state(vec![leaving]);
    let on_peer = peer.state.read()["node-a"].clone();
    assert_eq!(
        (on_peer.status, on_peer.version),
        (NodeStatus::Leaving as i32, 4)
    );
}

/// A member that missed a node's leave and then probed the stopped node
/// holds it `Suspected` at the version the node wrote `Leaving` at. The
/// two entries meet in either order, and the member holds `Leaving`. A
/// member held `Alive` at that version keeps it: the leave takes the place
/// of a suspicion alone.
#[test]
fn a_leave_beats_a_suspicion_at_the_same_version_in_either_order() {
    use std::{collections::BTreeMap, sync::Arc};

    use parking_lot::RwLock;

    use super::{status_of, ClusterState, GossipService, NodeState, NodeStatus};

    let address: SocketAddr = "127.0.0.1:39531".parse().unwrap();
    let node_d = |status: NodeStatus| NodeState {
        name: "node-d".to_string(),
        address: "127.0.0.1:39532".to_string(),
        status: status as i32,
        version: 2,
        ..Default::default()
    };
    let kept = [
        (NodeStatus::Suspected, NodeStatus::Leaving),
        (NodeStatus::Leaving, NodeStatus::Suspected),
        (NodeStatus::Alive, NodeStatus::Leaving),
    ]
    .map(|(held, incoming)| {
        let state: ClusterState = Arc::new(RwLock::new(BTreeMap::from([(
            "node-d".to_string(),
            node_d(held),
        )])));
        let service = GossipService::new(Arc::clone(&state), address, address, "node-a");
        service.merge_state(vec![node_d(incoming)]);
        let entry = state.read()["node-d"].clone();
        (status_of(&entry), entry.version)
    });

    assert_eq!(
        kept,
        [
            (NodeStatus::Leaving, 2),
            (NodeStatus::Leaving, 2),
            (NodeStatus::Alive, 2)
        ],
        "held Suspected, then took Leaving; held Leaving or Alive, kept it"
    );
}

/// A peer's watch of pods takes no member's word from a reader at the
/// address the word holds, whatever version the watch has reached.
#[test]
fn a_peers_watch_takes_no_members_word_at_its_address() {
    use std::{collections::BTreeMap, sync::Arc};

    use super::{ClusterState, GossipService, NodeState, NodeStatus};
    use crate::service::{write_member, Write};

    let address: SocketAddr = "127.0.0.1:39534".parse().unwrap();
    let word = NodeState {
        name: "r1".to_string(),
        address: "10.1.0.1:7100".to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        ..Default::default()
    };
    let mut watched = BTreeMap::new();
    for _ in 0..2 {
        let address = word.address.clone();
        write_member(
            &mut watched,
            "w",
            Write::Ready {
                name: "r1",
                address,
            },
        );
    }
    let reader: ClusterState = Arc::default();
    reader.write().insert("r1".into(), word.clone());
    let service = GossipService::new(Arc::clone(&reader), address, address, "m");
    service.merge_state(watched.into_values().collect());
    assert_eq!(reader.read()["r1"], word);
}

/// A gateway is one live member in a reader's table by its own word, and
/// none once it is gone, whatever its name beside its pod's and whether a
/// peer's watch of pods wrote its pod first: the member's own word replaces
/// the watch's, and the watch never writes over its live word at its pod's
/// address.
#[test]
fn a_gateway_is_one_member_by_its_own_word_whoever_wrote_it_first() {
    use std::{collections::HashSet, sync::Arc};

    use super::{ClusterState, GossipService, NodeState, NodeStatus};
    use crate::{
        is_discovered,
        service::{write_member, Write},
    };

    let address: SocketAddr = "127.0.0.1:39533".parse().unwrap();
    let entry = |name: &str, address: &str| NodeState {
        name: name.to_string(),
        address: address.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        ..Default::default()
    };
    // The watch's word for the gateway's pod `r1`, as `apply_router_event`
    // writes it for a ready pod.
    let watch = |table: &ClusterState| {
        let address = "10.1.0.1:7100".to_string();
        write_member(
            &mut table.write(),
            "w",
            Write::Ready {
                name: "r1",
                address,
            },
        );
    };
    let gone = |table: &ClusterState, name: &str| {
        if let Some(held) = table.write().get_mut(name) {
            held.status = NodeStatus::Down as i32;
            held.version += 1;
        }
    };
    for name in ["r1", "Mesh_ab"] {
        for watch_first in [true, false] {
            let case = format!("named {name}, the watch first: {watch_first}");
            let own = entry(name, "10.1.0.1:7100");
            let watcher: ClusterState = Arc::default();
            watcher
                .write()
                .insert("w".into(), entry("w", "10.1.0.2:7100"));
            let reader: ClusterState = Arc::default();
            reader
                .write()
                .insert("m".into(), entry("m", "10.1.0.3:7100"));
            let at_watcher = GossipService::new(Arc::clone(&watcher), address, address, "w");
            let at_reader = GossipService::new(Arc::clone(&reader), address, address, "m");
            let watchers_table = || watcher.read().values().cloned().collect::<Vec<_>>();
            if watch_first {
                watch(&watcher);
                at_reader.merge_state(watchers_table());
            }
            at_watcher.merge_state(vec![own.clone()]);
            at_reader.merge_state(vec![own.clone()]);
            watch(&watcher);
            at_reader.merge_state(watchers_table());

            let live = |own_word: bool| {
                let table = reader.read();
                let others = table
                    .values()
                    .filter(|node| !["w", "m"].contains(&&*node.name));
                let live = others.filter(|node| {
                    let status = node.status;
                    status == NodeStatus::Alive as i32 || status == NodeStatus::Suspected as i32
                });
                let by = live.filter(|node| is_discovered(node) != own_word);
                by.map(|node| node.address.clone()).collect::<HashSet<_>>()
            };
            assert_eq!(live(true), HashSet::from([own.address.clone()]), "{case}");

            gone(&watcher, "r1");
            gone(&reader, name);
            at_reader.merge_state(watchers_table());
            assert!(
                live(true).is_empty() && live(false).is_empty(),
                "{case}: gone"
            );
        }
    }
}

/// The rule of `Write`, row by row, each writer through its own entry point.
mod membership_rule {
    use std::{collections::BTreeMap, net::SocketAddr, sync::Arc};

    use super::super::{ClusterState, GossipService, NodeState, NodeStatus, NodeUpdate};
    use crate::{
        gossip_controller::GossipController,
        service::{restart_targets, write_member, MemberTable, Probe, Write, DISCOVERED},
        MeshServerBuilder,
    };

    const POD: &str = "10.1.0.1:7100";
    const ELSEWHERE: &str = "10.1.0.2:7100";
    const OWN: &str = "10.9.0.9:7100";
    const ANOTHER_POD: &str = "10.1.0.3:7100";
    const MOVED: &str = "10.1.0.4:7100";

    fn entry(name: &str, address: &str, status: NodeStatus, mark: Option<&str>) -> NodeState {
        let metadata = mark.map(|name| (DISCOVERED.to_string(), name.as_bytes().to_vec()));
        NodeState {
            name: name.to_string(),
            address: address.to_string(),
            status: status as i32,
            version: 5,
            metadata: metadata.into_iter().collect(),
        }
    }

    fn table(entries: &[&NodeState]) -> ClusterState {
        let entries = entries
            .iter()
            .map(|entry| (entry.name.clone(), (*entry).clone()));
        Arc::new(parking_lot::RwLock::new(
            entries.collect::<BTreeMap<_, _>>(),
        ))
    }

    /// `node`'s gossip service, which merges a peer's table into `state`.
    fn gossip(state: &ClusterState, node: &str) -> GossipService {
        let address: SocketAddr = "127.0.0.1:39536".parse().unwrap();
        GossipService::new(Arc::clone(state), address, address, node)
    }

    fn answer(name: &str, address: &str, status: NodeStatus) -> NodeUpdate {
        NodeUpdate {
            name: name.to_string(),
            address: address.to_string(),
            status: status as i32,
        }
    }

    /// The peer's entry after `write` acts on a Ready pod at version 5.
    fn peers_entry(write: impl Fn(&ClusterState, &NodeState)) -> NodeState {
        let pod = entry("r1", POD, NodeStatus::Alive, Some(""));
        let peer = table(&[&pod]);
        write(&peer, &pod);
        let written = peer.read()["r1"].clone();
        written
    }

    #[test]
    fn a_restart_at_version_one_needs_a_fresh_answer_to_advance_past_a_departure() {
        use NodeStatus::{Alive, Down, Leaving};

        let own = entry("m", OWN, Alive, None);
        for (status, socket) in [(Down, POD), (Down, ELSEWHERE), (Leaving, ELSEWHERE)] {
            for relayed in [false, true] {
                let departed = NodeState {
                    version: 3,
                    ..entry("r1", POD, status, None)
                };
                let state = table(&[&own, &departed]);
                let seed = gossip(&state, "m");
                let restarted = NodeState {
                    version: 1,
                    ..entry("r1", socket, Alive, None)
                };
                assert!(!seed.merge_state(vec![restarted]));
                assert_eq!(state.read()["r1"], departed);
                let target = {
                    let held = state.read();
                    let (member, address) = restart_targets(&held, "m")
                        .next()
                        .expect("a low version supplies a socket to probe");
                    assert_eq!(address, socket);
                    NodeState {
                        address: address.to_owned(),
                        ..member.clone()
                    }
                };
                assert!(Probe::can_relay(&state.read(), "m", &target));
                let probe = Probe::start(&target, &state.read(), "m");
                let reply = answer("r1", socket, Alive);
                if relayed {
                    assert!(GossipController::record_relayed_answer(
                        &state, "m", &probe, OWN, &reply,
                    ));
                } else {
                    GossipController::record_in_table(&state, "m", &probe, &reply)
                        .expect("the restarted member answered");
                }
                let expected = NodeState {
                    version: 4,
                    ..entry("r1", socket, Alive, None)
                };
                assert_eq!(
                    state.read()["r1"],
                    expected,
                    "{status:?}, relayed={relayed}"
                );
                assert_eq!(state.read()["m"], own);
                if status == Down {
                    let peer = table(&[&departed]);
                    gossip(&peer, "reader")
                        .merge_state(Probe::state_sync(&state.read(), "m").nodes);
                    assert_eq!(peer.read()["r1"], expected);
                }
            }
        }
    }

    #[test]
    fn a_confirmed_target_can_restore_another_name_only_while_its_socket_stays_current() {
        use NodeStatus::{Alive, Down, Leaving};

        let target = entry("old", POD, Alive, None);
        let moved = NodeState {
            version: 6,
            ..entry("old", ELSEWHERE, Alive, None)
        };
        let returned = NodeState {
            version: 7,
            ..target.clone()
        };
        for (during, accepted) in [
            (vec![moved.clone()], false),
            (vec![moved, returned], false),
            (vec![], true),
        ] {
            for status in [Leaving, Down] {
                let departed = entry("r1", ELSEWHERE, status, None);
                let state = table(&[&entry("m", OWN, Alive, None), &departed, &target]);
                let pending = Probe::start(&target, &state.read(), "m");
                gossip(&state, "m").merge_state(during.clone());
                let reply = answer("r1", POD, Alive);
                let recorded = GossipController::record_in_table(&state, "m", &pending, &reply);
                assert_eq!(recorded.is_some(), accepted, "{status:?}, {during:?}");
                if accepted {
                    let held = state.read();
                    assert_eq!((held["r1"].status(), held["r1"].version), (Alive, 6));
                    assert_eq!(held["old"].status(), Down);
                } else {
                    assert_eq!(state.read()["r1"], departed);
                    assert_eq!(&state.read()["old"], during.last().expect("moved target"));
                }
            }
        }
    }

    #[test]
    fn an_answer_cannot_move_a_member_that_changed_during_the_dial() {
        use NodeStatus::{Alive, Down, Leaving, Suspected};

        let pod = entry("pod", POD, Alive, Some(""));
        let seed = entry("init_peer", POD, Suspected, None);
        let member = entry("r1", ELSEWHERE, Alive, None);
        let moved = NodeState {
            version: 6,
            ..entry("r1", "10.1.0.3:7100", Alive, None)
        };
        let down = NodeState {
            version: 6,
            ..entry("r1", ELSEWHERE, Down, None)
        };
        let restarted = NodeState {
            version: 7,
            ..member.clone()
        };
        for (before, during) in [
            (None, vec![moved.clone()]),
            (Some(&member), vec![moved.clone()]),
            (Some(&member), vec![down.clone(), restarted.clone()]),
            (Some(&down), vec![restarted]),
        ] {
            for join in [false, true] {
                for relayed in [false, true] {
                    for status in [Alive, Leaving] {
                        let state = table(&[&entry("m", OWN, Alive, None), &pod]);
                        if let Some(before) = before {
                            state.write().insert("r1".into(), before.clone());
                        }
                        let probe = if join {
                            Probe::join(&seed, &state.read())
                        } else {
                            Probe::start(&pod, &state.read(), "m")
                        };
                        gossip(&state, "m").merge_state(during.clone());
                        let latest = during.last().expect("gossip update");
                        assert_eq!(&state.read()["r1"], latest);
                        let reply = answer("r1", ELSEWHERE, status);
                        if relayed {
                            GossipController::record_relayed_answer(
                                &state, "m", &probe, OWN, &reply,
                            );
                        } else {
                            assert!(
                                GossipController::record_in_table(&state, "m", &probe, &reply)
                                    .is_none()
                            );
                        }
                        assert_eq!(&state.read()["r1"], latest, "{during:?}, {status:?}");
                        assert_eq!(
                            state.read()["pod"],
                            pod,
                            "a refused answer retires no alias"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn moving_away_and_back_invalidates_direct_and_alias_probes() {
        use NodeStatus::Alive;

        let pod = entry("pod", "10.1.0.3:7100", Alive, Some(""));
        let member = entry("r1", POD, Alive, None);
        for target in [&member, &pod] {
            let state = table(&[&entry("m", OWN, Alive, None), &pod, &member]);
            let pending = Probe::start(target, &state.read(), "m");
            for socket in [ELSEWHERE, POD] {
                let current = state.read()["r1"].clone();
                let probe = Probe::start(&current, &state.read(), "m");
                let reply = answer("r1", socket, Alive);
                GossipController::record_in_table(&state, "m", &probe, &reply)
                    .expect("the member announced its move");
            }
            let late = answer("r1", ELSEWHERE, Alive);
            assert!(GossipController::record_in_table(&state, "m", &pending, &late).is_none());
            let held = state.read();
            assert_eq!(held["r1"].address, POD);
            assert_eq!(held["r1"].version, 7);
            assert_eq!(held["pod"], pod);
        }
    }

    #[test]
    fn a_new_pod_socket_reaches_other_peers_only_after_its_member_answers() {
        use NodeStatus::Alive;

        let own = entry("m", OWN, Alive, None);
        let state = table(&[&own]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let (_, pod) = members.pod_ready("r1", POD.into()).expect("discovery");
        let probe = Probe::start(&pod, &state.read(), "m");
        let reply = answer("r1", ELSEWHERE, Alive);
        let confirmed = GossipController::record_in_table(&state, "m", &probe, &reply)
            .expect("confirmed at the advertised socket");
        let reader = table(&[&confirmed]);
        let moved = "10.1.0.3:7100";
        for (socket, pending) in [(POD, None), (POD, None), (moved, Some(moved))] {
            assert!(members.pod_ready("r1", socket.into()).is_none());
            let sent = Probe::state_sync(&state.read(), "m");
            gossip(&reader, "reader").merge_state(sent.nodes);
            assert_eq!(state.read()["r1"], confirmed);
            assert_eq!(reader.read()["r1"], confirmed);
            let held = state.read();
            let next = restart_targets(&held, "m").next().map(|(_, addr)| addr);
            assert_eq!(next, pending);
        }
        let target = NodeState {
            address: moved.into(),
            ..confirmed.clone()
        };
        let probe = Probe::start(&target, &state.read(), "m");
        let reply = answer("r1", moved, Alive);
        let updated = GossipController::record_in_table(&state, "m", &probe, &reply)
            .expect("the member confirmed its move");
        assert_eq!(updated.address, moved);
        assert_eq!(updated.version, confirmed.version + 1);
        assert!(!crate::is_discovered(&updated));
        let sent = Probe::state_sync(&state.read(), "m");
        gossip(&reader, "reader").merge_state(sent.nodes);
        assert_eq!(reader.read()["r1"], updated);
    }

    #[derive(Clone, Copy, Debug)]
    enum ProbeWriter {
        Ready,
        Before,
        After,
        Relayed,
        Alias,
    }

    #[test]
    fn only_a_probe_started_after_the_departure_can_restore_a_member() {
        use NodeStatus::{Alive, Down, Leaving};
        use ProbeWriter::{After, Alias, Before, Ready, Relayed};

        let word = |status| entry("r1", POD, status, None);
        let ready = |version| NodeState {
            version,
            ..entry("r1", POD, Alive, Some(""))
        };
        let live = |version| NodeState {
            version,
            ..entry("r1", ELSEWHERE, Alive, None)
        };
        let writers = [Ready, Before, After, Relayed, Alias];
        let cases = [
            (
                Some(Alive),
                [word(Alive), word(Alive), live(6), live(6), live(6)],
            ),
            (
                Some(Leaving),
                [word(Leaving), word(Leaving), live(6), live(6), live(6)],
            ),
            (
                Some(Down),
                [ready(6), word(Down), live(6), live(6), live(6)],
            ),
            (None, [ready(1), live(1), live(1), live(1), live(1)]),
        ];
        let reply = answer("r1", ELSEWHERE, Alive);
        let mut wrong = Vec::new();
        for (held, expected) in cases {
            for (writer, want) in writers.into_iter().zip(expected) {
                let state = table(&[&entry("m", OWN, Alive, None)]);
                let members = MemberTable::new(Arc::clone(&state), "m");
                let earlier = if held.is_some() {
                    let earlier = NodeState {
                        version: 4,
                        ..word(Alive)
                    };
                    gossip(&state, "m").merge_state(vec![earlier.clone()]);
                    earlier
                } else {
                    entry("init_peer", POD, NodeStatus::Suspected, None)
                };
                let early = if held.is_some() {
                    Probe::start(&earlier, &state.read(), "m")
                } else {
                    Probe::join(&earlier, &state.read())
                };
                if let Some(status) = held {
                    gossip(&state, "m").merge_state(vec![word(status)]);
                }
                match writer {
                    Ready => {
                        members.pod_ready("r1", POD.to_string());
                    }
                    Before => {
                        GossipController::record_in_table(&state, "m", &early, &reply);
                    }
                    After | Relayed | Alias => {
                        // A Ready event supplies the socket for a probe after a leave.
                        let (name, socket) = if matches!(writer, Alias) {
                            ("pod", "10.1.0.3:7100")
                        } else {
                            ("r1", POD)
                        };
                        members.pod_ready(name, socket.to_string());
                        let target = state.read()[name].clone();
                        let probe = Probe::start(&target, &state.read(), "m");
                        if matches!(writer, Relayed) {
                            assert!(GossipController::record_relayed_answer(
                                &state, "m", &probe, OWN, &reply,
                            ));
                        } else {
                            GossipController::record_in_table(&state, "m", &probe, &reply);
                        }
                    }
                }
                let got = state.read().get("r1").cloned();
                if got.as_ref() != Some(&want) {
                    wrong.push(format!("{held:?} / {writer:?}: {got:?}, expected {want:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn an_alias_stays_probeable_while_its_member_answers_leaving() {
        use NodeStatus::{Alive, Down, Leaving};

        let pod = entry("r1", POD, Alive, Some(""));
        let state = table(&[&entry("m", OWN, Alive, None), &pod]);
        let probe = Probe::start(&pod, &state.read(), "m");
        let draining = answer("Mesh_ab", ELSEWHERE, Leaving);
        GossipController::record_in_table(&state, "m", &probe, &draining);
        assert_eq!(state.read()["Mesh_ab"].status, Leaving as i32);
        assert_eq!(state.read()["r1"], pod);

        let retry = Probe::start(&pod, &state.read(), "m");
        let restarted = answer("Mesh_ab", ELSEWHERE, Alive);
        GossipController::record_in_table(&state, "m", &retry, &restarted);
        assert_eq!(state.read()["Mesh_ab"].status, Alive as i32);
        assert_eq!(state.read()["r1"].status, Down as i32);
    }

    #[test]
    fn an_alias_survives_a_leave_during_the_probe_until_a_fresh_answer() {
        use NodeStatus::{Alive, Down, Leaving};

        let pod = entry("r1", POD, Alive, Some(""));
        let leave = entry("Mesh_ab", ELSEWHERE, Leaving, None);
        let reply = answer("Mesh_ab", ELSEWHERE, Alive);
        for relayed in [false, true] {
            let state = table(&[&entry("m", OWN, Alive, None), &pod]);
            let record = |probe: &Probe<'_>| {
                if relayed {
                    assert!(GossipController::record_relayed_answer(
                        &state, "m", probe, OWN, &reply,
                    ));
                } else {
                    GossipController::record_in_table(&state, "m", probe, &reply);
                }
            };
            let pending = Probe::start(&pod, &state.read(), "m");
            gossip(&state, "m").merge_state(vec![leave.clone()]);
            record(&pending);
            assert_eq!(state.read()["Mesh_ab"], leave);
            assert_eq!(state.read()["r1"], pod);

            let fresh = Probe::start(&pod, &state.read(), "m");
            record(&fresh);
            let member = NodeState {
                version: 6,
                ..entry("Mesh_ab", ELSEWHERE, Alive, None)
            };
            let alias = NodeState {
                version: 6,
                ..entry("r1", POD, Down, Some("Mesh_ab"))
            };
            assert_eq!(state.read()["Mesh_ab"], member);
            assert_eq!(state.read()["r1"], alias);

            let next = NodeState {
                version: 7,
                ..leave.clone()
            };
            gossip(&state, "m").merge_state(vec![next.clone()]);
            record(&fresh);
            assert_eq!(state.read()["Mesh_ab"], next);
        }
    }

    /// Each `w` marks a changed entry in the order of `held`.
    #[test]
    fn each_writer_moves_only_the_held_entries_its_row_names() {
        use NodeStatus::{Alive, Down, Leaving, Suspected};

        let held = [
            Some(entry("r1", POD, Alive, None)),
            Some(entry("r1", POD, Suspected, None)),
            Some(entry("r1", POD, Leaving, None)),
            Some(entry("r1", POD, Down, None)),
            Some(entry("r1", POD, Alive, Some(""))),
            Some(entry("r1", POD, Suspected, Some(""))),
            Some(entry("r1", POD, Down, Some(""))),
            Some(entry("r1", POD, Down, Some("Mesh_ab"))),
            None,
        ];
        let merged = |incoming: NodeState| {
            move |state: &ClusterState, _: Option<&NodeState>| {
                gossip(state, "m").merge_state(vec![incoming.clone()]);
            }
        };
        let versioned = |status, version, mark| NodeState {
            version,
            ..entry("r1", POD, status, mark)
        };
        let verdict = |status, mark| {
            let probed = entry("r1", POD, status, mark);
            GossipController::probe_verdict(&probed, &probed).expect("a verdict")
        };
        let members = |state: &ClusterState| MemberTable::new(Arc::clone(state), "m");
        let seen_ready_at = |address: &'static str| {
            move |state: &ClusterState, held: Option<&NodeState>| {
                members(state).pod_ready("r1", address.to_string());
                let mut table = state.write();
                match held {
                    Some(held) => table.insert("r1".to_string(), held.clone()),
                    None => table.remove("r1"),
                };
            }
        };
        let ended = |seen: Option<&'static str>, end: fn(&MemberTable)| {
            move |state: &ClusterState, held: Option<&NodeState>| {
                if let Some(address) = seen {
                    seen_ready_at(address)(state, held);
                }
                end(&members(state));
            }
        };
        let deleted: fn(&MemberTable) = |members| drop(members.pod_deleted("r1"));
        let replaced: fn(&MemberTable) = |members| drop(members.pod_replaced("r1"));
        let peers_ready = |address: &'static str| {
            peers_entry(|peer, _| {
                MemberTable::new(Arc::clone(peer), "p").pod_ready("r1", address.to_string());
            })
        };
        let peers_retirement = peers_entry(|peer, pod| {
            let answered = answer("Mesh_ab", POD, Alive);
            let probe = Probe::start(pod, &peer.read(), "p");
            GossipController::record_in_table(peer, "p", &probe, &answered);
        });
        let reply = |name: &'static str, status| {
            move |state: &ClusterState, held: Option<&NodeState>| {
                let seed = entry("init_peer", POD, Suspected, None);
                if held.is_some_and(|node| node.status() == Leaving) {
                    assert!(members(state).pod_ready("r1", POD.to_owned()).is_none());
                }
                let probe = match held {
                    Some(member) if member.status() != Down => {
                        Probe::start(member, &state.read(), "m")
                    }
                    _ => Probe::join(&seed, &state.read()),
                };
                GossipController::record_in_table(state, "m", &probe, &answer(name, POD, status));
            }
        };
        type Writer<'a> = Box<dyn Fn(&ClusterState, Option<&NodeState>) + 'a>;
        let rows: Vec<(&str, Writer<'_>, &str)> = vec![
            (
                "a peer's word, later",
                Box::new(merged(versioned(Alive, 6, None))),
                "ww-wwwwww",
            ),
            (
                "a peer's word, same version",
                Box::new(merged(versioned(Alive, 5, None))),
                "----wwwww",
            ),
            (
                "a peer's leave, same version",
                Box::new(merged(versioned(Leaving, 5, None))),
                "-w--wwwww",
            ),
            (
                "a peer's word, earlier",
                Box::new(merged(versioned(Alive, 4, None))),
                "--------w",
            ),
            (
                "a peer's verdict on a ready pod",
                Box::new(merged(verdict(Alive, Some("")))),
                "ww-wwwwww",
            ),
            (
                "a peer's Down verdict on a word",
                Box::new(merged(verdict(Suspected, None))),
                "ww-wwwwww",
            ),
            (
                "a peer's ready pod",
                Box::new(merged(peers_ready(POD))),
                "---wwwwww",
            ),
            (
                "a peer's ready pod elsewhere",
                Box::new(merged(peers_ready(ELSEWHERE))),
                "---wwwwww",
            ),
            (
                "a peer's retirement",
                Box::new(merged(peers_retirement)),
                "ww-wwwwww",
            ),
            (
                "a ready pod",
                Box::new(|state: &ClusterState, _: Option<&NodeState>| {
                    members(state).pod_ready("r1", POD.to_string());
                }),
                "---wwwwww",
            ),
            (
                "a ready pod elsewhere",
                Box::new(|state: &ClusterState, _: Option<&NodeState>| {
                    members(state).pod_ready("r1", ELSEWHERE.to_string());
                }),
                "---wwwwww",
            ),
            ("a deleted pod", Box::new(ended(None, deleted)), "ww--ww-w-"),
            (
                "a deleted pod seen ready here",
                Box::new(ended(Some(POD), deleted)),
                "ww--ww-w-",
            ),
            (
                "a deleted pod seen ready elsewhere",
                Box::new(ended(Some(ELSEWHERE), deleted)),
                "ww-----w-",
            ),
            (
                "a replacement pod",
                Box::new(ended(None, replaced)),
                "----ww-w-",
            ),
            (
                "a replacement pod seen ready elsewhere",
                Box::new(ended(Some(ELSEWHERE), replaced)),
                "-------w-",
            ),
            (
                "a pod not ready",
                Box::new(|state: &ClusterState, _: Option<&NodeState>| {
                    members(state).pod_not_ready("r1", None);
                }),
                "w---w----",
            ),
            (
                "a probe's answer",
                Box::new(reply("r1", Alive)),
                "-wwwwwwww",
            ),
            (
                "a probe's leave",
                Box::new(reply("r1", Leaving)),
                "ww-wwwwww",
            ),
            (
                "a retirement",
                Box::new(reply("Mesh_ab", Alive)),
                "ww--ww---",
            ),
        ];
        let own = entry("m", OWN, Alive, None);
        let mut wrong = Vec::new();
        for (writer, write, expected) in rows {
            let moved: String = held
                .iter()
                .map(|held| {
                    let state = table(&[&own]);
                    if let Some(held) = held {
                        state.write().insert("r1".to_string(), held.clone());
                    }
                    write(&state, held.as_ref());
                    if state.read().get("r1") == held.as_ref() {
                        '-'
                    } else {
                        'w'
                    }
                })
                .collect();
            if moved != expected {
                wrong.push(format!("{writer}: {moved}, not {expected}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A ready pod at a retired alias's address is probed again unless the
    /// alias's member is live.
    #[test]
    fn a_ready_pod_replaces_an_alias_only_when_its_member_is_gone() {
        use NodeStatus::{Alive, Down, Leaving, Suspected};

        let alias = entry("r1", POD, Down, Some("Mesh_ab"));
        let mut wrong = Vec::new();
        for (member, replaced) in [
            (Some(Alive), false),
            (Some(Suspected), false),
            (Some(Down), true),
            (Some(Leaving), true),
            (None, true),
        ] {
            let state = table(&[&entry("m", OWN, Alive, None), &alias]);
            if let Some(status) = member {
                let member = entry("Mesh_ab", ELSEWHERE, status, None);
                state.write().insert(member.name.clone(), member);
            }
            MemberTable::new(Arc::clone(&state), "m").pod_ready("r1", POD.to_string());
            if (state.read()["r1"] != alias) != replaced {
                wrong.push(format!("{member:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    fn watched_pod() -> (ClusterState, MemberTable, NodeState) {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let (_, pod) = members.pod_ready("r1", POD.into()).expect("ready pod");
        (state, members, pod)
    }

    fn confirm(state: &ClusterState, target: &NodeState, name: &str, address: &str) {
        let probe = Probe::start(target, &state.read(), "m");
        let reply = answer(name, address, NodeStatus::Alive);
        GossipController::record_in_table(state, "m", &probe, &reply).expect("fresh reply");
    }

    /// The old pod's alias and its pending probes end with its UID, so a new
    /// pod at the same socket is probed while the old pod's member lives.
    #[test]
    fn only_a_fresh_reply_can_retire_a_replacement_at_the_same_socket() {
        type End = fn(&MemberTable);
        let replaced: End = |members| drop(members.pod_replaced("r1"));
        let deleted: End = |members| {
            members.pod_deleted("r1");
        };
        for (end, ending) in [(replaced, "replaced"), (deleted, "deleted")] {
            for reply_first in [true, false] {
                let case = format!("{ending}, reply first: {reply_first}");
                let (state, members, pod) = watched_pod();
                let pending = Probe::start(&pod, &state.read(), "m");
                if !reply_first {
                    end(&members);
                }
                let old = answer("old", ELSEWHERE, NodeStatus::Alive);
                let late = GossipController::record_in_table(&state, "m", &pending, &old);
                if reply_first {
                    end(&members);
                }
                members.pod_ready("r1", POD.into());

                let replacement = state.read()["r1"].clone();
                assert_eq!(replacement.status(), NodeStatus::Alive, "{case}");
                assert_eq!(late.is_some(), reply_first, "{case}");
                assert!(replacement.metadata[DISCOVERED].is_empty(), "{case}");
                confirm(&state, &replacement, "new", POD);
                assert_eq!(state.read()["r1"].metadata[DISCOVERED], b"new", "{case}");
            }
        }
    }

    /// A pod's end voids a join's reply sent before it, with no new version.
    #[test]
    fn a_pods_end_voids_a_join_reply_while_its_discovery_is_down() {
        type End = fn(&MemberTable);
        let deleted: End = |members| drop(members.pod_deleted("r1"));
        let replaced: End = |members| drop(members.pod_replaced("r1"));
        for (end, ending) in [(deleted, "deleted"), (replaced, "replaced")] {
            let (state, members, _) = watched_pod();
            members.pod_deleted("r1");
            let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
            let pending = Probe::join(&seed, &state.read());
            end(&members);
            let old = answer("r1", POD, NodeStatus::Alive);
            let late = GossipController::record_in_table(&state, "m", &pending, &old);
            assert!(late.is_none(), "{ending}");
            assert_eq!(state.read()["r1"].status(), NodeStatus::Down, "{ending}");
        }
    }

    #[test]
    fn a_pods_end_leaves_the_replies_of_probes_at_other_sockets() {
        type End = fn(&MemberTable);
        let deleted: End = |members| drop(members.pod_deleted("r2"));
        let replaced: End = |members| drop(members.pod_replaced("r2"));
        for (end, ending) in [(deleted, "deleted"), (replaced, "replaced")] {
            for join in [false, true] {
                let (state, members, pod) = watched_pod();
                members.pod_ready("r2", ELSEWHERE.into());
                let pending = if join {
                    Probe::join(&pod, &state.read())
                } else {
                    Probe::start(&pod, &state.read(), "m")
                };
                end(&members);
                let reply = answer("r1", POD, NodeStatus::Alive);
                let late = GossipController::record_in_table(&state, "m", &pending, &reply);
                assert!(late.is_some(), "r2 {ending}, join: {join}");
            }
        }
    }

    /// A pod's end voids the probes sent before it to the address its member gave too.
    #[test]
    fn a_pods_end_voids_the_replies_of_probes_at_its_members_address() {
        use NodeStatus::{Down, Suspected};

        let mut wrong = Vec::new();
        // A join sent while the pod terminates and answered after it is gone, or a
        // probe of the member answered after a new pod, not yet ready, replaced it.
        for (case, gave, join, expected) in [
            ("join over termination", POD, true, Down),
            ("probe over a replacement", ELSEWHERE, false, Suspected),
        ] {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "r1", gave);
            let member = state.read()["r1"].clone();
            let seed = entry("init_peer", POD, Suspected, None);
            let pending = if join {
                members.pod_terminating("r1", Some(POD.into()));
                let pending = Probe::join(&seed, &state.read());
                members.pod_deleted("r1");
                pending
            } else {
                let pending = Probe::start(&member, &state.read(), "m");
                members.pod_replaced("r1");
                members.pod_not_ready("r1", None);
                pending
            };
            let old = answer("r1", gave, NodeStatus::Alive);
            let late = GossipController::record_in_table(&state, "m", &pending, &old);
            if late.is_some() || state.read()["r1"].status() != expected {
                wrong.push(case);
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// A pod's end voids replies dialled where its watch saw it, Ready or not, or given under
    /// a name it answered as there, and clears every alias under its name.
    #[test]
    fn a_pods_end_is_at_the_sockets_its_watch_saw_until_it_is_gone() {
        type Row = fn() -> bool;
        let elsewhere_stands: Row = || {
            let (state, members, _) = watched_pod();
            let newer = NodeState {
                version: 9,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
            };
            gossip(&state, "m").merge_state(vec![newer.clone()]);
            members.pod_terminating("r1", Some(POD.into()));
            members.pod_deleted("r1");
            let held = state.read()["r1"].clone();
            held == newer
        };
        let never_ready_join_void: Row = || {
            let (state, members, _) = watched_pod();
            members.pod_deleted("r1");
            members.pod_not_ready("r1", Some(POD.into()));
            let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
            let pending = Probe::join(&seed, &state.read());
            members.pod_deleted("r1");
            let old = answer("r1", POD, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &old).is_none()
        };
        let reused_address_counts: Row = || {
            let state = table(&[
                &entry("m", OWN, NodeStatus::Alive, None),
                &entry("r1", ELSEWHERE, NodeStatus::Alive, None),
                &entry("r2", ELSEWHERE, NodeStatus::Leaving, None),
            ]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            members.pod_ready("r2", ANOTHER_POD.into());
            let r1 = state.read()["r1"].clone();
            let pending = Probe::start(&r1, &state.read(), "m");
            members.pod_deleted("r2");
            let reply = answer("r1", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
        };
        let never_ready_alias_ends: Row = || {
            let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            members.pod_not_ready("r1", Some(POD.into()));
            let discovery = entry("r1", POD, NodeStatus::Alive, Some(""));
            gossip(&state, "m").merge_state(vec![discovery.clone()]);
            confirm(&state, &discovery, "old", ELSEWHERE);
            members.pod_replaced("r1");
            let held = state.read()["r1"].clone();
            held.metadata[DISCOVERED].is_empty()
        };
        let first_seen_not_ready: Row = || {
            let state = table(&[
                &entry("m", OWN, NodeStatus::Alive, None),
                &entry("r1", POD, NodeStatus::Alive, None),
            ]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            members.pod_not_ready("r1", Some(POD.into()));
            let held = state.read()["r1"].clone();
            let pending = Probe::start(&held, &state.read(), "m");
            members.pod_replaced("r1");
            members.pod_ready("r1", POD.into());
            let late = answer("r1", POD, NodeStatus::Leaving);
            GossipController::record_in_table(&state, "m", &pending, &late).is_none()
        };
        let left_socket_alias_ends: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "old", ELSEWHERE);
            members.pod_not_ready("r1", Some(ANOTHER_POD.into()));
            members.pod_replaced("r1");
            let held = state.read()["r1"].clone();
            held.metadata[DISCOVERED].is_empty()
        };
        let joined_member_address_void: Row = || {
            let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            members.pod_not_ready("r1", Some(POD.into()));
            let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
            let join = Probe::join(&seed, &state.read());
            let joined = answer("r1", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &join, &joined).expect("joined");
            let member = state.read()["r1"].clone();
            let pending = Probe::start(&member, &state.read(), "m");
            members.pod_replaced("r1");
            members.pod_not_ready("r1", None);
            let old = answer("r1", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &old).is_none()
        };
        let withdrawn_member_join_void: Row = || {
            let (state, members, _) = watched_pod();
            let member = NodeState {
                version: 9,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, None)
            };
            gossip(&state, "m").merge_state(vec![member]);
            members.pod_terminating("r1", Some(POD.into()));
            let seed = entry("init_peer", ELSEWHERE, NodeStatus::Suspected, None);
            let pending = Probe::join(&seed, &state.read());
            members.pod_deleted("r1");
            let old = answer("r1", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &old).is_none()
        };
        let socketless_termination_stands: Row = || {
            let (state, members, _) = watched_pod();
            let newer = NodeState {
                version: 9,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
            };
            gossip(&state, "m").merge_state(vec![newer.clone()]);
            members.pod_replaced("r1");
            members.pod_terminating("r1", None);
            let held = state.read()["r1"].clone();
            held == newer
        };
        let newer_discovery_at_withdrawn_member_stands: Row = || {
            let (state, members, _) = watched_pod();
            let member = NodeState {
                version: 9,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, None)
            };
            gossip(&state, "m").merge_state(vec![member]);
            members.pod_terminating("r1", Some(POD.into()));
            let newer = NodeState {
                version: 11,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
            };
            gossip(&state, "m").merge_state(vec![newer.clone()]);
            members.pod_deleted("r1");
            let held = state.read()["r1"].clone();
            held == newer
        };
        let socket_left_for_own_void: Row = || {
            let (state, members, pod) = watched_pod();
            let pending = Probe::start(&pod, &state.read(), "m");
            members.pod_ready("r1", OWN.into());
            members.pod_terminating("r1", None);
            members.pod_deleted("r1");
            let old = answer("r1", POD, NodeStatus::Alive);
            let late = GossipController::record_in_table(&state, "m", &pending, &old);
            let held = state.read()["r1"].clone();
            late.is_none() && held.status() == NodeStatus::Down
        };
        let moved_members_left_address_counts: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "r1", ELSEWHERE);
            let member = state.read()["r1"].clone();
            confirm(&state, &member, "r1", MOVED);
            let r2 = entry("r2", ELSEWHERE, NodeStatus::Alive, None);
            gossip(&state, "m").merge_state(vec![r2.clone()]);
            let pending = Probe::start(&r2, &state.read(), "m");
            members.pod_deleted("r1");
            let reply = answer("r2", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
        };
        let another_name_at_members_address_counts: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "r1", ELSEWHERE);
            let member = state.read()["r1"].clone();
            confirm(&state, &member, "r2", MOVED);
            let r2 = state.read()["r2"].clone();
            let pending = Probe::start(&r2, &state.read(), "m");
            members.pod_deleted("r1");
            let reply = answer("r2", MOVED, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
        };
        let restart_of_name_answered_at_socket_void: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "Mesh_a", ELSEWHERE);
            let member = NodeState {
                version: 9,
                ..entry("r1", MOVED, NodeStatus::Alive, None)
            };
            let leave = NodeState {
                version: 6,
                ..entry("Mesh_a", ELSEWHERE, NodeStatus::Leaving, None)
            };
            gossip(&state, "m").merge_state(vec![member, leave]);
            let restart = entry("Mesh_a", ELSEWHERE, NodeStatus::Alive, None);
            gossip(&state, "m").merge_state(vec![restart]);
            let held = state.read();
            let target = restart_targets(&held, "m")
                .find(|(held, _)| held.name == "Mesh_a")
                .map(|(held, _)| held.clone());
            drop(held);
            let Some(target) = target else {
                return false;
            };
            let pending = Probe::start(&target, &state.read(), "m");
            members.pod_terminating("r1", Some(POD.into()));
            members.pod_deleted("r1");
            let late = answer("Mesh_a", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &late).is_none()
        };
        let alias_elsewhere_ends: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "old", ELSEWHERE);
            let newer = NodeState {
                version: 9,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
            };
            gossip(&state, "m").merge_state(vec![newer.clone()]);
            confirm(&state, &newer, "old", MOVED);
            members.pod_replaced("r1");
            members.pod_ready("r1", ELSEWHERE.into());
            let held = state.read()["r1"].clone();
            held.status() == NodeStatus::Alive
        };
        let probe_of_its_name_answered_as_another_void: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "a", ELSEWHERE);
            let newer = NodeState {
                version: 9,
                ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
            };
            gossip(&state, "m").merge_state(vec![newer.clone()]);
            let pending = Probe::start(&newer, &state.read(), "m");
            members.pod_deleted("r1");
            let late = answer("b", MOVED, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &late).is_none()
        };
        let successors_name_at_terminating_socket_counts: Row = || {
            let (state, members, _) = watched_pod();
            members.pod_terminating("r1", Some(POD.into()));
            let Some((_, successor)) = members.pod_ready("r2", POD.into()) else {
                return false;
            };
            confirm(&state, &successor, "r2", ELSEWHERE);
            let r2 = state.read()["r2"].clone();
            let pending = Probe::start(&r2, &state.read(), "m");
            members.pod_deleted("r1");
            let reply = answer("r2", ELSEWHERE, NodeStatus::Leaving);
            GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
        };
        let pod_report_of_name_answered_as_stands: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "r2", ELSEWHERE);
            let leave = NodeState {
                version: 6,
                ..entry("r2", ELSEWHERE, NodeStatus::Leaving, None)
            };
            gossip(&state, "m").merge_state(vec![leave]);
            members.pod_terminating("r1", Some(POD.into()));
            members.pod_ready("r2", ELSEWHERE.into());
            let reported = |state: &ClusterState| {
                restart_targets(&state.read(), "m")
                    .find(|(held, _)| held.name == "r2")
                    .map(|(held, _)| held.clone())
            };
            let Some(target) = reported(&state) else {
                return false;
            };
            let pending = Probe::start(&target, &state.read(), "m");
            members.pod_deleted("r1");
            let failed = Write::Retire {
                probe: &pending,
                answered: None,
            };
            write_member(&mut state.write(), "m", failed);
            reported(&state).is_some()
        };
        let member_joined_at_terminating_socket_void: Row = || {
            let (state, members, _) = watched_pod();
            members.pod_terminating("r1", Some(POD.into()));
            let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
            let join = Probe::join(&seed, &state.read());
            let joined = answer("a", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &join, &joined).expect("joined");
            let a = state.read()["a"].clone();
            let pending = Probe::start(&a, &state.read(), "m");
            members.pod_deleted("r1");
            let late = answer("a", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &late).is_none()
        };
        let another_members_leave_at_its_discovery_counts: Row = || {
            let state = table(&[
                &entry("m", OWN, NodeStatus::Alive, None),
                &entry("b", ELSEWHERE, NodeStatus::Alive, None),
            ]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            members.pod_not_ready("r1", Some(POD.into()));
            let discovery = entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""));
            gossip(&state, "m").merge_state(vec![discovery.clone()]);
            let pending = Probe::start(&discovery, &state.read(), "m");
            members.pod_deleted("r1");
            let leave = answer("b", ELSEWHERE, NodeStatus::Leaving);
            GossipController::record_in_table(&state, "m", &pending, &leave).is_some()
        };
        let name_holding_a_newline_void: Row = || {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "blue\nwest", ELSEWHERE);
            let member = state.read()["blue\nwest"].clone();
            let pending = Probe::start(&member, &state.read(), "m");
            members.pod_deleted("r1");
            let late = answer("blue\nwest", ELSEWHERE, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &late).is_none()
        };
        let wrong: Vec<&str> = [
            ("a discovery elsewhere over termination", elsewhere_stands),
            (
                "a newer discovery where a termination withdrew a member",
                newer_discovery_at_withdrawn_member_stands,
            ),
            (
                "a socket left for this node's own",
                socket_left_for_own_void,
            ),
            (
                "an address the pod's member moved from",
                moved_members_left_address_counts,
            ),
            (
                "a discovery elsewhere over a socketless termination",
                socketless_termination_stands,
            ),
            ("an alias at a socket the pod left", left_socket_alias_ends),
            ("a joined member's address", joined_member_address_void),
            (
                "a member a termination withdrew elsewhere",
                withdrawn_member_join_void,
            ),
            (
                "a probe of a pod first seen not ready",
                first_seen_not_ready,
            ),
            ("a join over a never-ready pod's end", never_ready_join_void),
            (
                "an address another pod's member left",
                reused_address_counts,
            ),
            ("an alias of a pod never ready here", never_ready_alias_ends),
            (
                "another name at its member's address",
                another_name_at_members_address_counts,
            ),
            (
                "a restart of a name it answered as",
                restart_of_name_answered_at_socket_void,
            ),
            ("an alias under its name elsewhere", alias_elsewhere_ends),
            (
                "a probe of its name answered as another",
                probe_of_its_name_answered_as_another_void,
            ),
            (
                "a successor's name at a terminating pod's socket",
                successors_name_at_terminating_socket_counts,
            ),
            (
                "a member joined at its socket while it terminates",
                member_joined_at_terminating_socket_void,
            ),
            (
                "another member's leave at its discovery elsewhere",
                another_members_leave_at_its_discovery_counts,
            ),
            (
                "a pod report of a name it answered as",
                pod_report_of_name_answered_as_stands,
            ),
            ("a name holding a newline", name_holding_a_newline_void),
        ]
        .into_iter()
        .filter(|(_, holds)| !holds())
        .map(|(case, _)| case)
        .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn a_reply_is_checked_against_the_pod_ends_kept_across_their_wrap_and_refused_past_them() {
        const JOINED: &str = "10.3.0.1:7100";
        let accepted = |ends_before: u8, ends_after: u8, last_at_joined: bool| {
            let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            let end_pods = |from: u8, count: u8| {
                for n in from..from + count {
                    let name = format!("x{n}");
                    members.pod_ready(&name, format!("10.2.0.{n}:7100"));
                    members.pod_deleted(&name);
                }
            };
            end_pods(0, ends_before);
            let seed = entry("init_peer", JOINED, NodeStatus::Suspected, None);
            let pending = Probe::join(&seed, &state.read());
            end_pods(ends_before, ends_after);
            if last_at_joined {
                members.pod_ready("x", JOINED.into());
                members.pod_deleted("x");
            }
            let reply = answer("j", JOINED, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
        };
        assert!(accepted(40, 64, false), "64 other pods' ends, wrapped");
        assert!(
            !accepted(40, 30, true),
            "an end at the dialled socket, wrapped"
        );
        assert!(!accepted(0, 65, false), "more pod ends than are kept");
    }

    /// A pod this node's watch never saw ready claims no peer's discovery of its name.
    #[test]
    fn a_never_ready_pods_end_leaves_a_peers_discovery_elsewhere() {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready("r1", None);
        let discovery = entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""));
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        members.pod_replaced("r1");
        assert_eq!(state.read()["r1"], discovery);
    }

    /// A peer's suspicion of the old pod's member, at that version, stays a verdict.
    #[test]
    fn a_suspicion_at_a_retired_discoverys_version_leaves_it_down() {
        let (state, members, _) = watched_pod();
        let retired = members.pod_replaced("r1").map(|(_, node)| node.status());
        assert_eq!(
            retired,
            Some(NodeStatus::Down),
            "a replacement writes the retirement"
        );
        members.pod_not_ready("r1", None);
        members.pod_deleted("r1");
        let down = state.read()["r1"].clone();
        assert_eq!(down.status(), NodeStatus::Down);
        let suspected = NodeState {
            version: down.version,
            ..entry("r1", POD, NodeStatus::Suspected, None)
        };
        gossip(&state, "m").merge_state(vec![suspected]);
        assert_eq!(state.read()["r1"], down);
    }

    /// Whatever the new pod shows, no late reply of the old pod ends the member.
    #[test]
    fn a_replacement_retires_the_old_pods_discovery_and_voids_its_probes() {
        use NodeStatus::{Alive, Down, Leaving, Suspected};

        type Sight = fn(&MemberTable);
        let ready: Sight = |members| drop(members.pod_ready("r1", POD.into()));
        let not_ready: Sight = |members| drop(members.pod_not_ready("r1", None));
        let mut wrong = Vec::new();
        for (answered, (shows, sight), expected) in [
            (false, ("not ready", not_ready), Down),
            (false, ("ready", ready), Alive),
            (true, ("not ready", not_ready), Suspected),
            (true, ("ready", ready), Alive),
        ] {
            let (state, members, pod) = watched_pod();
            if answered {
                confirm(&state, &pod, "r1", POD);
            }
            let held = state.read()["r1"].clone();
            let pending = Probe::start(&held, &state.read(), "m");
            members.pod_replaced("r1");
            sight(&members);
            let late = answer("r1", POD, Leaving);
            let recorded = GossipController::record_in_table(&state, "m", &pending, &late);
            let status = state.read()["r1"].status();
            if recorded.is_some() || status != expected {
                wrong.push(format!("answered {answered}, new pod {shows}: {status:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A probe sent while the old pod was not ready keeps no report of it.
    #[test]
    fn a_replacement_voids_a_probe_sent_while_the_old_pod_was_not_ready() {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "r1", POD);
        members.pod_not_ready("r1", None);
        let held = state.read()["r1"].clone();
        let pending = Probe::start(&held, &state.read(), "m");
        members.pod_replaced("r1");
        members.pod_ready("r1", POD.into());
        let late = answer("r1", POD, NodeStatus::Leaving);
        assert!(GossipController::record_in_table(&state, "m", &pending, &late).is_none());
        assert_ne!(state.read()["r1"].status(), NodeStatus::Leaving);
    }

    /// Another gateway can hold a new pod at the same version as this node's Down one.
    #[test]
    fn a_late_deletion_leaves_a_down_discovery_at_its_version() {
        let (state, members, _) = watched_pod();
        members.pod_deleted("r1");
        let down = state.read()["r1"].clone();
        assert_eq!(down.status(), NodeStatus::Down);
        members.pod_deleted("r1");
        assert_eq!(state.read()["r1"], down);

        let confirmed = NodeState {
            version: down.version,
            ..entry("r1", POD, NodeStatus::Alive, None)
        };
        let other = table(&[&entry("b", ELSEWHERE, NodeStatus::Alive, None), &confirmed]);
        gossip(&other, "b").merge_state(vec![state.read()["r1"].clone()]);
        assert_eq!(other.read()["r1"], confirmed);
    }

    /// Under any name and at the final removal too.
    #[test]
    fn a_pods_end_voids_a_restart_probe_of_the_member_it_answered_as() {
        use NodeStatus::{Alive, Leaving};

        type End = fn(&MemberTable);
        let deleted: End = |members| drop(members.pod_deleted("r1"));
        let replaced: End = |members| drop(members.pod_replaced("r1"));
        let leave = NodeState {
            version: 6,
            ..entry("Mesh_a", ELSEWHERE, Leaving, None)
        };
        let mut wrong = Vec::new();
        for (case, ends) in [
            ("deleted", &[deleted][..]),
            ("removed after it terminated", &[deleted, deleted][..]),
            ("replaced", &[replaced][..]),
        ] {
            let (state, members, pod) = watched_pod();
            confirm(&state, &pod, "Mesh_a", ELSEWHERE);
            gossip(&state, "m").merge_state(vec![leave.clone()]);
            let (last, earlier) = ends.split_last().expect("an end");
            for end in earlier {
                end(&members);
            }
            gossip(&state, "m").merge_state(vec![entry("Mesh_a", POD, Alive, None)]);
            let target = restart_targets(&state.read(), "m")
                .find(|(held, _)| held.name == "Mesh_a")
                .map(|(held, address)| NodeState {
                    address: address.to_string(),
                    ..held.clone()
                })
                .expect("a peer's report of a restart at the pod's socket");
            let pending = Probe::start(&target, &state.read(), "m");
            last(&members);
            let late = answer("Mesh_a", POD, Alive);
            if GossipController::record_in_table(&state, "m", &pending, &late).is_some() {
                wrong.push(case);
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// Gossip carries no pod UID, so only this node's own probe binds an alias.
    #[test]
    fn a_peers_verdict_keeps_the_alias_held_at_its_socket() {
        use NodeStatus::{Alive, Down};

        let own = entry("m", OWN, Alive, None);
        let holding = |status, mark| table(&[&own, &entry("r1", POD, status, mark)]);
        let rows = [
            ("nothing", table(&[&own]), Some("")),
            ("a ready pod", holding(Alive, Some("")), Some("")),
            ("the same alias", holding(Down, Some("old")), Some("old")),
            ("another alias", holding(Down, Some("new")), Some("new")),
            ("a member's word", holding(Alive, None), None),
        ];
        let stale = NodeState {
            version: 6,
            ..entry("r1", POD, Down, Some("old"))
        };
        for (held, state, alias) in rows {
            assert!(
                gossip(&state, "m").merge_state(vec![stale.clone()]),
                "{held}"
            );
            let stored = state.read()["r1"].metadata.get(DISCOVERED).cloned();
            assert_eq!(stored.as_deref(), alias.map(str::as_bytes), "{held}");
        }
    }

    /// A relist can move the pod while the old socket still answers.
    #[test]
    fn a_late_reply_leaves_an_entry_that_moved_while_the_probe_ran() {
        use NodeStatus::{Alive, Down};

        let own = entry("m", OWN, Alive, None);
        let pod = entry("r1", POD, Alive, Some(""));
        let down = entry("r1", POD, Down, None);
        for (probed, socket) in [(&pod, ELSEWHERE), (&pod, POD), (&down, POD)] {
            let state = table(&[&own, probed]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            if probed.status() == Down {
                let report = entry("r1", POD, Alive, None);
                gossip(&state, "m").merge_state(vec![report]);
                assert!(Probe::can_relay(&state.read(), "m", probed));
            }
            let probe = Probe::start(probed, &state.read(), "m");
            if socket == POD {
                members.pod_deleted("r1");
            }
            let (_, moved) = members.pod_ready("r1", socket.into()).expect("replacement");
            assert_eq!(moved.address, socket);
            let reply = answer("r1", POD, Alive);
            assert!(GossipController::record_in_table(&state, "m", &probe, &reply).is_none());
            assert_eq!(state.read()["r1"], moved);

            let fresh = Probe::start(&moved, &state.read(), "m");
            let reply = answer("r1", socket, Alive);
            let confirmed = GossipController::record_in_table(&state, "m", &fresh, &reply)
                .expect("a fresh reply confirms the replacement");
            assert!(!crate::is_discovered(&confirmed));
        }
    }

    #[test]
    fn a_failed_pod_probe_keeps_the_confirmed_name_and_address() {
        use NodeStatus::{Alive, Down, Suspected};

        let pod = entry("r1", POD, Alive, Some(""));
        let missed = GossipController::probe_verdict(&pod, &pod).expect("first miss");
        let down = GossipController::probe_verdict(&missed, &missed).expect("second miss");
        for (advertised, expected) in [
            (POD, [(Suspected, 6), (Down, 7)]),
            (ELSEWHERE, [(Alive, 5), (Alive, 5)]),
        ] {
            let state = table(&[&pod]);
            let probe = Probe::start(&pod, &state.read(), "m");
            let reply = answer("r1", advertised, Alive);
            let word = GossipController::record_in_table(&state, "m", &probe, &reply)
                .expect("confirmed member");
            assert_eq!(
                GossipController::probe_verdict(&word, &pod),
                None,
                "the member answered while another probe of the pod was pending"
            );
            for (verdict, (status, version)) in [&missed, &down].into_iter().zip(expected) {
                gossip(&state, "m").merge_state(vec![verdict.clone()]);
                let want = NodeState {
                    version,
                    ..entry("r1", advertised, status, None)
                };
                assert_eq!(state.read()["r1"], want, "{advertised} {verdict:?}");
            }
        }
    }

    /// This node protects its name and socket and raises its version past a peer's later one.
    #[tokio::test(start_paused = true)]
    async fn this_nodes_own_entry_moves_by_its_own_writes_alone() {
        use NodeStatus::{Alive, Down, Leaving, Suspected};

        let address: SocketAddr = OWN.parse().unwrap();
        let (_server, handler) =
            MeshServerBuilder::new("m".into(), address, address, vec![]).build();
        let state = Arc::clone(&handler.state);
        let own = state.read()["m"].clone();
        let members = MemberTable::new(Arc::clone(&state), "m");
        let later = NodeState {
            version: 7,
            ..entry("m", ELSEWHERE, Suspected, None)
        };
        let raised = NodeState {
            version: 8,
            ..own.clone()
        };
        gossip(&state, "m").merge_state(vec![NodeState {
            version: 0,
            ..later.clone()
        }]);
        assert_eq!(state.read()["m"], own, "a peer's earlier version");
        members.pod_ready("m", ELSEWHERE.to_string());
        assert_eq!(state.read()["m"], own, "its pod ready elsewhere");
        members.pod_not_ready("m", None);
        assert_eq!(state.read()["m"], own, "its pod not ready");
        members.pod_deleted("m");
        assert_eq!(state.read()["m"], own, "its pod deleted");
        let probe = Probe::start(&own, &state.read(), "m");
        GossipController::record_in_table(&state, "m", &probe, &answer("m", ELSEWHERE, Leaving));
        assert_eq!(state.read()["m"], own, "an answer under its name");
        members.pod_ready("r9", OWN.to_string());
        let pod = entry("r9", OWN, Alive, Some(""));
        gossip(&state, "m").merge_state(vec![pod]);
        assert!(
            !state.read().contains_key("r9"),
            "a ready pod at its address"
        );
        gossip(&state, "m").merge_state(vec![later, entry("m", OWN, Down, None)]);
        assert_eq!(state.read()["m"], raised, "a peer's later version");
        handler.graceful_shutdown().await.expect("leaves");
        let leaving = NodeState {
            status: Leaving as i32,
            version: 9,
            ..raised
        };
        assert_eq!(state.read()["m"], leaving, "its leave");
    }

    /// During a rolling upgrade an older gateway, which has no rule, takes a
    /// newer one's ready pod over a member's word; the member, probed by it,
    /// raises its own word past the pod's, and every table takes that word.
    #[test]
    fn a_ready_pod_an_older_gateway_took_gives_way_to_its_members_raised_word() {
        use NodeStatus::Alive;

        let word = NodeState {
            version: 3,
            ..entry("r1", POD, Alive, None)
        };
        let older = table(&[&word]);
        let pod = peers_entry(|peer, _| {
            MemberTable::new(Arc::clone(peer), "w").pod_ready("r1", POD.to_string());
        });
        older.write().insert("r1".to_string(), pod.clone());
        let newer = table(&[&word]);
        gossip(&newer, "n").merge_state(vec![pod]);
        assert_eq!(
            newer.read()["r1"],
            word,
            "the newer gateway refuses the pod"
        );

        let member = table(&[&word]);
        let older_table: Vec<_> = older.read().values().cloned().collect();
        gossip(&member, "r1").merge_state(older_table);
        let raised = member.read()["r1"].clone();
        gossip(&newer, "n").merge_state(vec![raised.clone()]);
        if raised.version > older.read()["r1"].version {
            older.write().insert("r1".to_string(), raised.clone());
        }
        assert_eq!(
            (newer.read()["r1"].clone(), older.read()["r1"].clone()),
            (raised.clone(), raised),
            "both hold the member's raised word"
        );
    }
}
