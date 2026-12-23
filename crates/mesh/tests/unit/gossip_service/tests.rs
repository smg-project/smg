//! Mesh nodes run on a current-thread runtime under a thread-local Prometheus recorder, so every
//! node task records into it.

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

fn metrics_of<F, Fut>(scenario: F) -> String
where
    F: FnOnce(PrometheusHandle) -> Fut,
    Fut: Future<Output = ()>,
{
    let (rendered, ()) = metrics_and_result_of(scenario);
    rendered
}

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

fn peer_gauge_lines(rendered: &str) -> Vec<&str> {
    rendered
        .lines()
        .filter(|line| line.starts_with(PEER_GAUGE))
        .collect()
}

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

fn peer_gauge_line(rendered: &str, peer: &str) -> Option<String> {
    let prefix = format!("{PEER_GAUGE}{{peer=\"{peer}\"}} ");
    rendered
        .lines()
        .find(|line| line.starts_with(&prefix))
        .map(str::to_owned)
}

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
        // The acceptor's answer to the heartbeat shows its handler learned the dialer's name.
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

#[test]
fn a_peers_watch_takes_no_members_word_at_its_address() {
    use std::{collections::BTreeMap, sync::Arc};

    use super::{ClusterState, GossipService, NodeState, NodeStatus};
    use crate::membership::{write_member, Write};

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

#[test]
fn a_gateway_is_one_member_by_its_own_word_whoever_wrote_it_first() {
    use std::{collections::HashSet, sync::Arc};

    use super::{ClusterState, GossipService, NodeState, NodeStatus};
    use crate::{
        is_discovered,
        membership::{write_member, Write},
    };

    let address: SocketAddr = "127.0.0.1:39533".parse().unwrap();
    let entry = |name: &str, address: &str| NodeState {
        name: name.to_string(),
        address: address.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        ..Default::default()
    };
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

#[path = "membership_rule.rs"]
mod membership_rule;
