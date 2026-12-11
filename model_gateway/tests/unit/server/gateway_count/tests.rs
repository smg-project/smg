use std::collections::{BTreeMap, HashMap};

use parking_lot::RwLock;
use smg_mesh::gossip::NodeState;
use tracing_test::traced_test;

use super::*;

fn told_source() -> (Arc<GatewayCount>, Arc<Mutex<Vec<u32>>>) {
    let told = Arc::new(Mutex::new(Vec::new()));
    let engine = Arc::clone(&told);
    let count = GatewayCount::new(move |hosts: NonZeroU32| engine.lock().push(hosts.get()));
    (count, told)
}

fn member(name: &str, address: &str, status: NodeStatus) -> (String, NodeState) {
    let node = NodeState {
        name: name.to_string(),
        address: address.to_string(),
        status: status as i32,
        version: 1,
        metadata: HashMap::new(),
    };
    (name.to_string(), node)
}

fn table(members: &[(&str, NodeStatus)]) -> ClusterState {
    let nodes = members
        .iter()
        .map(|&(name, status)| member(name, &format!("{name}:7000"), status));
    Arc::new(RwLock::new(nodes.collect::<BTreeMap<_, _>>()))
}

fn count(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).expect("a count above 0")
}

#[test]
fn a_peer_that_leaves_the_mesh_tells_every_remaining_engine_one_fewer() {
    let names = ["g1", "g2", "g3"];
    let all_alive = names.map(|name| (name, NodeStatus::Alive));
    let gateways = names.map(|name| (name, table(&all_alive), told_source()));
    for (name, state, (source, _)) in &gateways {
        source.mesh_counted(mesh_count(state, name, false).expect("peers heard"));
    }
    for (name, state, (source, told)) in &gateways[..2] {
        if let Some(gone) = state.write().get_mut("g3") {
            gone.status = NodeStatus::Down as i32;
        }
        source.mesh_counted(mesh_count(state, name, false).expect("peers heard"));
        assert_eq!(*told.lock(), [3, 2], "{name}");
    }
}

#[test]
fn a_peer_that_joins_the_mesh_tells_the_engine_one_more() {
    let state = table(&[("g1", NodeStatus::Alive), ("g2", NodeStatus::Alive)]);
    let (source, told) = told_source();
    source.mesh_counted(mesh_count(&state, "g1", false).expect("a peer heard"));
    let joined = table(&[("g3", NodeStatus::Alive)]).read().clone();
    state.write().extend(joined);
    source.mesh_counted(mesh_count(&state, "g1", false).expect("peers heard"));
    assert_eq!(*told.lock(), [2, 3]);
}

#[test]
fn a_suspected_peer_keeps_its_share_until_it_is_down_or_leaving() {
    let held = [("g2", NodeStatus::Suspected), ("g3", NodeStatus::Alive)];
    assert_eq!(mesh_count(&table(&held), "g1", false), Some(count(3)));
    let gone = [("g2", NodeStatus::Down), ("g3", NodeStatus::Leaving)];
    assert_eq!(mesh_count(&table(&gone), "g1", false), Some(count(1)));
}

#[test]
fn the_mesh_count_never_falls_to_0_while_this_gateway_runs() {
    let with_self_down = [("g1", NodeStatus::Down), ("g2", NodeStatus::Leaving)];
    assert_eq!(
        mesh_count(&table(&with_self_down), "g1", false),
        Some(count(1))
    );
    assert_eq!(mesh_count(&table(&[]), "g1", true), Some(count(1)));
}

/// The pod watch writes a member under its pod's name, gossip under the
/// mesh's name: one gateway at one address counts once, this one not at all.
#[test]
fn a_gateway_under_two_names_counts_once() {
    let state = [
        member("Mesh_a", "10.0.0.1:7000", NodeStatus::Alive),
        member("router-a", "10.0.0.1:7000", NodeStatus::Alive),
        member("Mesh_b", "10.0.0.2:7000", NodeStatus::Alive),
        member("router-b", "10.0.0.2:7000", NodeStatus::Suspected),
    ];
    let state = Arc::new(RwLock::new(BTreeMap::from(state)));
    assert_eq!(mesh_count(&state, "Mesh_a", false), Some(count(2)));
}

#[test]
fn a_mesh_that_has_heard_of_no_peer_has_no_answer_until_its_wait_ends() {
    let alone = table(&[("g1", NodeStatus::Alive)]);
    assert_eq!(mesh_count(&alone, "g1", false), None);
    assert_eq!(mesh_count(&alone, "g1", true), Some(count(1)));
}

#[test]
fn a_source_with_no_answer_yet_tells_the_engine_nothing() {
    let (_source, told) = told_source();
    assert!(told.lock().is_empty());
}

#[traced_test]
#[test]
fn the_watch_count_stands_until_the_mesh_answers_and_the_mesh_count_after() {
    let (source, told) = told_source();
    source.kubernetes_counted(count(2));
    source.mesh_counted(count(3));
    source.kubernetes_counted(count(4));
    source.mesh_counted(count(3));
    source.mesh_counted(count(2));
    assert_eq!(*told.lock(), [2, 3, 2]);
    assert!(logs_contain(
        "The count of gateways moves from 3 to 2, by the mesh"
    ));
    assert!(logs_contain(
        "The count of gateways moves from none to 2, by Kubernetes"
    ));
}

#[tokio::test(start_paused = true)]
async fn the_mesh_task_answers_alone_after_its_wait_and_follows_each_round() {
    let state = table(&[("g1", NodeStatus::Alive)]);
    let (source, told) = told_source();
    let task = count_by_mesh(source, Arc::clone(&state), "g1".to_string());
    time::sleep(LONE_MESH_WAIT - MESH_READ_PERIOD / 2).await;
    assert!(told.lock().is_empty(), "no answer inside the wait");
    time::sleep(MESH_READ_PERIOD).await;
    assert_eq!(*told.lock(), [1]);
    state
        .write()
        .extend([member("g2", "g2:7000", NodeStatus::Alive)]);
    time::sleep(MESH_READ_PERIOD).await;
    assert_eq!(*told.lock(), [1, 2]);
    task.abort();
}
