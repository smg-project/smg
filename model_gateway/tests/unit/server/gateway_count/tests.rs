use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use parking_lot::{Mutex, RwLock};
use smg_mesh::{gossip::NodeState, MemberTable};
use tracing_test::traced_test;

use super::*;

fn told_source() -> (GatewayCount, Arc<Mutex<Vec<u32>>>) {
    let told = Arc::new(Mutex::new(Vec::new()));
    let engine = Arc::clone(&told);
    let count = GatewayCount::new("the mesh", move |hosts| engine.lock().push(hosts.get()));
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

fn first_count(state: &ClusterState, sought: bool) -> Option<u32> {
    let (source, told) = told_source();
    source.mesh_count(state, "g1", (sought, None));
    let counts = told.lock();
    counts.first().copied()
}

#[test]
fn a_peer_that_leaves_the_mesh_tells_every_remaining_engine_one_fewer() {
    let names = ["g1", "g2", "g3"];
    let all_alive = names.map(|name| (name, NodeStatus::Alive));
    let gateways = names.map(|name| (name, table(&all_alive), told_source()));
    for (name, state, (source, _)) in &gateways {
        source.mesh_count(state, name, (false, None));
    }
    for (name, state, (source, told)) in &gateways[..2] {
        if let Some(gone) = state.write().get_mut("g3") {
            gone.status = NodeStatus::Down as i32;
        }
        source.mesh_count(state, name, (false, None));
        assert_eq!(*told.lock(), [3, 2], "{name}");
    }
}

#[test]
fn a_peer_that_joins_the_mesh_tells_the_engine_one_more() {
    let state = table(&[("g1", NodeStatus::Alive), ("g2", NodeStatus::Alive)]);
    let (source, told) = told_source();
    source.mesh_count(&state, "g1", (false, None));
    let joined = table(&[("g3", NodeStatus::Alive)]).read().clone();
    state.write().extend(joined);
    source.mesh_count(&state, "g1", (false, None));
    assert_eq!(*told.lock(), [2, 3]);
}

#[test]
fn a_suspected_peer_keeps_its_share_until_it_is_down_or_leaving() {
    let held = [("g2", NodeStatus::Suspected), ("g3", NodeStatus::Alive)];
    assert_eq!(first_count(&table(&held), false), Some(3));
    let gone = [("g2", NodeStatus::Down), ("g3", NodeStatus::Leaving)];
    assert_eq!(first_count(&table(&gone), true), Some(1));
}

#[test]
fn the_mesh_count_never_falls_to_0_while_this_gateway_runs() {
    let with_self_down = [("g1", NodeStatus::Down), ("g2", NodeStatus::Leaving)];
    assert_eq!(first_count(&table(&with_self_down), true), Some(1));
    assert_eq!(first_count(&table(&[]), true), Some(1));
}

#[test]
fn two_names_at_one_address_count_as_one_gateway() {
    let state = [
        member("g1", "10.1.0.1:7000", NodeStatus::Alive),
        member("g1-before", "10.1.0.1:7000", NodeStatus::Alive),
        member("g2", "10.1.0.2:7000", NodeStatus::Alive),
        member("g2-before", "10.1.0.2:7000", NodeStatus::Suspected),
    ];
    let state = Arc::new(RwLock::new(BTreeMap::from(state)));
    assert_eq!(first_count(&state, false), Some(2));
}

#[test]
fn a_mesh_that_has_heard_of_no_peer_has_no_answer_until_it_has_sought_its_peers() {
    let alone = table(&[("g1", NodeStatus::Alive)]);
    assert_eq!(first_count(&alone, false), None);
    assert_eq!(first_count(&alone, true), Some(1));
}

#[test]
fn a_discovered_entry_counts_only_by_its_members_own_word() {
    let state = table(&[("g1", NodeStatus::Alive)]);
    MemberTable::new(Arc::clone(&state), "g1").pod_ready("r2", "10.1.0.2:7000".to_string());
    assert_eq!(first_count(&state, true), None, "a discovery's entry alone");
    let own = member("Mesh_ab", "10.9.0.2:7000", NodeStatus::Alive);
    state.write().insert(own.0, own.1);
    assert_eq!(first_count(&state, true), Some(2), "beside its own word");
    state.write().remove("Mesh_ab");
    if let Some(r2) = state.write().get_mut("r2") {
        r2.status = NodeStatus::Down as i32;
    }
    assert_eq!(first_count(&state, true), Some(1), "down");
}

#[test]
fn a_source_with_no_answer_yet_tells_the_engine_nothing() {
    let (_source, told) = told_source();
    assert!(told.lock().is_empty());
}

#[tokio::test(start_paused = true)]
async fn an_unconfirmed_pod_can_delay_only_the_first_mesh_count() {
    use tokio::sync::mpsc;
    use NodeStatus::{Alive, Down, Leaving, Suspected};

    for sought in [true, false] {
        let state = table(&[("g1", Alive)]);
        MemberTable::new(Arc::clone(&state), "g1").pod_ready("pod", "10.1.0.2:7000".into());
        let (source, told) = told_source();
        let (tick, mut rounds) = mpsc::unbounded_channel();
        let (notify, changes) = watch::channel(0u64);
        let task = count_by_mesh(
            source,
            Arc::clone(&state),
            "g1".into(),
            move || {
                tick.send(()).expect("round observed");
                (sought, None)
            },
            changes,
        );
        rounds.recv().await.expect("first round");
        assert!(told.lock().is_empty());

        for (statuses, expected) in [
            ([Alive, Suspected, Alive], &[4][..]),
            ([Leaving, Down, Leaving], &[4, 1]),
            ([Down, Down, Leaving], &[4, 1]),
            ([Alive, Down, Leaving], &[4, 1, 2]),
        ] {
            let peers = ["g2", "g3", "g4"]
                .into_iter()
                .zip(statuses)
                .map(|(name, status)| member(name, name, status));
            state.write().extend(peers);
            notify.send_modify(|v| *v += 1);
            rounds.recv().await.expect("next round");
            assert_eq!(*told.lock(), expected, "{statuses:?}, sought={sought}");
        }
        task.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn the_mesh_task_answers_alone_once_it_has_sought_its_peers_and_follows_each_round() {
    let state = table(&[("g1", NodeStatus::Alive)]);
    let (source, told) = told_source();
    let sought = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&sought);
    let (notify, changes) = watch::channel(0u64);
    let task = count_by_mesh(
        source,
        Arc::clone(&state),
        "g1".to_string(),
        move || (flag.load(Ordering::Relaxed), None),
        changes,
    );
    time::sleep(Duration::from_secs(600)).await;
    assert!(
        told.lock().is_empty(),
        "no answer before the peers are sought"
    );
    sought.store(true, Ordering::Relaxed);
    notify.send_modify(|v| *v += 1);
    task::yield_now().await;
    assert_eq!(*told.lock(), [1]);
    state
        .write()
        .extend([member("g2", "g2:7000", NodeStatus::Alive)]);
    notify.send_modify(|v| *v += 1);
    task::yield_now().await;
    assert_eq!(*told.lock(), [1, 2]);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_mesh_count_task_does_not_wake_every_second_while_nothing_changes() {
    let state = table(&[("g1", NodeStatus::Alive), ("g2", NodeStatus::Alive)]);
    let (source, told) = told_source();
    let reads = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&reads);
    let (_notify, changes) = watch::channel(0u64);
    let task = count_by_mesh(
        source,
        Arc::clone(&state),
        "g1".to_string(),
        move || {
            seen.fetch_add(1, Ordering::Relaxed);
            (true, None)
        },
        changes,
    );
    time::sleep(Duration::from_secs(10)).await;
    assert_eq!(*told.lock(), [2]);
    assert_eq!(
        reads.load(Ordering::Relaxed),
        1,
        "count task woke repeatedly while membership did not change"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_membership_notice_wakes_the_count_before_the_safety_read() {
    let state = table(&[("g1", NodeStatus::Alive), ("g2", NodeStatus::Alive)]);
    let (source, told) = told_source();
    let (notify, changes) = watch::channel(0u64);
    let task = count_by_mesh(
        source,
        Arc::clone(&state),
        "g1".to_string(),
        || (true, None),
        changes,
    );
    task::yield_now().await;
    assert_eq!(*told.lock(), [2]);

    if let Some(gone) = state.write().get_mut("g2") {
        gone.status = NodeStatus::Down as i32;
    }
    notify.send_modify(|v| *v += 1);
    task::yield_now().await;
    assert_eq!(*told.lock(), [2, 1]);

    state
        .write()
        .extend([member("g3", "g3:7000", NodeStatus::Alive)]);
    time::sleep(MESH_SAFETY_READ_PERIOD - Duration::from_secs(1)).await;
    assert_eq!(*told.lock(), [2, 1]);
    time::sleep(Duration::from_secs(1)).await;
    task::yield_now().await;
    assert_eq!(*told.lock(), [2, 1, 2]);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_closed_membership_watch_falls_back_to_the_safety_read_without_spinning() {
    let state = table(&[("g1", NodeStatus::Alive)]);
    let (source, told) = told_source();
    let reads = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&reads);
    let (notify, changes) = watch::channel(0u64);
    let task = count_by_mesh(
        source,
        Arc::clone(&state),
        "g1".to_string(),
        move || {
            seen.fetch_add(1, Ordering::Relaxed);
            (true, None)
        },
        changes,
    );
    task::yield_now().await;
    drop(notify);
    time::sleep(Duration::from_secs(10)).await;
    assert_eq!(reads.load(Ordering::Relaxed), 1);

    state
        .write()
        .extend([member("g2", "g2:7000", NodeStatus::Alive)]);
    time::sleep(MESH_SAFETY_READ_PERIOD).await;
    assert_eq!(*told.lock(), [1, 2]);
    task.abort();
}

#[test]
#[traced_test]
fn a_bootstrap_seed_floors_partial_discovery_and_retires_after_convergence() {
    let seed = NonZeroU32::new(4);
    let state = table(&[("g1", NodeStatus::Alive), ("g2", NodeStatus::Alive)]);
    let (source, told) = told_source();

    source.mesh_count(&state, "g1", (true, seed));
    assert!(logs_contain("--mesh-peer-urls"));
    state
        .write()
        .extend([member("g3", "g3:7000", NodeStatus::Alive)]);
    source.mesh_count(&state, "g1", (true, seed));
    assert_eq!(*told.lock(), [4]);

    state
        .write()
        .extend([member("g4", "g4:7000", NodeStatus::Alive)]);
    source.mesh_count(&state, "g1", (true, seed));
    assert!(logs_contain("bootstrap gateway count seed retired"));
    if let Some(gone) = state.write().get_mut("g4") {
        gone.status = NodeStatus::Down as i32;
    }
    source.mesh_count(&state, "g1", (true, seed));
    assert_eq!(*told.lock(), [4, 3]);
}

#[test]
#[traced_test]
fn a_bootstrap_seed_drops_to_live_membership_when_all_join_peers_are_sought() {
    let seed = NonZeroU32::new(4);
    let state = table(&[
        ("g1", NodeStatus::Alive),
        ("g2", NodeStatus::Alive),
        ("g3", NodeStatus::Alive),
    ]);
    let (source, told) = told_source();

    source.mesh_count(&state, "g1", (true, seed));
    assert!(logs_contain("--mesh-peer-urls"));
    source.mesh_count(&state, "g1", (true, None));
    assert!(logs_contain("bootstrap gateway count seed retired"));
    assert_eq!(*told.lock(), [4, 3]);

    let alone = table(&[("g1", NodeStatus::Alive)]);
    let (alone_source, alone_told) = told_source();
    alone_source.mesh_count(&alone, "g1", (false, seed));
    assert!(alone_told.lock().is_empty());
    alone_source.mesh_count(&alone, "g1", (true, None));
    assert_eq!(*alone_told.lock(), [1]);

    let larger = table(&[
        ("g1", NodeStatus::Alive),
        ("g2", NodeStatus::Alive),
        ("g3", NodeStatus::Alive),
        ("g4", NodeStatus::Alive),
        ("g5", NodeStatus::Alive),
    ]);
    let (larger_source, larger_told) = told_source();
    larger_source.mesh_count(&larger, "g1", (true, seed));
    assert_eq!(*larger_told.lock(), [5]);
}

#[test]
#[traced_test]
fn a_direct_startup_seed_logs_retirement_when_all_join_peers_fail() {
    let seed = NonZeroU32::new(4);
    let alone = table(&[("g1", NodeStatus::Alive)]);
    let (unseeded, unseeded_told) = told_source();
    unseeded.mesh_count(&alone, "g1", (true, None));
    assert_eq!(*unseeded_told.lock(), [1]);
    assert!(!logs_contain("bootstrap gateway count seed retired"));

    let (source, told) = told_source();
    let source = source.with_seeded(true);
    source.mesh_count(&alone, "g1", (false, seed));
    assert!(told.lock().is_empty());
    assert!(!logs_contain("bootstrap gateway count seed retired"));

    source.mesh_count(&alone, "g1", (true, None));
    assert_eq!(*told.lock(), [1]);
    assert!(logs_contain("bootstrap gateway count seed retired"));
}

#[test]
fn one_source_states_the_count_and_a_controller_comes_first() {
    let selecting = MeshDiscoveryConfig {
        router_selector: [("role".to_owned(), "router".to_owned())].into(),
        ..MeshDiscoveryConfig::default()
    };
    let unselected = MeshDiscoveryConfig::default();
    let cases = [
        (true, Some(&selecting), true, CountSource::Controller),
        (true, None, false, CountSource::Controller),
        (false, Some(&selecting), true, CountSource::Pods),
        (false, Some(&selecting), false, CountSource::Pods),
        (false, Some(&unselected), true, CountSource::Mesh),
        (false, None, true, CountSource::Mesh),
        (false, Some(&unselected), false, CountSource::Alone),
        (false, None, false, CountSource::Alone),
    ];
    for (controller, watch, mesh, source) in cases {
        let chosen = count_source(controller, watch, mesh);
        assert_eq!(chosen, source, "{controller} {watch:?} {mesh}");
    }
}
