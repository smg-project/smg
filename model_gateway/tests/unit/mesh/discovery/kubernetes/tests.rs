use std::sync::Arc;

use k8s_openapi::apimachinery::pkg::apis::meta::v1::Time;
use smg_mesh::{
    gossip::{NodeState, NodeStatus},
    status_of, ClusterState,
};
use smg_service_discovery::testing::make_labeled_pod;
use tracing_test::traced_test;

use super::*;

/// The membership table of a gateway the tests' pods are not.
fn members(state: &ClusterState) -> MemberTable {
    MemberTable::new(Arc::clone(state), "this-gateway")
}

fn router_config_and_pod() -> (MeshDiscoveryConfig, Pod) {
    let mut router_selector = HashMap::new();
    router_selector.insert("role".to_string(), "router".to_string());
    let config = MeshDiscoveryConfig {
        router_selector,
        ..Default::default()
    };
    let mut pod = make_labeled_pod("r1", "10.1.0.1", &[("role", "router")]);
    pod.metadata.annotations = Some(
        [("sglang.ai/mesh-port".to_string(), "7100".to_string())]
            .into_iter()
            .collect(),
    );
    (config, pod)
}

#[test]
fn test_apply_router_event_apply_then_delete() {
    let (mut config, pod, _) = router_namesakes();
    config.namespace.clone_from(&pod.metadata.namespace);
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();

    routers.apply_router_event(
        &Event::Apply(pod.clone()),
        &config,
        &members(&cluster_state),
        7000,
    );
    {
        let state = cluster_state.read();
        let node = state.get("r1").unwrap();
        assert_eq!(node.status, NodeStatus::Alive as i32);
        assert_eq!(node.address, "10.1.0.1:7100");
    }

    routers.apply_router_event(&Event::Delete(pod), &config, &members(&cluster_state), 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().status,
        NodeStatus::Down as i32
    );
}

/// A membership change the discovery watcher makes writes the same
/// transition line as the gossip loop and the probe handler, once per
/// change and naming the status held before: a ready pod that joins, a
/// ready pod at another address (the address held before is named), a
/// deleted pod, a replacement pod at another address after a delete. A ready pod seen
/// again at its address changes nothing and writes no second line.
#[test]
fn a_pod_event_that_changes_the_membership_writes_the_transition_line() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let (config, mut pod) = router_config_and_pod();
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();

    routers.apply_router_event(
        &Event::Apply(pod.clone()),
        &config,
        &members(&cluster_state),
        7000,
    );
    assert!(logs.contain("Member r1 is Alive at version 1 (a ready pod at 10.1.0.1:7100)"));
    routers.apply_router_event(
        &Event::Apply(pod.clone()),
        &config,
        &members(&cluster_state),
        7000,
    );
    logs.assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains("Member r1 is Alive"))
            .count()
        {
            1 => Ok(()),
            n => Err(format!("{n} lines for one join")),
        }
    });

    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("10.1.0.2".to_string());
    }
    routers.apply_router_event(
        &Event::Apply(pod.clone()),
        &config,
        &members(&cluster_state),
        7000,
    );
    assert!(logs.contain(
        "Member r1 is Alive at version 3 (a ready pod at 10.1.0.2:7100; was Alive at 10.1.0.1:7100)"
    ));

    routers.apply_router_event(
        &Event::Delete(pod.clone()),
        &config,
        &members(&cluster_state),
        7000,
    );
    assert!(logs.contain("Member r1 is Down at version 4 (a deleted pod; was Alive)"));

    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("10.1.0.3".to_string());
    }
    routers.apply_router_event(&Event::Apply(pod), &config, &members(&cluster_state), 7000);
    assert!(logs.contain(
        "Member r1 is Alive at version 5 (a ready pod at 10.1.0.3:7100; was Down at 10.1.0.2:7100)"
    ));
}

#[test]
fn a_withdrawal_logs_each_changed_name_once() {
    use crate::observability::logging::test_support::every_line;

    let (config, blue, _) = router_namesakes();
    for (event, status) in [
        (Event::Apply(not_ready(blue.clone())), "Suspected"),
        (Event::Apply(terminating(blue.clone())), "Down"),
        (Event::Delete(blue.clone()), "Down"),
        (Event::InitDone, "Down"),
    ] {
        let state = gateway_at("this-gateway", "10.1.0.8:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
        apply(Event::Apply(blue.clone()));
        let member = live_member("r1", "10.1.0.1:7100");
        state.write().insert(member.name.clone(), member);
        if matches!(event, Event::InitDone) {
            apply(Event::Init);
        }
        let logs = every_line();
        apply(event);
        for (name, version) in [("blue/r1", 2), ("r1", 4)] {
            let message = format!("Member {name} is {status} at version {version} ");
            logs.assert(|lines| {
                match lines.iter().filter(|line| line.contains(&message)).count() {
                    1 => Ok(()),
                    count => Err(format!("{count} lines for {message}")),
                }
            });
        }
    }
}

#[test]
fn test_apply_router_event_terminating_marks_down() {
    let (config, mut pod) = router_config_and_pod();
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();

    routers.apply_router_event(
        &Event::Apply(pod.clone()),
        &config,
        &members(&cluster_state),
        7000,
    );
    pod.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    routers.apply_router_event(&Event::Apply(pod), &config, &members(&cluster_state), 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().status,
        NodeStatus::Down as i32
    );
}

/// A pod not ready suspects an `Alive` member at its name, whatever its
/// address, at the event, as main does; a suspicion or a leave stands.
#[test]
fn a_pod_not_ready_suspects_its_live_member() {
    let (config, pod) = router_config_and_pod();
    let mut wrong = Vec::new();
    for (status, address, after) in [
        (NodeStatus::Alive, "10.1.0.1:7100", NodeStatus::Suspected),
        (NodeStatus::Alive, "10.9.0.1:7100", NodeStatus::Suspected),
        (
            NodeStatus::Suspected,
            "10.1.0.1:7100",
            NodeStatus::Suspected,
        ),
        (NodeStatus::Leaving, "10.1.0.1:7100", NodeStatus::Leaving),
    ] {
        let word = NodeState {
            name: "r1".to_string(),
            address: address.to_string(),
            status: status as i32,
            version: 3,
            ..NodeState::default()
        };
        let cluster_state: ClusterState = Arc::default();
        let mut routers = RouterPods::default();
        cluster_state.write().insert(word.name.clone(), word);
        let event = Event::Apply(not_ready(pod.clone()));
        routers.apply_router_event(&event, &config, &members(&cluster_state), 7000);
        let held = status_of(&cluster_state.read()["r1"]);
        if held != after {
            wrong.push(format!("{status:?} at {address}: {held:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn test_apply_router_event_brackets_ipv6_addresses() {
    let (config, mut pod) = router_config_and_pod();
    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("fd00::1".to_string());
    }
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();

    routers.apply_router_event(&Event::Apply(pod), &config, &members(&cluster_state), 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().address,
        "[fd00::1]:7100"
    );
}

#[test]
fn an_unparsable_pod_ip_supplies_no_ready_address() {
    let (config, mut pod) = router_config_and_pod();
    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("not-an-ip".to_string());
    }
    assert!(pod_address(&pod, "r1", &config, 7000).is_none());
}

#[traced_test]
#[test]
fn test_invalid_mesh_port_annotation_warns_and_falls_back() {
    let (config, mut pod) = router_config_and_pod();
    pod.metadata.annotations = Some(
        [("sglang.ai/mesh-port".to_string(), "not-a-port".to_string())]
            .into_iter()
            .collect(),
    );
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();

    routers.apply_router_event(&Event::Apply(pod), &config, &members(&cluster_state), 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().address,
        "10.1.0.1:7000",
        "an unusable annotation must fall back to the configured mesh port"
    );
    assert!(logs_contain("invalid sglang.ai/mesh-port annotation"));
}

#[traced_test]
#[test]
fn test_zero_mesh_port_annotation_is_rejected() {
    let (config, mut pod) = router_config_and_pod();
    pod.metadata.annotations = Some(
        [("sglang.ai/mesh-port".to_string(), "0".to_string())]
            .into_iter()
            .collect(),
    );
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();

    routers.apply_router_event(&Event::Apply(pod), &config, &members(&cluster_state), 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().address,
        "10.1.0.1:7000"
    );
    assert!(logs_contain("invalid sglang.ai/mesh-port annotation"));
}

#[test]
fn test_apply_router_event_ignores_non_router_pods() {
    let (config, _) = router_config_and_pod();
    let cluster_state: ClusterState = Arc::default();
    let mut routers = RouterPods::default();
    let worker = make_labeled_pod("w1", "10.1.0.9", &[("app", "sglang")]);

    routers.apply_router_event(
        &Event::Apply(worker),
        &config,
        &members(&cluster_state),
        7000,
    );
    assert!(cluster_state.read().is_empty());
}

#[tokio::test]
async fn test_start_mesh_discovery_refuses_an_empty_selector() {
    // An empty selector must not open an unfiltered, cluster-wide Pod
    // watch: refuse before a client is even built.
    let err = start_mesh_discovery(MeshDiscoveryConfig::default(), None, 7000, None)
        .await
        .expect_err("disabled mesh discovery must not start a watch");
    assert!(
        err.to_string().contains("disabled"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_is_enabled_requires_a_selector() {
    assert!(!MeshDiscoveryConfig::default().is_enabled());
    let (config, _) = router_config_and_pod();
    assert!(config.is_enabled());
}

#[test]
fn test_label_selector_serializes_router_selector() {
    let mut router = HashMap::new();
    router.insert("app".to_string(), "smg".to_string());
    let config = MeshDiscoveryConfig {
        router_selector: router,
        ..Default::default()
    };
    assert_eq!(config.label_selector(), "app=smg");
}

#[test]
fn test_label_selector_empty_when_unset() {
    assert!(MeshDiscoveryConfig::default().label_selector().is_empty());
}

#[test]
fn test_build_watcher_config_pushes_router_selector() {
    let mut router = HashMap::new();
    router.insert("app".to_string(), "smg".to_string());
    let config = MeshDiscoveryConfig {
        router_selector: router,
        ..Default::default()
    };
    let watcher_config = build_watcher_config("router", &config.label_selector());
    assert_eq!(watcher_config.label_selector.as_deref(), Some("app=smg"));
}

#[traced_test]
#[test]
fn test_build_watcher_config_logs_router_kind_with_empty_selector() {
    let _ = build_watcher_config("router", "");
    assert!(logs_contain("Starting K8s router watcher"));
    assert!(logs_contain("selector: ''"));
}

fn router_pod(name: &str) -> Pod {
    make_labeled_pod(name, "10.1.0.9", &[("role", "router")])
}

fn in_phase(mut pod: Pod, phase: &str) -> Pod {
    if let Some(status) = pod.status.as_mut() {
        status.phase = Some(phase.to_string());
    }
    pod
}

/// No count inside a list, one at each change, never under 1.
#[test]
fn the_watch_counts_every_ready_router_pod() {
    let (config, r1) = router_config_and_pod();
    let (r2, r3) = (router_pod("r2"), router_pod("r3"));
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r1.clone())), None);
    let pending = not_ready(in_phase(r2.clone(), "Pending"));
    assert_eq!(heard(Event::InitApply(pending)), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
    assert_eq!(heard(Event::Apply(r2.clone())), NonZeroU32::new(2));
    assert_eq!(heard(Event::Apply(r3.clone())), NonZeroU32::new(3));
    assert_eq!(heard(Event::Apply(r3.clone())), None);
    let failed = not_ready(in_phase(r3, "Failed"));
    assert_eq!(heard(Event::Apply(failed)), NonZeroU32::new(2));
    let mut ending = r2;
    ending.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    assert_eq!(heard(Event::Apply(ending.clone())), NonZeroU32::new(1));
    assert_eq!(heard(Event::Delete(ending)), None);
    let worker = make_labeled_pod("w1", "10.2.0.1", &[("role", "worker")]);
    assert_eq!(heard(Event::Apply(worker)), None);
    assert_eq!(heard(Event::Delete(r1)), None);
}

fn not_ready(mut pod: Pod) -> Pod {
    let conditions = pod.status.as_mut().and_then(|s| s.conditions.as_mut());
    for condition in conditions.into_iter().flatten() {
        condition.status = "False".to_string();
    }
    pod
}

#[test]
fn a_running_pod_that_is_not_ready_counts_for_no_gateway() {
    let (config, r1) = router_config_and_pod();
    let r2 = router_pod("r2");
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r1)), None);
    assert_eq!(heard(Event::InitApply(not_ready(r2.clone()))), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
    assert_eq!(heard(Event::Apply(r2.clone())), NonZeroU32::new(2));
    assert_eq!(heard(Event::Apply(not_ready(r2))), NonZeroU32::new(1));
}

#[test]
fn a_terminating_pod_counts_for_no_gateway_while_it_is_still_ready() {
    let (config, r1) = router_config_and_pod();
    let r2 = router_pod("r2");
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r1)), None);
    assert_eq!(heard(Event::InitApply(r2.clone())), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(2));
    let mut ending = r2;
    ending.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    assert_eq!(heard(Event::Apply(ending)), NonZeroU32::new(1));
}

/// A fleet that starts together: no pod is Ready yet, its own included.
#[test]
fn a_first_list_with_no_ready_pod_answers_1() {
    let (config, r1) = router_config_and_pod();
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(not_ready(r1))), None);
    assert_eq!(heard(Event::InitApply(not_ready(router_pod("r2")))), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
}

#[test]
fn a_router_pod_that_goes_takes_one_from_the_count() {
    let (config, r1) = router_config_and_pod();
    let (r2, r3) = (router_pod("r2"), router_pod("r3"));
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);
    assert_eq!(heard(Event::Init), None);
    for pod in [&r1, &r2, &r3] {
        assert_eq!(heard(Event::InitApply(pod.clone())), None);
    }
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(3));
    assert_eq!(heard(Event::Delete(r3.clone())), NonZeroU32::new(2));
}

#[test]
fn the_watch_tells_router_pods_apart_by_uid() {
    let (config, r1) = router_config_and_pod();
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r1.clone())), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
    let mut namesake = r1.clone();
    namesake.metadata.namespace = Some("other".to_string());
    namesake.metadata.uid = Some("uid-r1-other".to_string());
    assert_eq!(heard(Event::Apply(namesake)), NonZeroU32::new(2));
    let mut unnamed = r1;
    unnamed.metadata.uid = None;
    assert_eq!(heard(Event::Apply(unnamed.clone())), None);
    assert_eq!(heard(Event::Delete(unnamed)), None);
}

#[test]
fn a_list_read_again_drops_the_router_pods_that_went() {
    let (config, r1) = router_config_and_pod();
    let r2 = router_pod("r2");
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
    assert_eq!(heard(Event::Apply(r1)), None);
    assert_eq!(heard(Event::Apply(r2.clone())), NonZeroU32::new(2));
    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r2)), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
}

fn router_namesakes() -> (MeshDiscoveryConfig, Pod, Pod) {
    let (config, mut blue) = router_config_and_pod();
    blue.metadata.namespace = Some("blue".into());
    let mut green = blue.clone();
    green.metadata.namespace = Some("green".into());
    green.metadata.uid = Some("uid-green".into());
    green.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.2".into());
    (config, blue, green)
}

fn terminating(mut pod: Pod) -> Pod {
    pod.metadata.deletion_timestamp = Some(Time(Default::default()));
    pod
}

fn live_member(name: &str, address: &str) -> NodeState {
    NodeState {
        name: name.into(),
        address: address.into(),
        status: NodeStatus::Alive as i32,
        version: 3,
        ..NodeState::default()
    }
}

fn gateway_at(name: &str, address: &str) -> ClusterState {
    let state = ClusterState::default();
    let own = live_member(name, address);
    state.write().insert(own.name.clone(), own);
    state
}

fn has_ready_peer(state: &ClusterState, socket: &str) -> bool {
    state.read().values().any(|node| {
        node.address == socket
            && status_of(node) == NodeStatus::Alive
            && smg_mesh::is_discovered(node)
    })
}

#[test]
fn each_gateway_probes_the_remote_namesakes_and_counts_both_uids_in_either_order() {
    use Event::{Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let blue_addr = "10.1.0.1:7100";
    let green_addr = "10.1.0.2:7100";
    for (name, local) in [
        ("blue-gateway", blue_addr),
        ("green-gateway", green_addr),
        ("blue/r1", blue_addr),
        ("green/r1", green_addr),
        ("r1", blue_addr),
        ("observer", "10.1.0.8:7000"),
    ] {
        for (first, second) in [(&blue, &green), (&green, &blue)] {
            let state = gateway_at(name, local);
            let table = MemberTable::new(Arc::clone(&state), name);
            let mut routers = RouterPods::default();
            let mut apply = |event| {
                routers.apply_router_event(&event, &config, &table, 7000);
                routers.heard(&event, &config)
            };
            assert_eq!(apply(Init), None);
            assert_eq!(apply(InitApply(first.clone())), None);
            assert_eq!(apply(InitApply(second.clone())), None);
            assert_eq!(apply(InitDone), NonZeroU32::new(2));

            for (key, address) in [("blue/r1", blue_addr), ("green/r1", green_addr)] {
                let remote = address != local;
                assert_eq!(
                    has_ready_peer(&state, address),
                    remote,
                    "{name} watching {key}"
                );
                let held = state.read();
                assert_eq!(
                    held.contains_key(key),
                    remote || name == key,
                    "{name} watching {key}"
                );
                let probe = format!("probe-pod:{key}");
                assert_eq!(held[name].metadata.contains_key(&probe), remote, "{key}");
                if remote {
                    assert_eq!(held[key].address, address);
                    assert_eq!(status_of(&held[key]), NodeStatus::Alive);
                }
            }
        }
    }
}

#[test]
fn a_relist_keeps_the_ready_namesake_when_the_previous_router_stops_serving() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};
    use NodeStatus::{Alive, Down, Suspected};

    let (config, blue, green) = router_namesakes();
    let mut no_ip = terminating(blue.clone());
    no_ip.status = None;
    for (old, expected) in [
        (None, Down),
        (Some(no_ip), Down),
        (Some(not_ready(blue.clone())), Suspected),
        (Some(blue.clone()), Alive),
    ] {
        for green_first in [false, true] {
            let state = gateway_at("this-gateway", "10.1.0.8:7000");
            let table = members(&state);
            let mut routers = RouterPods::default();
            let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
            apply(Apply(blue.clone()));
            apply(Init);
            if green_first {
                apply(InitApply(green.clone()));
                apply(Init);
                assert!(has_ready_peer(&state, "10.1.0.1:7100"), "interrupted list");
                apply(InitApply(green.clone()));
            }
            if let Some(pod) = &old {
                apply(InitApply(pod.clone()));
            }
            if !green_first {
                apply(InitApply(green.clone()));
            }
            apply(InitDone);
            assert!(has_ready_peer(&state, "10.1.0.2:7100"), "completed relist");
            assert_eq!(status_of(&state.read()["blue/r1"]), expected);
            let ready = state.read()["green/r1"].clone();
            assert_eq!(status_of(&ready), Alive);
            assert_eq!(ready.address, "10.1.0.2:7100");
            let key = "probe-pod:green/r1";
            let report = state.read()["this-gateway"].metadata[key].clone();
            apply(Delete(blue.clone()));
            assert_eq!(state.read()["green/r1"], ready);
            assert_eq!(state.read()["this-gateway"].metadata[key], report);
        }
    }
}

fn answered_as(state: &ClusterState, pod: &str, member: &str) -> NodeState {
    let mut held = state.write();
    let alias = held.get_mut(pod).expect("discovered pod");
    alias.status = NodeStatus::Down as i32;
    alias.version += 1;
    alias
        .metadata
        .get_mut("discovered")
        .expect("discovery marker")
        .extend_from_slice(member.as_bytes());
    let own = &mut held
        .get_mut("this-gateway")
        .expect("watching gateway")
        .metadata;
    own.insert(format!("pod-member:{pod}"), member.as_bytes().to_vec());
    own.insert(format!("member-pod:{member}"), pod.as_bytes().to_vec());
    let confirmed = live_member(member, "10.9.0.1:7100");
    held.insert(confirmed.name.clone(), confirmed.clone());
    confirmed
}

#[test]
fn a_cluster_watch_withdraws_the_member_named_for_its_pod() {
    use Event::{Apply, Delete, Init, InitDone};
    use NodeStatus::{Alive, Down, Suspected};

    let (config, pod, green) = router_namesakes();
    for (event, expected) in [
        (Delete(pod.clone()), Down),
        (Apply(terminating(pod.clone())), Down),
        (Apply(not_ready(pod.clone())), Suspected),
        (InitDone, Down),
        (Delete(green.clone()), Alive),
        (Apply(terminating(green.clone())), Alive),
        (Apply(not_ready(green.clone())), Alive),
    ] {
        let state = gateway_at("this-gateway", "10.1.0.8:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
        apply(Apply(pod.clone()));
        answered_as(&state, "blue/r1", "r1");
        apply(Apply(green.clone()));
        if matches!(event, InitDone) {
            apply(Init);
        }
        apply(event);
        let held = &state.read()["r1"];
        assert_eq!(status_of(held), expected);
        assert_eq!(held.address, "10.9.0.1:7100");
    }
}

#[test]
fn an_unavailable_namesake_can_only_withdraw_the_member_at_its_socket() {
    use NodeStatus::{Alive, Down, Suspected};

    let (config, blue, green) = router_namesakes();
    let mut no_ip = terminating(green.clone());
    no_ip.status = None;
    for (pod, expected) in [
        (not_ready(blue.clone()), Suspected),
        (terminating(blue), Down),
        (not_ready(green.clone()), Alive),
        (terminating(green), Alive),
        (no_ip, Alive),
    ] {
        let state = gateway_at("this-gateway", "10.1.0.8:7000");
        let member = live_member("r1", "10.1.0.1:7100");
        state.write().insert(member.name.clone(), member);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Event::Apply(pod), &config, &members(&state), 7000);
        let held = state.read();
        assert_eq!(status_of(&held["r1"]), expected);
        assert!(!held["this-gateway"]
            .metadata
            .keys()
            .any(|key| key.starts_with("probe-pod:")));
    }
}

#[test]
fn a_corrected_socket_on_an_unavailable_pod_applies_through_removal() {
    use NodeStatus::{Down, Suspected};

    let (config, blue, _) = router_namesakes();
    let mut fallback = not_ready(blue.clone());
    fallback.metadata.annotations = None;
    let ending = terminating(blue.clone());
    let mut no_ip = ending.clone();
    no_ip.status = None;
    for (original, corrected, expected) in [
        (fallback.clone(), not_ready(blue.clone()), Suspected),
        (fallback.clone(), ending.clone(), Down),
        (terminating(fallback), ending.clone(), Down),
        (no_ip, ending, Down),
    ] {
        let state = gateway_at("this-gateway", "10.1.0.8:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
        apply(Event::Apply(original));
        let member = live_member("r1", "10.1.0.1:7100");
        state.write().insert(member.name.clone(), member.clone());
        apply(Event::Apply(corrected));
        assert_eq!(status_of(&state.read()["r1"]), expected);
        state.write().insert(member.name.clone(), member);
        apply(Event::Delete(blue.clone()));
        assert_eq!(status_of(&state.read()["r1"]), Down);
    }
}

#[test]
fn a_new_uid_can_reuse_a_retired_alias_after_removal() {
    let (config, pod, _) = router_namesakes();
    let mut replacement = pod.clone();
    replacement.metadata.uid = Some("new".into());
    let ending = terminating(pod.clone());
    for removal in [
        vec![Event::Delete(pod.clone())],
        vec![Event::Init, Event::InitDone],
        vec![Event::Apply(ending.clone()), Event::Delete(ending)],
    ] {
        let state = gateway_at("this-gateway", "10.1.0.8:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
        apply(Event::Apply(pod.clone()));
        let old = answered_as(&state, "blue/r1", "old");
        for event in removal {
            apply(event);
        }
        apply(Event::Apply(replacement.clone()));
        apply(Event::Delete(pod.clone()));
        let held = state.read();
        assert_eq!(status_of(&held["blue/r1"]), NodeStatus::Alive);
        assert_eq!(held["blue/r1"].address, "10.1.0.1:7100");
        assert_eq!(held["old"], old);
        let watch = &held["this-gateway"].metadata;
        assert!(!watch.contains_key("pod-member:blue/r1"));
        assert!(!watch.contains_key("member-pod:old"));
    }
}

#[test]
fn withdrawal_uses_the_pods_identity_even_when_its_address_is_missing() {
    let (config, old) = router_config_and_pod();
    let mut replacement = old.clone();
    replacement.metadata.uid = Some("replacement".into());
    let mut missing = replacement.clone();
    missing.status = None;
    for (event, expected) in [
        (Event::Delete(old.clone()), NodeStatus::Alive),
        (Event::Delete(missing.clone()), NodeStatus::Down),
        (Event::Apply(missing), NodeStatus::Suspected),
    ] {
        let state = ClusterState::default();
        let mut routers = RouterPods::default();
        let table = members(&state);
        for event in [
            Event::Apply(old.clone()),
            Event::Init,
            Event::InitApply(replacement.clone()),
            Event::InitDone,
            event,
        ] {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        assert_eq!(status_of(&state.read()["r1"]), expected);
    }
}

#[test]
fn a_relist_keeps_the_address_confirmed_before_a_replacement_was_listed() {
    use NodeStatus::{Alive, Suspected};

    let (config, old) = router_config_and_pod();
    for status in [Alive, Suspected] {
        for ip in ["10.1.0.1", "10.1.0.2"] {
            let state = ClusterState::default();
            let mut routers = RouterPods::default();
            let table = members(&state);
            let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
            apply(Event::Apply(old.clone()));
            let confirmed = NodeState {
                name: "r1".into(),
                address: "10.9.0.1:7100".into(),
                status: status as i32,
                version: 3,
                ..NodeState::default()
            };
            state.write().insert("r1".into(), confirmed.clone());
            let mut replacement = old.clone();
            replacement.metadata.uid = Some("replacement".into());
            replacement.status.as_mut().expect("pod status").pod_ip = Some(ip.into());
            apply(Event::Init);
            apply(Event::InitApply(replacement));
            apply(Event::InitDone);
            apply(Event::Delete(old.clone()));
            assert_eq!(state.read()["r1"], confirmed, "{status:?}, {ip}");
        }
    }
}

#[test]
fn only_a_completed_list_withdraws_missing_pods_from_the_mesh() {
    use NodeStatus::{Alive, Down, Leaving};

    let (config, pod) = router_config_and_pod();
    for (before, after) in [(Alive, Down), (Leaving, Leaving)] {
        let state = ClusterState::default();
        let mut routers = RouterPods::default();
        let own = NodeState {
            name: "this-gateway".into(),
            address: "10.1.0.8:7000".into(),
            status: Alive as i32,
            version: 1,
            ..NodeState::default()
        };
        let peer = NodeState {
            name: "r1".into(),
            address: "10.1.0.1:7100".into(),
            status: before as i32,
            version: 5,
            ..NodeState::default()
        };
        state.write().insert(own.name.clone(), own.clone());
        state.write().insert(peer.name.clone(), peer.clone());
        let table = members(&state);
        let mut apply = |event| routers.apply_router_event(&event, &config, &table, 7000);
        apply(Event::Init);
        apply(Event::InitApply(pod.clone()));
        apply(Event::InitDone);
        assert_ne!(state.read()[&own.name], own, "the pod supplied a socket");

        apply(Event::Init);
        apply(Event::InitApply(router_pod("r2")));
        apply(Event::Init);
        assert_eq!(state.read()["r1"], peer, "interrupted list");
        apply(Event::InitApply(pod.clone()));
        apply(Event::InitDone);
        assert_eq!(state.read()["r1"], peer, "listed again");
        assert_eq!(status_of(&state.read()["r2"]), Down, "absent from the list");

        apply(Event::Init);
        assert_ne!(state.read()[&own.name], own, "list still open");
        apply(Event::InitDone);
        assert_eq!(status_of(&state.read()["r1"]), after);
        assert_eq!(state.read()[&own.name], own, "no remaining pod sockets");
    }
}

#[traced_test]
#[test]
fn a_list_of_no_router_pod_is_said_in_a_warning() {
    let (mut config, r1) = router_config_and_pod();
    config.namespace = Some("routers".to_string());
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(not_ready(r1))), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
    assert!(!logs_contain("matches no pod"), "a list of one router pod");
    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitDone), None, "the count read 1 before");
    assert!(logs_contain(
        "The router selector 'role=router' matches no pod (namespace: routers): the count of \
         gateways reads 1, so this gateway takes the whole of a share of auto"
    ));
}

/// A member's word at its pod's address stands while its pod is ready: a
/// gateway named for its pod, as the chart names it, keeps its entry.
#[test]
fn a_members_word_at_its_pods_address_stands_whatever_its_pod_does() {
    let (config, pod) = router_config_and_pod();
    let mut moved = Vec::new();
    for status in [NodeStatus::Alive, NodeStatus::Suspected] {
        let word = NodeState {
            name: "r1".to_string(),
            address: "10.1.0.1:7100".to_string(),
            status: status as i32,
            version: 3,
            ..NodeState::default()
        };
        let cluster_state: ClusterState = Arc::default();
        let mut routers = RouterPods::default();
        cluster_state
            .write()
            .insert(word.name.clone(), word.clone());
        let events = [
            ("ready", Event::Apply(pod.clone())),
            ("ready again", Event::Apply(pod.clone())),
        ];
        for (what, event) in events {
            routers.apply_router_event(&event, &config, &members(&cluster_state), 7000);
            let held = status_of(&cluster_state.read()["r1"]);
            if cluster_state.read()["r1"] != word {
                moved.push(format!("{status:?} after a pod {what}: {held:?}"));
            }
        }
    }
    assert!(moved.is_empty(), "{moved:?}");
}

/// A relist can find a replacement without seeing the old pod's deletion.
#[test]
fn a_first_ready_pod_replaces_only_a_down_member() {
    let (config, pod) = router_config_and_pod();
    let words = [
        (NodeStatus::Alive, "10.9.0.1:7100"),
        (NodeStatus::Suspected, "10.9.0.1:7100"),
        (NodeStatus::Leaving, "10.9.0.1:7100"),
        (NodeStatus::Down, "10.1.0.1:7100"),
        (NodeStatus::Leaving, "10.1.0.1:7100"),
    ];
    for (status, address) in words {
        let cluster_state: ClusterState = Arc::default();
        let mut routers = RouterPods::default();
        let word = NodeState {
            name: "r1".to_string(),
            address: address.to_string(),
            status: status as i32,
            version: 1,
            ..NodeState::default()
        };
        cluster_state
            .write()
            .insert(word.name.clone(), word.clone());
        for event in [Event::InitApply(pod.clone()), Event::Apply(pod.clone())] {
            routers.apply_router_event(&event, &config, &members(&cluster_state), 7000);
            let written = cluster_state.read()["r1"].clone();
            if status == NodeStatus::Down {
                assert_eq!(
                    (written.address.as_str(), status_of(&written)),
                    ("10.1.0.1:7100", NodeStatus::Alive),
                    "{status:?} at {address}"
                );
                assert!(smg_mesh::is_discovered(&written));
            } else {
                assert_eq!(written, word);
            }
        }
    }
}

/// The watch writes nothing over this gateway's own entry, nor a pod at its
/// address: its pod ready at another address than the one it advertises,
/// or under another name at its address, leaves the table as it was.
#[test]
fn a_ready_pod_leaves_this_gateways_own_entry() {
    let (config, pod) = router_config_and_pod();
    for (name, address) in [("r1", "10.9.0.1:7100"), ("Mesh_ab", "10.1.0.1:7100")] {
        let own = NodeState {
            name: name.to_string(),
            address: address.to_string(),
            status: NodeStatus::Alive as i32,
            version: 1,
            ..NodeState::default()
        };
        let cluster_state: ClusterState = Arc::default();
        let mut routers = RouterPods::default();
        cluster_state.write().insert(own.name.clone(), own.clone());
        let members = MemberTable::new(Arc::clone(&cluster_state), name);
        routers.apply_router_event(&Event::Apply(pod.clone()), &config, &members, 7000);
        let table: Vec<_> = cluster_state.read().values().cloned().collect();
        assert_eq!(table, vec![own], "this gateway named {name} at {address}");
    }
}

/// A deleted or terminating pod ends the member at its name at the event,
/// whoever wrote the entry and whatever address it advertises, as main does.
#[test]
fn a_deleted_pod_ends_the_member_at_its_name_whatever_its_address() {
    let (config, pod) = router_config_and_pod();
    let mut terminating = pod.clone();
    terminating.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    let events = [
        ("deleted", Event::Delete(pod)),
        ("terminating", Event::Apply(terminating)),
    ];
    let mut wrong = Vec::new();
    for (what, event) in events {
        for address in ["10.1.0.1:7100", "10.9.0.1:7100"] {
            let word = NodeState {
                name: "r1".to_string(),
                address: address.to_string(),
                status: NodeStatus::Alive as i32,
                version: 3,
                ..NodeState::default()
            };
            let cluster_state: ClusterState = Arc::default();
            let mut routers = RouterPods::default();
            cluster_state
                .write()
                .insert(word.name.clone(), word.clone());
            routers.apply_router_event(&event, &config, &members(&cluster_state), 7000);
            let held = cluster_state.read()["r1"].clone();
            let expected = NodeState {
                status: NodeStatus::Down as i32,
                version: 4,
                ..word
            };
            if held != expected {
                wrong.push(format!("a pod {what}, the member at {address}: {held:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Termination and removal void peer probes; seeing a terminating pod again does not.
#[test]
fn a_terminating_pod_seen_again_keeps_the_peer_probe_report() {
    let (config, pod) = router_config_and_pod();
    let state = ClusterState::default();
    let own = NodeState {
        name: "this-gateway".into(),
        address: "10.0.0.1:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::from([(
            "probe-peer:r1".to_owned(),
            [[0].as_slice(), &[0; 16], b"10.1.0.9:7100"].concat(),
        )]),
    };
    state.write().insert(own.name.clone(), own);
    let report = || state.read()["this-gateway"].metadata["probe-peer:r1"].clone();
    let table = members(&state);
    let mut routers = RouterPods::default();
    let mut ending = pod.clone();
    ending.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));

    routers.apply_router_event(&Event::Apply(pod), &config, &table, 7000);
    let before = report();
    routers.apply_router_event(&Event::Apply(ending.clone()), &config, &table, 7000);
    let terminating = report();
    assert_ne!(terminating, before, "termination voids earlier probes");
    for event in [
        Event::Apply(ending.clone()),
        Event::Init,
        Event::InitApply(ending.clone()),
        Event::InitDone,
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
        assert_eq!(report(), terminating, "a repeated sight voids nothing");
    }
    routers.apply_router_event(&Event::Delete(ending), &config, &table, 7000);
    assert_ne!(report(), terminating, "the removal voids probes again");
}

/// A relist that finds the pod replaced by a new pod already terminating
/// voids the old pod's probes at once, and keeps the new pod until its
/// removal is seen.
#[test]
fn a_terminating_replacement_in_a_relist_voids_the_old_pods_probes() {
    let (config, pod) = router_config_and_pod();
    let state = ClusterState::default();
    let own = NodeState {
        name: "this-gateway".into(),
        address: "10.0.0.1:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::from([(
            "probe-peer:r1".to_owned(),
            [[0].as_slice(), &[0; 16], b"10.1.0.9:7100"].concat(),
        )]),
    };
    state.write().insert(own.name.clone(), own);
    let report = || state.read()["this-gateway"].metadata["probe-peer:r1"].clone();
    let table = members(&state);
    let mut routers = RouterPods::default();
    let mut ending = pod.clone();
    ending.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    let mut replacement = ending.clone();
    replacement.metadata.uid = Some("uid-of-the-replacement".into());
    assert_ne!(replacement.metadata.uid, pod.metadata.uid);

    routers.apply_router_event(&Event::Apply(pod), &config, &table, 7000);
    routers.apply_router_event(&Event::Apply(ending), &config, &table, 7000);
    let old_pod_ending = report();
    routers.apply_router_event(&Event::Init, &config, &table, 7000);
    routers.apply_router_event(
        &Event::InitApply(replacement.clone()),
        &config,
        &table,
        7000,
    );
    let replaced = report();
    assert_ne!(
        replaced, old_pod_ending,
        "the replacement voids the old pod's probes"
    );
    routers.apply_router_event(&Event::InitDone, &config, &table, 7000);
    assert_eq!(report(), replaced, "the relist keeps the replacement");
    routers.apply_router_event(&Event::Apply(replacement), &config, &table, 7000);
    assert_eq!(report(), replaced, "a repeated sight voids nothing");
    routers.apply_router_event(&Event::Init, &config, &table, 7000);
    routers.apply_router_event(&Event::InitDone, &config, &table, 7000);
    assert_ne!(
        report(),
        replaced,
        "a list without the replacement confirms it gone"
    );
}
