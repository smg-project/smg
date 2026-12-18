use std::sync::Arc;

use k8s_openapi::apimachinery::pkg::apis::meta::v1::Time;
use smg_mesh::ClusterState;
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
    let (config, pod) = router_config_and_pod();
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
fn an_unparsable_pod_ip_supplies_no_socket() {
    let (config, mut pod) = router_config_and_pod();
    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("not-an-ip".to_string());
    }
    assert!(pod_socket(&pod, "r1", &config, 7000).is_none());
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

        let listed = state.read()[&own.name].clone();
        apply(Event::Init);
        assert_eq!(state.read()[&own.name], listed, "list still open");
        apply(Event::InitDone);
        assert_eq!(status_of(&state.read()["r1"]), after);
        let mut left = state.read()[&own.name].clone();
        left.metadata.retain(|key, _| !key.starts_with("pod-end"));
        assert_eq!(left, own, "no remaining pod sockets");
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

/// A cluster-wide watch writes a pod under its own name, the name the chart
/// gives its gateway, so the pod's end reaches its member wherever it advertises.
#[test]
fn a_cluster_wide_watch_withdraws_the_member_named_for_its_pod() {
    use NodeStatus::{Alive, Down, Suspected};

    let (config, blue, _) = router_namesakes();
    assert_eq!(config.namespace, None, "a cluster-wide watch");
    let mut wrong = Vec::new();
    for (what, event, expected) in [
        ("deleted", Event::Delete(blue.clone()), Down),
        ("terminating", Event::Apply(terminating(blue.clone())), Down),
        (
            "not ready",
            Event::Apply(not_ready(blue.clone())),
            Suspected,
        ),
    ] {
        for address in ["10.1.0.1:7100", "10.9.0.1:7100"] {
            let state = ClusterState::default();
            let table = members(&state);
            let mut routers = RouterPods::default();
            routers.apply_router_event(&Event::Apply(blue.clone()), &config, &table, 7000);
            let word = NodeState {
                name: "r1".into(),
                address: address.into(),
                status: Alive as i32,
                version: 3,
                ..NodeState::default()
            };
            state.write().insert(word.name.clone(), word);
            routers.apply_router_event(&event, &config, &table, 7000);
            let held = state.read().get("r1").map(status_of);
            if held != Some(expected) {
                wrong.push(format!("a pod {what}, its member at {address}: {held:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// While a pod holds its name, a namesake in another namespace writes nothing,
/// at its own socket or at the holder's.
#[traced_test]
#[test]
fn a_namesake_in_another_namespace_writes_nothing_while_the_first_pod_holds_the_name() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut green_at_blue = green.clone();
    green_at_blue.status.clone_from(&blue.status);
    let holders = [
        ("ready", blue.clone()),
        ("not ready", not_ready(blue.clone())),
        ("terminating", terminating(blue.clone())),
    ];
    let mut wrong = Vec::new();
    for (holding, holder) in &holders {
        for (at, namesake) in [("its own socket", &green), ("the holder's", &green_at_blue)] {
            let seen = [
                ("ready", vec![Apply(namesake.clone())]),
                ("not ready", vec![Apply(not_ready(namesake.clone()))]),
                ("terminating", vec![Apply(terminating(namesake.clone()))]),
                ("deleted", vec![Delete(namesake.clone())]),
                (
                    "listed first",
                    vec![
                        Init,
                        InitApply(namesake.clone()),
                        InitApply(holder.clone()),
                        InitDone,
                    ],
                ),
            ];
            for (what, events) in &seen {
                let table_after = |with_namesake: bool| {
                    let state = ClusterState::default();
                    let table = members(&state);
                    let mut routers = RouterPods::default();
                    for event in [Apply(blue.clone()), Apply(holder.clone())] {
                        routers.apply_router_event(&event, &config, &table, 7000);
                    }
                    for event in events {
                        let from_namesake = matches!(event,
                            Apply(pod) | InitApply(pod) | Delete(pod)
                                if pod.metadata.namespace.as_deref() == Some("green"));
                        if with_namesake || !from_namesake {
                            routers.apply_router_event(event, &config, &table, 7000);
                        }
                    }
                    let held = state.read().clone();
                    held
                };
                if table_after(true) != table_after(false) {
                    wrong.push(format!("holder {holding}, a namesake at {at} {what}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(logs_contain(
        "Router pod r1 in namespace green waits: mesh discovery follows the pod of that \
         name in namespace blue until it is gone"
    ));
}

/// A waiting namesake needs no event of its own to take the freed name.
#[test]
fn a_waiting_namesake_takes_the_name_at_its_latest_sight_once_the_holder_is_gone() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};
    use NodeStatus::{Alive, Down};

    let (config, blue, green) = router_namesakes();
    let mut blue_again = blue.clone();
    blue_again.metadata.uid = Some("uid-blue-again".into());
    let mut green_before = green.clone();
    green_before.metadata.uid = Some("uid-green-before".into());
    let (at_blue, at_green) = ("10.1.0.1:7100", "10.1.0.2:7100");
    let rows = [
        (
            "green replaced, then its old pod's late delete",
            vec![
                Apply(green_before.clone()),
                Apply(green.clone()),
                Delete(green_before),
                Delete(blue.clone()),
            ],
            (Alive, at_green),
        ),
        (
            "blue deleted",
            vec![Apply(green.clone()), Delete(blue.clone())],
            (Alive, at_green),
        ),
        (
            "blue left out of a list",
            vec![
                Apply(green.clone()),
                Init,
                InitApply(green.clone()),
                InitDone,
            ],
            (Alive, at_green),
        ),
        (
            "blue replaced, then deleted",
            vec![
                Apply(green.clone()),
                Apply(blue_again.clone()),
                Delete(blue_again),
            ],
            (Alive, at_green),
        ),
        (
            "green not ready by then",
            vec![
                Apply(green.clone()),
                Apply(not_ready(green.clone())),
                Delete(blue.clone()),
            ],
            (Down, at_blue),
        ),
        (
            "green deleted first",
            vec![
                Apply(green.clone()),
                Delete(green.clone()),
                Delete(blue.clone()),
            ],
            (Down, at_blue),
        ),
        (
            "green left out of a list",
            vec![
                Apply(green),
                Init,
                InitApply(blue.clone()),
                InitDone,
                Delete(blue.clone()),
            ],
            (Down, at_blue),
        ),
    ];
    let mut wrong = Vec::new();
    for (what, events, expected) in rows {
        let state = ClusterState::default();
        let table = members(&state);
        let mut routers = RouterPods::default();
        for event in std::iter::once(Apply(blue.clone())).chain(events) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let held = state.read()["r1"].clone();
        if (status_of(&held), held.address.as_str()) != expected {
            wrong.push(format!(
                "{what}: {:?} at {}",
                status_of(&held),
                held.address
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A handover leaves a peer's newer discovery at a socket neither pod was seen at.
#[test]
fn a_handover_leaves_a_peers_discovery_at_another_socket() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(blue.clone()), Apply(not_ready(green))] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let discovery = NodeState {
        name: "r1".into(),
        address: "10.1.0.3:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 9,
        metadata: HashMap::from([("discovered".to_owned(), Vec::new())]),
    };
    state
        .write()
        .insert(discovery.name.clone(), discovery.clone());
    routers.apply_router_event(&Delete(blue), &config, &table, 7000);
    assert_eq!(state.read()["r1"], discovery);
}

/// A namesake takes the name with what it did while waiting: a peer's discovery at its
/// first socket ends when it replaces its pod there, or when it goes after a port change.
#[test]
fn a_namesake_takes_the_name_with_each_sight_it_had_while_waiting() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let green = not_ready(green);
    let mut replaced = green.clone();
    replaced.metadata.uid = Some("uid-green-before".into());
    let mut moved = green.clone();
    moved
        .metadata
        .annotations
        .get_or_insert_with(Default::default)
        .insert(config.router_mesh_port_annotation.clone(), "7200".into());
    let rows = [
        (
            "a pod it replaced",
            vec![Apply(replaced), Apply(green.clone())],
            vec![],
        ),
        (
            "a socket it left",
            vec![Apply(green), Apply(moved.clone())],
            vec![Delete(moved)],
        ),
    ];
    for (what, waiting, after) in rows {
        let state = table_with_this_gateway_at("10.9.0.9:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
        let discovery = NodeState {
            name: "r1".into(),
            address: "10.1.0.2:7100".into(),
            status: NodeStatus::Alive as i32,
            version: 9,
            metadata: HashMap::from([("discovered".to_owned(), Vec::new())]),
        };
        state.write().insert(discovery.name.clone(), discovery);
        let handover = [Delete(blue.clone())];
        for event in waiting.into_iter().chain(handover).chain(after) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let held = state.read()["r1"].clone();
        let held = (status_of(&held), held.address.as_str());
        assert_eq!(held, (NodeStatus::Down, "10.1.0.2:7100"), "{what}");
    }
}

/// A waiting namespace takes the name with its latest pod's readiness: a pod that pod
/// replaced has ended already, and a sight with no socket merges into the next.
#[test]
fn a_namesake_takes_the_name_with_its_latest_pods_readiness_only() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut green_before = green.clone();
    green_before.metadata.uid = Some("uid-green-before".into());
    let mut without_ip = green.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut at_this_gateway = green.clone();
    at_this_gateway.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let mut green_elsewhere = green.clone();
    green_elsewhere.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.5".into());
    let mut before_at_this_gateway = at_this_gateway.clone();
    before_at_this_gateway.metadata.uid = Some("uid-green-before".into());
    let rows = [
        (
            "a ready sight at a socket it left",
            vec![
                Apply(green_elsewhere.clone()),
                Apply(not_ready(green.clone())),
            ],
            Some("10.1.0.9:7100"),
            (NodeStatus::Alive, "10.1.0.9:7100"),
        ),
        (
            "a socket it left before a relist",
            vec![
                Apply(green_elsewhere),
                Init,
                InitApply(not_ready(green.clone())),
                InitDone,
            ],
            Some("10.1.0.5:7100"),
            (NodeStatus::Down, "10.1.0.5:7100"),
        ),
        (
            "a late delete of a pod it replaced at this gateway's socket",
            vec![
                Apply(before_at_this_gateway.clone()),
                Apply(green.clone()),
                Delete(before_at_this_gateway),
            ],
            None,
            (NodeStatus::Down, "10.1.0.2:7100"),
        ),
        (
            "a ready pod it replaced",
            vec![Apply(green_before.clone()), Apply(not_ready(green.clone()))],
            Some("10.1.0.9:7100"),
            (NodeStatus::Alive, "10.1.0.9:7100"),
        ),
        (
            "a deleted pod before one at this gateway's socket",
            vec![
                Apply(green_before.clone()),
                Apply(without_ip.clone()),
                Delete(green_before),
                Apply(at_this_gateway),
            ],
            None,
            (NodeStatus::Down, "10.1.0.1:7100"),
        ),
        (
            "a terminating sight with no socket",
            vec![
                Apply(terminating(without_ip)),
                Apply(terminating(green.clone())),
            ],
            Some("10.1.0.2:7100"),
            (NodeStatus::Down, "10.1.0.2:7100"),
        ),
    ];
    for (what, waiting, discovered_at, expected) in rows {
        let state = table_with_this_gateway_at("10.1.0.3:7100");
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
        if let Some(address) = discovered_at {
            discover_r1(&state, address);
        }
        let ending = [Delete(blue.clone()), Delete(green.clone())];
        for event in waiting.into_iter().chain(ending) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let held = state.read()["r1"].clone();
        assert_eq!(
            (status_of(&held), held.address.as_str()),
            expected,
            "{what}"
        );
    }
}

/// A relist that finds the holder replaced at a waiting namesake's socket and the
/// namesake gone leaves the replacement there.
#[test]
fn a_namesakes_end_spares_the_socket_its_holder_has_taken() {
    use Event::{Apply, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut blue_at_green = blue.clone();
    blue_at_green.metadata.uid = Some("uid-blue-after".into());
    blue_at_green.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.2".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [
        Apply(blue),
        Apply(green),
        Init,
        InitApply(blue_at_green),
        InitDone,
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let held = state.read()["r1"].clone();
    assert_eq!(
        (status_of(&held), held.address.as_str()),
        (NodeStatus::Alive, "10.1.0.2:7100")
    );
}

/// The holder's pod taking a waiting pod's socket ends that pod there first, so a probe
/// sent there before is void.
#[test]
fn a_holder_taking_a_waiting_pods_socket_voids_the_probes_sent_there() {
    use Event::{Apply, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut blue_at_green = blue.clone();
    blue_at_green.metadata.uid = Some("uid-blue-after".into());
    blue_at_green.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.2".into());
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue), &config, &table, 7000);
    routers.apply_router_event(&Apply(green), &config, &table, 7000);
    report_probe_at(&state, GREEN_SOCKET);
    let before = probe_report(&state);
    for event in [Init, InitApply(blue_at_green), InitDone] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    assert_ne!(probe_report(&state), before);
    assert_eq!(status_of(&state.read()["r1"]), NodeStatus::Alive);
}

/// A pod a relist finds at the socket of a pod waiting for its name ends that pod there
/// before it takes the name, in either order of the list, so a probe sent there before
/// is void.
#[test]
fn a_relisted_pod_taking_an_unlisted_waiting_pods_socket_voids_the_probes_sent_there() {
    use Event::{Apply, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut blue_here = blue.clone();
    blue_here.metadata.uid = Some("uid-blue-here".into());
    blue_here.status.as_mut().expect("pod status").pod_ip = Some("10.9.0.9".into());
    let mut red = green.clone();
    red.metadata.namespace = Some("red".into());
    red.metadata.uid = Some("uid-red".into());
    for listed in [[&blue_here, &red], [&red, &blue_here]] {
        let state = table_with_this_gateway_at("10.9.0.9:7100");
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
        routers.apply_router_event(&Apply(green.clone()), &config, &table, 7000);
        report_probe_at(&state, GREEN_SOCKET);
        let before = probe_report(&state);
        let relist = listed.map(|pod| InitApply(pod.clone()));
        for event in [Init].into_iter().chain(relist).chain([InitDone]) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let first = listed[0].metadata.namespace.as_deref();
        assert_ne!(probe_report(&state), before, "{first:?} listed first");
        assert_eq!(status_of(&state.read()["r1"]), NodeStatus::Alive);
    }
}

/// A pod that terminated while it waited and that a relist finds again takes the name
/// with no second end, so a probe sent there since stands until its removal.
#[test]
fn a_relisted_terminating_pod_that_waited_takes_the_name_without_ending_again() {
    use Event::{Apply, Delete, Init, InitApply};

    let (config, blue, green) = router_namesakes();
    let mut blue_here = blue.clone();
    blue_here.metadata.uid = Some("uid-blue-here".into());
    blue_here.status.as_mut().expect("pod status").pod_ip = Some("10.9.0.9".into());
    let state = table_with_this_gateway_at("10.9.0.9:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [
        Apply(blue),
        Apply(green.clone()),
        Apply(terminating(green.clone())),
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    report_probe_at(&state, GREEN_SOCKET);
    let before = probe_report(&state);
    for event in [
        Init,
        InitApply(blue_here),
        InitApply(terminating(green.clone())),
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    assert_eq!(probe_report(&state), before, "a probe sent after its end");
    routers.apply_router_event(&Delete(terminating(green)), &config, &table, 7000);
    assert_ne!(probe_report(&state), before, "its removal");
}

/// A terminating pod that took the name is replaced as a holder is: a member confirmed
/// under the name elsewhere stands.
#[test]
fn a_terminating_pod_that_took_the_name_is_replaced_past_its_live_member() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [
        Apply(blue.clone()),
        Apply(green.clone()),
        Apply(terminating(green.clone())),
        Delete(blue),
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let member = NodeState {
        name: "r1".into(),
        address: "10.1.0.5:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 9,
        ..NodeState::default()
    };
    state.write().insert(member.name.clone(), member);
    let mut replacement = green;
    replacement.metadata.uid = Some("uid-green-after".into());
    routers.apply_router_event(&Apply(replacement), &config, &table, 7000);
    let held = state.read()["r1"].clone();
    assert_eq!(
        (status_of(&held), held.address.as_str()),
        (NodeStatus::Alive, "10.1.0.5:7100")
    );
}

/// A waiting pod that terminated ended at its socket then, so taking the name ends it
/// there again only at its removal.
#[test]
fn a_terminating_pod_taking_the_name_ends_at_its_socket_again_only_when_removed() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [
        Apply(blue.clone()),
        Apply(green.clone()),
        Apply(terminating(green.clone())),
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    report_probe_at(&state, GREEN_SOCKET);
    let before = probe_report(&state);
    routers.apply_router_event(&Delete(blue), &config, &table, 7000);
    assert_eq!(probe_report(&state), before, "a probe sent after its end");
    routers.apply_router_event(&Delete(terminating(green)), &config, &table, 7000);
    assert_ne!(probe_report(&state), before, "its removal");
}

/// A waiting pod that terminated takes the name with its live member, which ends then
/// whichever of the two a relist lists first.
#[test]
fn a_terminating_pod_taking_the_name_ends_its_live_member_in_either_list_order() {
    use Event::{Apply, Init, InitApply};

    for holder_listed_first in [false, true] {
        let (config, blue, green) = router_namesakes();
        let mut blue_here = blue.clone();
        blue_here.metadata.uid = Some("uid-blue-here".into());
        blue_here.status.as_mut().expect("pod status").pod_ip = Some("10.9.0.9".into());
        let state = table_with_this_gateway_at("10.9.0.9:7100");
        let table = members(&state);
        let mut routers = RouterPods::default();
        for event in [Apply(blue), Apply(green.clone())] {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let member = NodeState {
            name: "r1".into(),
            address: GREEN_SOCKET.into(),
            status: NodeStatus::Alive as i32,
            version: 9,
            ..NodeState::default()
        };
        state.write().insert(member.name.clone(), member);
        let (first, second) = (InitApply(blue_here), InitApply(terminating(green)));
        let relist = if holder_listed_first {
            [Init, first, second]
        } else {
            [Init, second, first]
        };
        for event in relist {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let held = state.read()["r1"].clone();
        assert_eq!(
            (status_of(&held), held.address.as_str()),
            (NodeStatus::Down, GREEN_SOCKET),
            "the holder listed first: {holder_listed_first}"
        );
    }
}

const GREEN_SOCKET: &str = "10.1.0.2:7100";

/// Writes this gateway's report of a peer's probe at `address`, as gossip would.
fn report_probe_at(state: &ClusterState, address: &str) {
    state
        .write()
        .entry("this-gateway".into())
        .and_modify(|own| {
            let report = [[0].as_slice(), &[0; 16], address.as_bytes()].concat();
            own.metadata.insert("probe-peer:r2".to_owned(), report);
        });
}

fn probe_report(state: &ClusterState) -> Vec<u8> {
    state.read()["this-gateway"].metadata["probe-peer:r2"].clone()
}

/// A namesake's earlier sight is replayed in its latest state, so a handover to a ready
/// pod suspects no live member at its latest socket.
#[test]
fn a_handover_to_a_ready_namesake_leaves_its_live_member_alive() {
    use Event::Apply;

    let (config, blue, green) = router_namesakes();
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut at_this_gateway = blue;
    at_this_gateway.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let mut green_moved = green.clone();
    green_moved.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.5".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(without_ip), Apply(green), Apply(green_moved)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let member = NodeState {
        name: "r1".into(),
        address: "10.1.0.5:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 9,
        ..NodeState::default()
    };
    state.write().insert(member.name.clone(), member);
    routers.apply_router_event(&Apply(at_this_gateway), &config, &table, 7000);
    let held = state.read()["r1"].clone();
    assert_eq!(
        (status_of(&held), held.address.as_str()),
        (NodeStatus::Alive, "10.1.0.5:7100")
    );
}

/// A relist that hands the name on publishes no namesake it has not listed yet.
#[test]
fn a_handover_during_a_relist_publishes_no_namesake_it_has_not_listed() {
    use Event::{Apply, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut at_this_gateway = blue;
    at_this_gateway.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(without_ip), Apply(green)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    discover_r1(&state, "10.1.0.5:7100");
    for event in [Init, InitApply(at_this_gateway), InitDone] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let held = state.read()["r1"].clone();
    assert_eq!(
        (status_of(&held), held.address.as_str()),
        (NodeStatus::Alive, "10.1.0.5:7100")
    );
}

/// A holder replaced by a pod at this gateway's socket hands its name on.
#[test]
fn a_holder_replaced_at_this_gateways_socket_hands_on_its_name() {
    use Event::Apply;

    let (config, blue, green) = router_namesakes();
    let mut replacement = blue.clone();
    replacement.metadata.uid = Some("uid-blue-after".into());
    replacement.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(blue), Apply(green), Apply(replacement)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let held = state.read()["r1"].clone();
    assert_eq!(
        (status_of(&held), held.address.as_str()),
        (NodeStatus::Alive, "10.1.0.2:7100")
    );
}

/// A peer's ready discovery of `r1` at `address`.
fn discover_r1(state: &ClusterState, address: &str) {
    let discovery = NodeState {
        name: "r1".into(),
        address: address.into(),
        status: NodeStatus::Alive as i32,
        version: 9,
        metadata: HashMap::from([("discovered".to_owned(), Vec::new())]),
    };
    state.write().insert(discovery.name.clone(), discovery);
}

/// A waiting pod ends when its replacement is seen, so the handover voids no later probe.
#[test]
fn a_waiting_pods_replacement_ends_it_at_once_and_the_handover_voids_nothing_more() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut green_before = green.clone();
    green_before.metadata.uid = Some("uid-green-before".into());
    let mut green_moved = green;
    green_moved.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.5".into());
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    let report = || state.read()["this-gateway"].metadata["probe-peer:r2"].clone();

    routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
    routers.apply_router_event(&Apply(green_before), &config, &table, 7000);
    discover_r1(&state, "10.1.0.2:7100");
    state
        .write()
        .entry("this-gateway".into())
        .and_modify(|own| {
            own.metadata.insert(
                "probe-peer:r2".to_owned(),
                [[0].as_slice(), &[0; 16], b"10.1.0.2:7100"].concat(),
            );
        });
    let before = report();
    routers.apply_router_event(&Apply(green_moved), &config, &table, 7000);
    let replaced = report();
    assert_ne!(
        replaced, before,
        "the replacement voids probes at the old socket"
    );
    assert_eq!(status_of(&state.read()["r1"]), NodeStatus::Down);
    routers.apply_router_event(&Delete(blue), &config, &table, 7000);
    assert_eq!(
        report(),
        replaced,
        "the handover voids no later probe there"
    );
}

/// A pod that terminates before it has a socket ends at the one it is seen at next.
#[test]
fn a_terminating_pods_end_reaches_a_socket_first_seen_while_it_terminates() {
    let (config, blue, _) = router_namesakes();
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    let first = Event::Apply(terminating(without_ip));
    routers.apply_router_event(&first, &config, &table, 7000);
    discover_r1(&state, "10.1.0.1:7100");
    let next = Event::Apply(terminating(blue));
    routers.apply_router_event(&next, &config, &table, 7000);
    let held = state.read()["r1"].clone();
    assert_eq!(
        (status_of(&held), held.address.as_str()),
        (NodeStatus::Down, "10.1.0.1:7100")
    );
}

/// This gateway's own pod is never written, so it holds no name a namesake waits for,
/// also when first listed before it has an IP.
#[test]
fn this_gateways_own_pod_leaves_its_name_to_a_namesake() {
    use Event::{Apply, Delete};
    use NodeStatus::Alive;

    let (config, blue, green) = router_namesakes();
    let at_green = Some((Alive, "10.1.0.2:7100".to_owned()));
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let green_waits = vec![None, at_green.clone(), at_green.clone()];
    let rows = [
        (
            blue.clone(),
            vec![Delete(blue.clone())],
            vec![at_green.clone(); 2],
        ),
        (
            not_ready(blue.clone()),
            vec![Delete(not_ready(blue.clone()))],
            vec![at_green; 2],
        ),
        (
            without_ip,
            vec![Apply(blue.clone()), Delete(blue)],
            green_waits,
        ),
    ];
    for (own, later, expected) in rows {
        let state = ClusterState::default();
        let this_gateway = NodeState {
            name: "this-gateway".into(),
            address: "10.1.0.1:7100".into(),
            status: Alive as i32,
            version: 1,
            ..NodeState::default()
        };
        state
            .write()
            .insert(this_gateway.name.clone(), this_gateway);
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(own), &config, &table, 7000);
        let mut held = Vec::new();
        for event in [Apply(green.clone())].into_iter().chain(later) {
            routers.apply_router_event(&event, &config, &table, 7000);
            let r1 = state.read().get("r1").cloned();
            held.push(r1.map(|r1| (status_of(&r1), r1.address)));
        }
        assert_eq!(held, expected);
    }
}

/// A waiting pod that a relist hands the name to takes what it answered as at its socket
/// while it waited, so its end ends that too.
#[test]
fn a_waiting_pod_that_takes_the_name_in_a_relist_ends_what_it_answered_as() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut at_this_gateway = blue;
    at_this_gateway.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(without_ip), &config, &table, 7000);
    routers.apply_router_event(&Apply(green.clone()), &config, &table, 7000);
    // The mesh's record of `g` answering at green's socket for discovery `r1` without a followed pod.
    let claim = encode_claim(MemberTable::claim_mark(), "10.1.0.2:7100", "r1", &[]);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert("name-of:g".into(), claim);
    let relist = [
        Init,
        InitApply(at_this_gateway),
        InitApply(green.clone()),
        InitDone,
        Delete(green),
    ];
    for event in relist {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let own = state.read()["this-gateway"].clone();
    assert!(!own.metadata.contains_key("name-of:g"));
}

fn table_with_this_gateway_at(address: &str) -> ClusterState {
    let state = ClusterState::default();
    let this_gateway = NodeState {
        name: "this-gateway".into(),
        address: address.into(),
        status: NodeStatus::Alive as i32,
        version: 1,
        ..NodeState::default()
    };
    state
        .write()
        .insert(this_gateway.name.clone(), this_gateway);
    state
}

/// A holder whose socket turns into this gateway's own is followed there as anywhere:
/// moving ends nothing, termination ends its member, deletion hands its name on.
#[test]
fn a_holder_seen_at_this_gateways_own_socket_ends_only_as_it_would_anywhere() {
    use Event::{Apply, Delete};
    use NodeStatus::{Alive, Down};

    let (config, blue, green) = router_namesakes();
    let mut at_own = blue.clone();
    at_own.metadata.annotations = None;
    let rows = [
        (
            "moved",
            vec![Apply(at_own.clone())],
            (Alive, "10.1.0.1:7100"),
        ),
        (
            "terminating",
            vec![Apply(terminating(at_own.clone()))],
            (Down, "10.1.0.1:7100"),
        ),
        (
            "terminating, then deleted",
            vec![Apply(terminating(at_own.clone())), Delete(at_own.clone())],
            (Alive, "10.1.0.2:7100"),
        ),
        ("deleted", vec![Delete(at_own)], (Alive, "10.1.0.2:7100")),
    ];
    for (case, events, expected) in rows {
        let state = table_with_this_gateway_at("10.1.0.1:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
        let member = NodeState {
            name: "r1".into(),
            address: "10.1.0.1:7100".into(),
            status: Alive as i32,
            version: 9,
            ..NodeState::default()
        };
        state.write().insert(member.name.clone(), member);
        for event in [Apply(green.clone())].into_iter().chain(events) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let held = state.read()["r1"].clone();
        let held = (status_of(&held), held.address.as_str());
        assert_eq!(held, expected, "{case}");
    }
}

/// An alias at a waiting namesake's socket names an earlier pod, so it ends when the name is handed on.
#[test]
fn a_namesake_that_takes_the_name_is_written_past_an_alias_at_its_socket() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut green_before = green.clone();
    green_before.metadata.uid = Some("uid-green-before".into());
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let relist = vec![
        Init,
        InitApply(blue.clone()),
        InitApply(green.clone()),
        InitDone,
    ];
    let rows = [
        (
            "blue deleted",
            "10.9.0.9:7000",
            blue.clone(),
            vec![Delete(blue.clone())],
        ),
        (
            "blue this gateway's",
            "10.1.0.1:7100",
            without_ip.clone(),
            vec![Apply(blue)],
        ),
        (
            "blue this gateway's on a relist",
            "10.1.0.1:7100",
            without_ip,
            relist,
        ),
    ];
    for (what, this_gateway, first_sight, handover) in rows {
        let state = table_with_this_gateway_at(this_gateway);
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(first_sight), &config, &table, 7000);
        let alias = NodeState {
            name: "r1".into(),
            address: "10.1.0.2:7100".into(),
            status: NodeStatus::Down as i32,
            version: 5,
            metadata: HashMap::from([("discovered".to_owned(), b"old".to_vec())]),
        };
        let old = NodeState {
            name: "old".into(),
            address: "10.1.0.3:7100".into(),
            status: NodeStatus::Alive as i32,
            version: 1,
            ..NodeState::default()
        };
        state
            .write()
            .extend([("r1".into(), alias), ("old".into(), old)]);
        let queued = [Apply(green_before.clone()), Apply(green.clone())];
        for event in queued.into_iter().chain(handover) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let held = state.read()["r1"].clone();
        assert_eq!(
            (
                status_of(&held),
                held.address.as_str(),
                &held.metadata["discovered"][..]
            ),
            (NodeStatus::Alive, "10.1.0.2:7100", &b""[..]),
            "{what}"
        );
    }
}

/// A waiting pod ends at the socket seen last, also when seen next with none, and at one
/// its delete carries.
#[test]
fn a_waiting_pod_ends_at_its_last_socket_and_at_its_deletes() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut green_without_ip = green.clone();
    green_without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let rows = [
        (
            "deleted with no socket after one",
            vec![
                Apply(green.clone()),
                Apply(green_without_ip.clone()),
                Delete(green_without_ip.clone()),
            ],
        ),
        (
            "deleted at a socket first seen then",
            vec![Apply(green_without_ip), Delete(green)],
        ),
    ];
    for (case, events) in rows {
        let state = table_with_this_gateway_at("10.9.0.9:7000");
        let table = members(&state);
        let mut routers = RouterPods::default();
        routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
        discover_r1(&state, "10.1.0.2:7100");
        for event in events {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        assert_eq!(status_of(&state.read()["r1"]), NodeStatus::Down, "{case}");
    }
}

/// A handover ends no pod that keeps waiting: one already ended, or one a relist under
/// way lists next.
#[test]
fn a_handover_ends_no_pod_that_keeps_waiting() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut red = green.clone();
    red.metadata.namespace = Some("red".into());
    red.metadata.uid = Some("uid-red".into());
    red.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.6".into());
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut at_this_gateway = blue.clone();
    at_this_gateway.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let rows = [
        (
            "terminating",
            [
                Apply(blue.clone()),
                Apply(green.clone()),
                Apply(terminating(red.clone())),
            ],
            vec![Delete(blue)],
        ),
        (
            "listed after the handover",
            [Apply(without_ip), Apply(green.clone()), Apply(red.clone())],
            vec![
                Init,
                InitApply(green),
                InitApply(at_this_gateway),
                InitApply(red),
                InitDone,
            ],
        ),
    ];
    for (case, seen, then) in rows {
        let state = table_with_this_gateway_at("10.1.0.3:7100");
        let table = members(&state);
        let mut routers = RouterPods::default();
        for event in seen {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        state
            .write()
            .entry("this-gateway".into())
            .and_modify(|own| {
                own.metadata.insert(
                    "probe-peer:r2".to_owned(),
                    [[0].as_slice(), &[0; 16], b"10.1.0.6:7100"].concat(),
                );
            });
        let report = || state.read()["this-gateway"].metadata["probe-peer:r2"].clone();
        let before = report();
        for event in then {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        assert_eq!(report(), before, "{case}");
    }
}

/// A pod a relist has not listed yet waits even when no pod holds its name. It ends at
/// its socket when the relist lists it replaced or moved, or completes without it.
#[test]
fn a_waiting_pod_a_relist_has_not_listed_ends_only_when_the_list_completes() {
    use Event::{Apply, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut without_ip = blue.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut at_this_gateway = blue;
    at_this_gateway.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let mut replaced = green.clone();
    replaced.metadata.uid = Some("uid-green-2".into());
    let mut moved = green.clone();
    moved.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.4".into());
    let rows = [
        (
            "listed",
            Some(green.clone()),
            (NodeStatus::Alive, "10.1.0.2:7100", 10),
        ),
        (
            "replaced",
            Some(replaced),
            (NodeStatus::Alive, "10.1.0.2:7100", 11),
        ),
        (
            "moved",
            Some(moved),
            (NodeStatus::Alive, "10.1.0.4:7100", 11),
        ),
        ("omitted", None, (NodeStatus::Down, "10.1.0.2:7100", 10)),
    ];
    for (case, listed, (status, address, version)) in rows {
        let state = table_with_this_gateway_at("10.1.0.3:7100");
        let table = members(&state);
        let mut routers = RouterPods::default();
        for event in [Apply(without_ip.clone()), Apply(green.clone())] {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let discovery = NodeState {
            name: "r1".into(),
            address: "10.1.0.2:7100".into(),
            status: NodeStatus::Alive as i32,
            version: 9,
            metadata: HashMap::from([("discovered".to_owned(), Vec::new())]),
        };
        state
            .write()
            .insert(discovery.name.clone(), discovery.clone());
        for event in [Init, InitApply(at_this_gateway.clone())] {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        assert_eq!(
            state.read()["r1"],
            discovery,
            "{case}: before the list ends"
        );
        for event in listed.map(InitApply).into_iter().chain([InitDone]) {
            routers.apply_router_event(&event, &config, &table, 7000);
        }
        let entry = state.read()["r1"].clone();
        let seen = (entry.status, entry.address.as_str(), entry.version);
        assert_eq!(seen, (status as i32, address, version), "{case}");
    }
}

/// A holder replaced by a pod at this gateway's own socket is gone with its UID, so its
/// late delete leaves the member standing.
#[test]
fn a_late_delete_of_a_holder_replaced_at_this_gateways_socket_ends_nothing() {
    use Event::{Apply, Delete};

    let (config, blue, _) = router_namesakes();
    let mut replacement = blue.clone();
    replacement.metadata.uid = Some("uid-blue-after".into());
    replacement.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
    let member = NodeState {
        name: "r1".into(),
        address: "10.1.0.1:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 9,
        ..NodeState::default()
    };
    state.write().insert(member.name.clone(), member.clone());
    for event in [Apply(replacement), Delete(blue)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    assert_eq!(state.read()["r1"], member);
}

/// A namesake's late delete after its namespace's pod moved to this gateway's own socket
/// leaves a newer discovery at its old socket standing.
#[test]
fn a_late_delete_of_a_pod_replaced_at_this_gateways_socket_ends_nothing_under_a_namesake() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut replacement = blue.clone();
    replacement.metadata.uid = Some("uid-blue-after".into());
    replacement.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(blue.clone()), Apply(green), Apply(replacement)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let newer = NodeState {
        name: "r1".into(),
        address: "10.1.0.1:7100".into(),
        status: NodeStatus::Alive as i32,
        version: 9,
        metadata: HashMap::from([("discovered".to_owned(), Vec::new())]),
    };
    state.write().insert(newer.name.clone(), newer.clone());
    routers.apply_router_event(&Delete(blue), &config, &table, 7000);
    assert_eq!(state.read()["r1"], newer);
}

/// This gateway's own pod, seen later with no IP, still takes no name from a namesake.
#[test]
fn this_gateways_pod_seen_with_no_ip_leaves_the_name_to_a_namesake() {
    use Event::Apply;

    let (config, blue, green) = router_namesakes();
    let mut socketless = blue.clone();
    socketless.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.1.0.1:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(blue), Apply(socketless), Apply(green)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let held = state
        .read()
        .get("r1")
        .map(|held| (status_of(held), held.address.clone()));
    assert_eq!(held, Some((NodeStatus::Alive, "10.1.0.2:7100".to_owned())));
}

fn encode_claim(mark: u64, socket: &str, discovery: &str, pods: &[&str]) -> Vec<u8> {
    let mut bytes = mark.to_le_bytes().to_vec();
    bytes.extend((1 + pods.len()).to_le_bytes());
    for text in std::iter::once(socket).chain(pods.iter().copied()) {
        bytes.extend(text.len().to_le_bytes());
        bytes.extend(text.as_bytes());
    }
    bytes.extend(1usize.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(discovery.len().to_le_bytes());
    bytes.extend(discovery.as_bytes());
    bytes
}

fn report_probe_for(state: &ClusterState, key: &str, address: &str) {
    state
        .write()
        .entry("this-gateway".into())
        .and_modify(|own| {
            let report = [[0].as_slice(), &[0; 16], address.as_bytes()].concat();
            own.metadata.insert(key.to_owned(), report);
        });
}

/// A waiting pod that starts terminating without an IP keeps its last known socket through
/// termination and final removal, so a join sent in between is voided when it is deleted.
#[test]
fn a_waiting_pod_terminating_without_an_ip_retains_its_socket_for_removal() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut green_without_ip = green.clone();
    green_without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(not_ready(blue)), &config, &table, 7000);
    routers.apply_router_event(&Apply(green), &config, &table, 7000);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert(
            "name-of:g".into(),
            encode_claim(MemberTable::claim_mark(), GREEN_SOCKET, "r1", &[]),
        );
    report_probe_at(&state, GREEN_SOCKET);
    let before_term = probe_report(&state);
    routers.apply_router_event(
        &Apply(terminating(green_without_ip.clone())),
        &config,
        &table,
        7000,
    );
    let after_term = probe_report(&state);
    assert_ne!(after_term, before_term, "termination ends at last socket");
    assert!(
        state.read()["this-gateway"]
            .metadata
            .contains_key("name-of:g"),
        "namesake_terminating keeps alias until final removal"
    );
    routers.apply_router_event(
        &Delete(terminating(green_without_ip)),
        &config,
        &table,
        7000,
    );
    let own = state.read()["this-gateway"].clone();
    assert_ne!(
        own.metadata["probe-peer:r2"], after_term,
        "IP-less delete ends at retained socket"
    );
    assert!(
        !own.metadata.contains_key("name-of:g"),
        "final removal clears alias claim"
    );
}

/// A waiting pod terminating without IP or port annotation keeps its last full socket and
/// does not retire an unrelated discovery on the default port.
#[test]
fn a_waiting_pod_terminating_without_ip_or_port_keeps_its_last_port() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut bare = terminating(green.clone());
    bare.status.as_mut().expect("pod status").pod_ip = None;
    bare.metadata.annotations = None;
    let state = table_with_this_gateway_at("10.9.0.9:7000");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue), &config, &table, 7000);
    routers.apply_router_event(&Apply(green), &config, &table, 7000);
    discover_r1(&state, "10.1.0.2:7000");
    routers.apply_router_event(&Apply(bare.clone()), &config, &table, 7000);
    routers.apply_router_event(&Delete(bare), &config, &table, 7000);
    assert_eq!(status_of(&state.read()["r1"]), NodeStatus::Alive);
}

/// A waiting pod that terminates without an IP and is relisted terminating without an IP
/// takes the name without ending again, keeping a fresh probe standing until removal.
#[test]
fn a_relisted_terminating_pod_without_ip_takes_the_name_without_ending_again() {
    use Event::{Apply, Delete, Init, InitApply};

    let (config, blue, green) = router_namesakes();
    let mut blue_here = blue.clone();
    blue_here.metadata.uid = Some("uid-blue-here".into());
    blue_here.status.as_mut().expect("pod status").pod_ip = Some("10.9.0.9".into());
    let mut ending = terminating(green.clone());
    ending.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.9.0.9:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    for event in [Apply(blue), Apply(green), Apply(ending.clone())] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    report_probe_at(&state, GREEN_SOCKET);
    let before = probe_report(&state);
    for event in [Init, InitApply(blue_here), InitApply(ending.clone())] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    assert_eq!(probe_report(&state), before, "a probe sent after its end");
    routers.apply_router_event(&Delete(ending), &config, &table, 7000);
    assert_ne!(probe_report(&state), before, "its removal");
}

/// A socketless waiting pod that acquires its first IP during a deferred relist handoff
/// adopts its previously confirmed alias, so deleting it voids that alias's probes.
#[test]
fn a_socketless_waiting_pod_acquiring_an_ip_in_a_relist_adopts_its_alias() {
    use Event::{Apply, Delete, Init, InitApply, InitDone};

    let (config, blue, green) = router_namesakes();
    let mut blue_here = blue.clone();
    blue_here.metadata.uid = Some("uid-blue-here".into());
    blue_here.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let mut green_without_ip = green.clone();
    green_without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue), &config, &table, 7000);
    routers.apply_router_event(&Apply(green_without_ip), &config, &table, 7000);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert(
            "name-of:g".into(),
            encode_claim(MemberTable::claim_mark(), GREEN_SOCKET, "r1", &["r1"]),
        );
    report_probe_for(&state, "probe-peer:g", "10.9.0.8:7100");
    for event in [
        Init,
        InitApply(blue_here),
        InitApply(green.clone()),
        InitDone,
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let before_delete = state.read()["this-gateway"].metadata["probe-peer:g"].clone();
    routers.apply_router_event(&Delete(green), &config, &table, 7000);
    let own = state.read()["this-gateway"].clone();
    assert!(
        !own.metadata.contains_key("name-of:g"),
        "alias claim released"
    );
    assert_ne!(
        own.metadata["probe-peer:g"], before_delete,
        "deletion voids alias probe"
    );
}

/// A waiting pod that is newly terminating during a deferred relist handoff adopts its
/// alias before recording termination, so a pending probe of that alias is voided at once.
#[test]
fn a_relisted_newly_terminating_namesake_adopts_its_alias_before_ending() {
    use Event::{Apply, Init, InitApply};

    let (config, blue, green) = router_namesakes();
    let mut blue_here = blue.clone();
    blue_here.metadata.uid = Some("uid-blue-here".into());
    blue_here.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.3".into());
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue), &config, &table, 7000);
    routers.apply_router_event(&Apply(green.clone()), &config, &table, 7000);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert(
            "name-of:g".into(),
            encode_claim(MemberTable::claim_mark(), GREEN_SOCKET, "r1", &["r1"]),
        );
    report_probe_for(&state, "probe-peer:g", "10.9.0.8:7100");
    let before = state.read()["this-gateway"].metadata["probe-peer:g"].clone();
    for event in [Init, InitApply(blue_here), InitApply(terminating(green))] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    assert_ne!(
        state.read()["this-gateway"].metadata["probe-peer:g"],
        before,
        "termination voids alias probe immediately"
    );
}

/// Green, waiting with no IP, takes the name before it has a socket; at its first one it
/// adopts what was answered there while it waited, so its deletion ends `g`.
#[test]
fn a_waiting_pod_that_takes_the_name_before_its_first_ip_ends_what_was_answered_there() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut without_ip = green.clone();
    without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue.clone()), &config, &table, 7000);
    routers.apply_router_event(&Apply(without_ip), &config, &table, 7000);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert(
            "name-of:g".into(),
            encode_claim(MemberTable::claim_mark(), GREEN_SOCKET, "r1", &[]),
        );
    for event in [Delete(blue), Apply(green.clone()), Delete(green)] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    let own = state.read()["this-gateway"].clone();
    assert!(!own.metadata.contains_key("name-of:g"));
}

/// A socketless waiter queued after an earlier UID ended and left an alias detached does
/// not inherit that alias when it later receives that socket.
#[test]
fn a_socketless_waiter_does_not_inherit_an_alias_ended_before_it_waited() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut old_blue = blue.clone();
    old_blue.metadata.uid = Some("uid-blue-old".into());
    old_blue.status.as_mut().expect("pod status").pod_ip = None;
    let mut blue_elsewhere = blue;
    blue_elsewhere.metadata.uid = Some("uid-blue-next".into());
    blue_elsewhere.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.5".into());
    let mut green_without_ip = green.clone();
    green_without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(old_blue.clone()), &config, &table, 7000);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert(
            "name-of:old".into(),
            encode_claim(MemberTable::claim_mark(), GREEN_SOCKET, "r1", &["r1"]),
        );
    routers.apply_router_event(&Delete(old_blue), &config, &table, 7000);
    routers.apply_router_event(&Apply(blue_elsewhere.clone()), &config, &table, 7000);
    routers.apply_router_event(&Apply(green_without_ip), &config, &table, 7000);
    routers.apply_router_event(&Delete(blue_elsewhere), &config, &table, 7000);
    routers.apply_router_event(&Apply(green.clone()), &config, &table, 7000);
    report_probe_for(&state, "probe-peer:old", "10.9.0.8:7100");
    let before = state.read()["this-gateway"].metadata["probe-peer:old"].clone();
    routers.apply_router_event(&Delete(green), &config, &table, 7000);
    assert_eq!(
        state.read()["this-gateway"].metadata["probe-peer:old"],
        before,
        "pre-queue ended alias must not be voided by the waiter's deletion"
    );
}

/// A socketless waiter does not take an alias answered before it waited, though the
/// holder credited with it ends after, and a later waiter at its socket does not end it.
#[test]
fn a_socketless_waiter_does_not_inherit_an_alias_answered_before_it_waited() {
    use Event::{Apply, Delete};

    let (config, blue, green) = router_namesakes();
    let mut blue_without_ip = blue.clone();
    blue_without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let mut blue_elsewhere = blue;
    blue_elsewhere.metadata.uid = Some("uid-blue-next".into());
    blue_elsewhere.status.as_mut().expect("pod status").pod_ip = Some("10.1.0.5".into());
    let mut purple_at_green = green.clone();
    purple_at_green.metadata.namespace = Some("purple".into());
    purple_at_green.metadata.uid = Some("uid-purple".into());
    let mut green_without_ip = green.clone();
    green_without_ip.status.as_mut().expect("pod status").pod_ip = None;
    let state = table_with_this_gateway_at("10.1.0.3:7100");
    let table = members(&state);
    let mut routers = RouterPods::default();
    routers.apply_router_event(&Apply(blue_without_ip.clone()), &config, &table, 7000);
    state
        .write()
        .get_mut("this-gateway")
        .expect("this gateway's entry")
        .metadata
        .insert(
            "name-of:old".into(),
            encode_claim(MemberTable::claim_mark(), GREEN_SOCKET, "r1", &["r1"]),
        );
    routers.apply_router_event(&Apply(green_without_ip), &config, &table, 7000);
    routers.apply_router_event(&Delete(blue_without_ip), &config, &table, 7000);
    routers.apply_router_event(&Apply(green.clone()), &config, &table, 7000);
    report_probe_for(&state, "probe-peer:old", "10.9.0.8:7100");
    let before = state.read()["this-gateway"].metadata["probe-peer:old"].clone();
    routers.apply_router_event(&Delete(green), &config, &table, 7000);
    assert_eq!(
        state.read()["this-gateway"].metadata["probe-peer:old"],
        before,
        "an alias answered before the waiter was queued must not be voided by its deletion"
    );
    for event in [
        Apply(blue_elsewhere),
        Apply(purple_at_green.clone()),
        Delete(purple_at_green),
    ] {
        routers.apply_router_event(&event, &config, &table, 7000);
    }
    assert_eq!(
        state.read()["this-gateway"].metadata["probe-peer:old"],
        before,
        "a later waiter at the reused socket must not void the alias either"
    );
}
