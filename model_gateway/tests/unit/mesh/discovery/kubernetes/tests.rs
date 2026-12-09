use std::sync::Arc;

use k8s_openapi::{api::core::v1::PodCondition, apimachinery::pkg::apis::meta::v1::Time};
use smg_service_discovery::testing::make_labeled_pod;
use tracing_test::traced_test;

use super::*;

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

    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    {
        let state = cluster_state.read();
        let node = state.get("r1").unwrap();
        assert_eq!(node.status, NodeStatus::Alive as i32);
        assert_eq!(node.address, "10.1.0.1:7100");
    }

    apply_router_event(&Event::Delete(pod), &config, &cluster_state, 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().status,
        NodeStatus::Down as i32
    );
}

/// A membership change the discovery watcher makes writes the same
/// transition line as the gossip loop and the probe handler, once per
/// change and naming the status held before: a ready pod that joins, a
/// ready pod at another address (the address held before is named), a
/// pod no longer ready, a pod ready again at its address, a deleted pod,
/// a replacement pod at another address after a delete. A ready pod seen
/// again at its address changes nothing and writes no second line.
#[test]
fn a_pod_event_that_changes_the_membership_writes_the_transition_line() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let (config, mut pod) = router_config_and_pod();
    let cluster_state: ClusterState = Arc::default();

    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    assert!(logs.contain("Member r1 is Alive at version 1 (a ready pod at 10.1.0.1:7100)"));
    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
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
    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    assert!(logs.contain(
        "Member r1 is Alive at version 3 (a ready pod at 10.1.0.2:7100; was Alive at 10.1.0.1:7100)"
    ));

    if let Some(status) = pod.status.as_mut() {
        status.conditions = Some(vec![PodCondition {
            type_: "Ready".to_string(),
            status: "False".to_string(),
            last_probe_time: None,
            last_transition_time: None,
            message: None,
            reason: None,
            observed_generation: None,
        }]);
    }
    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    assert!(logs.contain("Member r1 is Suspected at version 4 (a pod not ready; was Alive)"));

    if let Some(status) = pod.status.as_mut() {
        status.conditions = Some(vec![PodCondition {
            type_: "Ready".to_string(),
            status: "True".to_string(),
            last_probe_time: None,
            last_transition_time: None,
            message: None,
            reason: None,
            observed_generation: None,
        }]);
    }
    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    assert!(logs
        .contain("Member r1 is Alive at version 5 (a ready pod at 10.1.0.2:7100; was Suspected)"));

    apply_router_event(&Event::Delete(pod.clone()), &config, &cluster_state, 7000);
    assert!(logs.contain("Member r1 is Down at version 6 (a deleted pod; was Alive)"));

    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("10.1.0.3".to_string());
    }
    apply_router_event(&Event::Apply(pod), &config, &cluster_state, 7000);
    assert!(logs.contain(
        "Member r1 is Alive at version 7 (a ready pod at 10.1.0.3:7100; was Down at 10.1.0.2:7100)"
    ));
}

#[test]
fn test_apply_router_event_terminating_marks_down() {
    let (config, mut pod) = router_config_and_pod();
    let cluster_state: ClusterState = Arc::default();

    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    pod.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    apply_router_event(&Event::Apply(pod), &config, &cluster_state, 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().status,
        NodeStatus::Down as i32
    );
}

#[test]
fn test_apply_router_event_unready_marks_suspected() {
    let (config, mut pod) = router_config_and_pod();
    let cluster_state: ClusterState = Arc::default();

    apply_router_event(&Event::Apply(pod.clone()), &config, &cluster_state, 7000);
    if let Some(status) = pod.status.as_mut() {
        status.conditions = Some(vec![PodCondition {
            type_: "Ready".to_string(),
            status: "False".to_string(),
            last_probe_time: None,
            last_transition_time: None,
            message: None,
            reason: None,
            observed_generation: None,
        }]);
    }
    apply_router_event(&Event::Apply(pod), &config, &cluster_state, 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().status,
        NodeStatus::Suspected as i32
    );
}

#[test]
fn test_apply_router_event_brackets_ipv6_addresses() {
    let (config, mut pod) = router_config_and_pod();
    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("fd00::1".to_string());
    }
    let cluster_state: ClusterState = Arc::default();

    apply_router_event(&Event::Apply(pod), &config, &cluster_state, 7000);
    assert_eq!(
        cluster_state.read().get("r1").unwrap().address,
        "[fd00::1]:7100"
    );
}

#[test]
fn test_from_pod_rejects_an_unparsable_pod_ip() {
    let (config, mut pod) = router_config_and_pod();
    if let Some(status) = pod.status.as_mut() {
        status.pod_ip = Some("not-an-ip".to_string());
    }
    assert!(RouterPodInfo::from_pod(&pod, &config).is_none());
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

    apply_router_event(&Event::Apply(pod), &config, &cluster_state, 7000);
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

    apply_router_event(&Event::Apply(pod), &config, &cluster_state, 7000);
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
    let worker = make_labeled_pod("w1", "10.1.0.9", &[("app", "sglang")]);

    apply_router_event(&Event::Apply(worker), &config, &cluster_state, 7000);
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

/// A router pod named `name`, running and ready.
fn router_pod(name: &str) -> Pod {
    make_labeled_pod(name, "10.1.0.9", &[("role", "router")])
}

/// `pod` in `phase`.
fn in_phase(mut pod: Pod, phase: &str) -> Pod {
    if let Some(status) = pod.status.as_mut() {
        status.phase = Some(phase.to_string());
    }
    pod
}

/// The watch counts the gateways by its events. No count while its first
/// list has not ended. Then every router pod that has not ended, from its
/// start and ready or not: one still pending counts, so a fleet that starts
/// together counts itself whole, and its turn to running changes nothing.
/// A count is answered at each change and no second time: a peer that
/// comes, one whose run is over, one deleted. An ending pod counts until
/// its delete. A pod under no router selector counts for nothing, and the
/// count never falls under 1.
#[test]
fn the_watch_counts_every_router_pod_that_has_not_ended() {
    let (config, r1) = router_config_and_pod();
    let (r2, r3) = (router_pod("r2"), router_pod("r3"));
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r1.clone())), None);
    let pending = in_phase(r2.clone(), "Pending");
    assert_eq!(heard(Event::InitApply(pending)), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(2));
    assert_eq!(heard(Event::Apply(r2.clone())), None);
    assert_eq!(heard(Event::Apply(r3.clone())), NonZeroU32::new(3));
    assert_eq!(heard(Event::Apply(r3.clone())), None);
    let failed = in_phase(r3.clone(), "Failed");
    assert_eq!(heard(Event::Apply(failed)), NonZeroU32::new(2));
    assert_eq!(heard(Event::Apply(in_phase(r3, "Succeeded"))), None);
    let mut ending = r2;
    ending.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    assert_eq!(heard(Event::Apply(ending.clone())), None);
    assert_eq!(heard(Event::Delete(ending)), NonZeroU32::new(1));
    let worker = make_labeled_pod("w1", "10.2.0.1", &[("role", "worker")]);
    assert_eq!(heard(Event::Apply(worker)), None);
    assert_eq!(heard(Event::Delete(r1)), None);
}

/// A pod is one gateway by its UID: two pods of one name, in two
/// namespaces, are two gateways. A pod that states no UID is passed over,
/// as the mesh's members pass it over, and counts for nothing.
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

/// A list the watch reads again states every pod anew, and no delete of a
/// pod that went while the watch was away: its pods take the place of the
/// ones held, and no count is answered while it has not ended. A list of
/// no pod answers 1: this gateway alone.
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

/// A list that holds no router pod that has not ended is said in a
/// warning, which names the selector and the namespace that the watch
/// reads and says what the gateway does meanwhile. The count reads 1 all
/// the same. A list that holds a running router pod writes no such line,
/// and a list of one failed pod writes it.
#[traced_test]
#[test]
fn a_list_of_no_router_pod_is_said_in_a_warning() {
    let (mut config, r1) = router_config_and_pod();
    config.namespace = Some("routers".to_string());
    let mut routers = RouterPods::default();
    let mut heard = |event: Event<Pod>| routers.heard(&event, &config);

    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(r1.clone())), None);
    assert_eq!(heard(Event::InitDone), NonZeroU32::new(1));
    assert!(!logs_contain("matches no pod"), "a list of one router pod");
    assert_eq!(heard(Event::Init), None);
    assert_eq!(heard(Event::InitApply(in_phase(r1, "Failed"))), None);
    assert_eq!(heard(Event::InitDone), None, "the count read 1 before");
    assert!(logs_contain(
        "The router selector 'role=router' matches no pod that has not ended (namespace: \
         routers): the count of gateways reads 1, so this gateway takes the whole of a share of \
         auto"
    ));
}
