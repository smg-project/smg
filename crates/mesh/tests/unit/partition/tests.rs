use std::{collections::BTreeMap, time::Duration};

use super::*;
use crate::service::gossip::{NodeState, NodeStatus};

fn create_test_config() -> PartitionConfig {
    PartitionConfig {
        unreachable_timeout: Duration::from_secs(30),
        min_cluster_size: 3,
        quorum_threshold: 2,
    }
}

fn create_node_state(name: &str, address: &str, status: NodeStatus) -> NodeState {
    NodeState {
        name: name.to_string(),
        address: address.to_string(),
        status: status as i32,
        version: 1,
        metadata: std::collections::HashMap::new(),
    }
}

fn three_alive_nodes() -> BTreeMap<String, NodeState> {
    let mut cluster_state = BTreeMap::new();
    cluster_state.insert(
        "node1".to_string(),
        create_node_state("node1", "127.0.0.1:8080", NodeStatus::Alive),
    );
    cluster_state.insert(
        "node2".to_string(),
        create_node_state("node2", "127.0.0.1:8081", NodeStatus::Alive),
    );
    cluster_state.insert(
        "node3".to_string(),
        create_node_state("node3", "127.0.0.1:8082", NodeStatus::Alive),
    );
    cluster_state
}

#[test]
fn test_partition_config_default() {
    let config = PartitionConfig::default();
    assert_eq!(config.unreachable_timeout, Duration::from_secs(30));
    assert_eq!(config.min_cluster_size, 3);
    assert_eq!(config.quorum_threshold, 2);
}

#[test]
fn test_partition_detector_initial_state() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    assert_eq!(detector.current_state(), PartitionState::Normal);
    assert!(detector.should_serve());
}

#[test]
fn test_update_last_seen() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    detector.update_last_seen("node1");
    detector.update_last_seen("node2");

    let cluster_state = BTreeMap::new();
    let state = detector.detect_partition(&cluster_state);
    assert_eq!(state, PartitionState::Normal);
}

#[test]
fn test_detect_partition_normal() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    let cluster_state = three_alive_nodes();

    detector.update_last_seen("node1");
    detector.update_last_seen("node2");
    detector.update_last_seen("node3");

    let state = detector.detect_partition(&cluster_state);
    assert_eq!(state, PartitionState::Normal);
    assert!(detector.should_serve());
}

#[test]
fn test_detect_partition_with_quorum() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    let cluster_state = three_alive_nodes();

    let t0 = Instant::now();
    let later = t0 + Duration::from_secs(35);
    detector.update_last_seen_at("node1", t0);
    detector.update_last_seen_at("node2", t0);
    detector.update_last_seen_at("node3", t0);
    detector.update_last_seen_at("node1", later);
    detector.update_last_seen_at("node2", later);

    let state = detector.detect_partition_at(&cluster_state, later);
    assert_eq!(state, PartitionState::PartitionedWithQuorum);
    assert!(detector.should_serve());
}

#[test]
fn test_detect_partition_without_quorum() {
    let mut config = create_test_config();
    config.quorum_threshold = 2;
    let detector = PartitionDetector::new(config);

    let cluster_state = three_alive_nodes();

    let t0 = Instant::now();
    let later = t0 + Duration::from_secs(35);
    detector.update_last_seen_at("node1", t0);
    detector.update_last_seen_at("node2", t0);
    detector.update_last_seen_at("node3", t0);
    detector.update_last_seen_at("node1", later);

    let state = detector.detect_partition_at(&cluster_state, later);
    assert_eq!(state, PartitionState::PartitionedWithoutQuorum);
    assert!(!detector.should_serve());
}

#[test]
fn test_has_quorum() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    assert!(detector.has_quorum(2));
    assert!(detector.has_quorum(3));
    assert!(!detector.has_quorum(1));
    assert!(!detector.has_quorum(0));
}

#[test]
fn test_get_unreachable_nodes() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    let cluster_state = three_alive_nodes();

    detector.update_last_seen("node1");
    detector.update_last_seen("node2");
    detector.update_last_seen("node3");

    let unreachable = detector.get_unreachable_nodes(&cluster_state);
    assert!(unreachable.is_empty());

    let later = Instant::now() + Duration::from_secs(35);
    let unreachable = detector.get_unreachable_nodes_at(&cluster_state, later);
    assert_eq!(unreachable.len(), 3);
    assert!(unreachable.contains(&"node1".to_string()));
    assert!(unreachable.contains(&"node2".to_string()));
    assert!(unreachable.contains(&"node3".to_string()));
}

#[test]
fn test_get_unreachable_nodes_with_recent_updates() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    let mut cluster_state = BTreeMap::new();
    cluster_state.insert(
        "node1".to_string(),
        create_node_state("node1", "127.0.0.1:8080", NodeStatus::Alive),
    );
    cluster_state.insert(
        "node2".to_string(),
        create_node_state("node2", "127.0.0.1:8081", NodeStatus::Alive),
    );

    let t0 = Instant::now();
    detector.update_last_seen_at("node1", t0);
    detector.update_last_seen_at("node2", t0 + Duration::from_secs(15));

    let unreachable =
        detector.get_unreachable_nodes_at(&cluster_state, t0 + Duration::from_secs(35));
    assert!(unreachable.contains(&"node1".to_string()));
    assert!(!unreachable.contains(&"node2".to_string()));
}

#[test]
fn test_update_last_seen_does_not_regress_timestamp() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);
    let cluster_state = three_alive_nodes();

    let t0 = Instant::now();
    let later = t0 + Duration::from_secs(35);
    detector.update_last_seen_at("node1", later);
    detector.update_last_seen_at("node1", t0);

    let unreachable = detector.get_unreachable_nodes_at(&cluster_state, later);
    assert!(
        !unreachable.contains(&"node1".to_string()),
        "older timestamp regressed node1's last_seen: {unreachable:?}"
    );
}

#[test]
fn test_detect_partition_ignores_non_alive_nodes() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    let mut cluster_state = BTreeMap::new();
    cluster_state.insert(
        "node1".to_string(),
        create_node_state("node1", "127.0.0.1:8080", NodeStatus::Alive),
    );
    cluster_state.insert(
        "node2".to_string(),
        create_node_state("node2", "127.0.0.1:8081", NodeStatus::Down),
    );
    cluster_state.insert(
        "node3".to_string(),
        create_node_state("node3", "127.0.0.1:8082", NodeStatus::Suspected),
    );

    detector.update_last_seen("node1");

    let state = detector.detect_partition(&cluster_state);
    assert_eq!(state, PartitionState::Normal);
}

#[test]
fn test_new_node_considered_reachable() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    let mut cluster_state = BTreeMap::new();
    cluster_state.insert(
        "node1".to_string(),
        create_node_state("node1", "127.0.0.1:8080", NodeStatus::Alive),
    );
    cluster_state.insert(
        "new_node".to_string(),
        create_node_state("new_node", "127.0.0.1:8083", NodeStatus::Alive),
    );

    // new_node is never seen; it counts as reachable.
    detector.update_last_seen("node1");

    let state = detector.detect_partition(&cluster_state);
    assert_eq!(state, PartitionState::Normal);
}

#[test]
fn test_should_serve() {
    let config = create_test_config();
    let detector = PartitionDetector::new(config);

    *detector.current_state.write() = PartitionState::Normal;
    assert!(detector.should_serve());

    *detector.current_state.write() = PartitionState::PartitionedWithQuorum;
    assert!(detector.should_serve());

    *detector.current_state.write() = PartitionState::PartitionedWithoutQuorum;
    assert!(!detector.should_serve());
}

#[test]
fn test_default_implementation() {
    let detector = PartitionDetector::default();
    assert_eq!(detector.current_state(), PartitionState::Normal);
    assert!(detector.should_serve());
}

#[test]
fn test_partition_state_equality() {
    assert_eq!(PartitionState::Normal, PartitionState::Normal);
    assert_ne!(
        PartitionState::Normal,
        PartitionState::PartitionedWithQuorum
    );
    assert_ne!(
        PartitionState::PartitionedWithQuorum,
        PartitionState::PartitionedWithoutQuorum
    );
}
