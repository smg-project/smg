use super::*;

mod bounded_deserialize;

#[test]
fn test_snapshot_round_trip() {
    let snapshot = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("worker-1".to_string(), 100)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "Hello ".to_string(),
                tenants: vec![("worker-1".to_string(), 100)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "world".to_string(),
                tenants: vec![("worker-1".to_string(), 100)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "Goodbye".to_string(),
                tenants: vec![("worker-2".to_string(), 200)],
                child_count: 0,
            },
        ],
    };

    let bytes = snapshot.to_bytes().unwrap();
    let restored = TreeSnapshot::from_bytes(&bytes).unwrap();
    assert_eq!(snapshot, restored);
}

#[test]
fn test_empty_snapshot() {
    let snapshot = TreeSnapshot::empty();
    assert_eq!(snapshot.node_count(), 0);
    assert_eq!(snapshot.total_edge_bytes(), 0);

    let bytes = snapshot.to_bytes().unwrap();
    let restored = TreeSnapshot::from_bytes(&bytes).unwrap();
    assert_eq!(snapshot, restored);
}
