use std::{sync::Arc, time::Duration};

use super::*;

fn new_engine() -> LwwEngine {
    LwwEngine::new(ReplicaId::new(), Arc::new(LamportClock::new()))
}

#[test]
fn gc_tombstones_preserves_unlocked_waiting_writer_key_lock() {
    let engine = new_engine();
    engine.put_local("k", b"v".to_vec());
    assert_eq!(engine.delete_local("k"), Some(b"v".to_vec()));
    assert!(!engine.key_locks.contains_key("k"));

    let waiting_writer_lock = engine.key_lock_for("k");
    assert_eq!(Arc::strong_count(&waiting_writer_lock), 2);

    assert_eq!(engine.gc_tombstones(Duration::ZERO), 1);

    let next_writer_lock = engine.key_lock_for("k");
    assert!(
        Arc::ptr_eq(&waiting_writer_lock, &next_writer_lock),
        "gc_tombstones evicted a key lock held by a waiting writer"
    );
    assert_eq!(Arc::strong_count(&waiting_writer_lock), 3);

    drop(next_writer_lock);
    engine.try_cleanup_key_lock("k", &waiting_writer_lock);
    assert!(!engine.key_locks.contains_key("k"));
}

#[test]
fn gc_tombstones_preserves_waiting_writer_key_lock_during_grace() {
    let engine = new_engine();
    engine.put_local("k", b"v".to_vec());
    assert_eq!(engine.delete_local("k"), Some(b"v".to_vec()));

    let waiting_writer_lock = engine.key_lock_for("k");
    assert_eq!(Arc::strong_count(&waiting_writer_lock), 2);

    assert_eq!(engine.gc_tombstones(Duration::from_secs(3600)), 0);

    let next_writer_lock = engine.key_lock_for("k");
    assert!(
        Arc::ptr_eq(&waiting_writer_lock, &next_writer_lock),
        "unexpired gc_tombstones evicted a key lock held by a waiting writer"
    );
}

#[test]
fn gc_tombstones_removes_unreferenced_tombstone_key_lock() {
    let engine = new_engine();
    engine.put_local("k", b"v".to_vec());

    // Keep an extra clone across `delete_local` so `try_cleanup_key_lock` leaves the entry.
    let stale_handle = engine.key_lock_for("k");
    assert_eq!(engine.delete_local("k"), Some(b"v".to_vec()));
    drop(stale_handle);

    assert_eq!(
        engine
            .key_locks
            .get("k")
            .map(|entry| Arc::strong_count(entry.value())),
        Some(1)
    );

    assert_eq!(engine.gc_tombstones(Duration::ZERO), 1);
    assert!(!engine.key_locks.contains_key("k"));
}
