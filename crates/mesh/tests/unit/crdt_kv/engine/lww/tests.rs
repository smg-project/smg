use std::{
    sync::Arc,
    time::{Duration, Instant},
};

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

    assert_eq!(engine.gc_tombstones(Duration::ZERO), 0);

    let next_writer_lock = engine.key_lock_for("k");
    assert!(
        Arc::ptr_eq(&waiting_writer_lock, &next_writer_lock),
        "gc_tombstones evicted a key lock held by a waiting writer"
    );
    assert_eq!(Arc::strong_count(&waiting_writer_lock), 3);

    drop(next_writer_lock);
    engine.try_cleanup_key_lock("k", &waiting_writer_lock);
    drop(waiting_writer_lock);
    assert!(!engine.key_locks.contains_key("k"));
    assert_eq!(engine.gc_tombstones(Duration::ZERO), 1);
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

#[test]
fn gc_tombstones_reclaims_lock_orphaned_after_concurrent_cleanup() {
    let engine = new_engine();
    engine.put_local("k", b"v".to_vec());
    assert_eq!(engine.delete_local("k"), Some(b"v".to_vec()));

    let first_writer = engine.key_lock_for("k");
    let second_writer = engine.key_lock_for("k");
    engine.try_cleanup_key_lock("k", &first_writer);
    engine.try_cleanup_key_lock("k", &second_writer);
    assert!(engine.key_locks.contains_key("k"));

    drop(first_writer);
    let first_gc = engine.gc_tombstones(Duration::ZERO);
    drop(second_writer);
    let second_gc = engine.gc_tombstones(Duration::ZERO);

    assert_eq!(
        (first_gc, second_gc, engine.key_locks.contains_key("k")),
        (0, 1, false),
        "GC orphaned key_locks entry instead of deferring tombstone purge"
    );
}

#[test]
fn gc_tombstones_defers_purge_when_writer_arrives_before_metadata_removal() {
    let engine = Arc::new(new_engine());
    for _ in 0..16 {
        engine.put_local("k", b"v".to_vec());
        assert_eq!(engine.delete_local("k"), Some(b"v".to_vec()));

        // Seed a count-1 entry so the test observes GC finish `key_locks.remove_if`.
        drop(engine.key_lock_for("k"));
        assert!(engine.key_locks.contains_key("k"));

        let meta_read = engine.metadata.get("k").expect("tombstone present");
        let gc_engine = Arc::clone(&engine);
        let gc = std::thread::spawn(move || gc_engine.gc_tombstones(Duration::ZERO));

        let deadline = Instant::now() + Duration::from_secs(5);
        while engine.key_locks.contains_key("k") {
            if (gc.is_finished() || Instant::now() >= deadline)
                && engine.key_locks.contains_key("k")
            {
                drop(meta_read);
                let result = gc.join().expect("gc thread panicked");
                panic!(
                    "GC did not prune the count-1 key lock before metadata removal \
                     (returned {result})"
                );
            }
            std::thread::yield_now();
        }
        std::thread::yield_now();

        drop(engine.key_lock_for("k"));
        drop(meta_read);

        let first_gc = gc.join().expect("gc thread panicked");
        let second_gc = engine.gc_tombstones(Duration::ZERO);

        assert_eq!(
            (first_gc, second_gc, engine.key_locks.contains_key("k")),
            (0, 1, false),
            "GC purged tombstone after key_locks was recreated before metadata.remove_if"
        );
    }
}
