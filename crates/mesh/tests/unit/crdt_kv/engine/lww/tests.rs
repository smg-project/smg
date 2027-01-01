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

fn fallbacks_during<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let lock_before = KEY_LOCK_ENTRY_FALLBACKS.with(std::cell::Cell::get);
    let meta_before = METADATA_ENTRY_FALLBACKS.with(std::cell::Cell::get);
    let out = f();
    let lock_after = KEY_LOCK_ENTRY_FALLBACKS.with(std::cell::Cell::get);
    let meta_after = METADATA_ENTRY_FALLBACKS.with(std::cell::Cell::get);
    (out, lock_after - lock_before, meta_after - meta_before)
}

#[test]
fn existing_key_writes_and_merges_skip_entry_fallbacks_and_preserve_lww_parity() {
    let engine = new_engine();
    let peer_a = ReplicaId::new();
    let peer_b = ReplicaId::new();

    let (prev, lk, md) = fallbacks_during(|| engine.put_local("k", b"v1".to_vec()));
    assert_eq!((prev, lk, md), (None, 1, 1));

    let (prev, lk, md) = fallbacks_during(|| engine.put_local("k", b"v2".to_vec()));
    assert_eq!((prev, lk, md), (Some(b"v1".to_vec()), 0, 0));
    assert_eq!(engine.get("k"), Some(b"v2".to_vec()));

    let (diff, lk, md) = fallbacks_during(|| {
        engine.apply_remote_ops(vec![
            Operation::insert("k".to_string(), b"r100".to_vec(), 100, peer_a),
            Operation::insert("k".to_string(), b"r50".to_vec(), 50, peer_b),
        ])
    });
    assert_eq!((lk, md), (0, 0));
    assert_eq!(engine.get("k"), Some(b"r100".to_vec()));
    assert_eq!(diff.len(), 1);
    assert_eq!(diff[0].value, Some(b"r100".to_vec()));

    let (accepted, _, md) = fallbacks_during(|| engine.record_insert_metadata("k", 100, peer_a));
    assert_eq!((accepted, md), (false, 0));

    let (accepted, _, md) = fallbacks_during(|| engine.record_remove_metadata("k", 100, peer_a));
    assert_eq!((accepted, md), (true, 0));

    let (accepted, _, md) = fallbacks_during(|| engine.record_remove_metadata("k", 100, peer_a));
    assert_eq!((accepted, md), (false, 0));

    let (accepted, _, md) = fallbacks_during(|| engine.record_remove_metadata("k", 90, peer_b));
    assert_eq!((accepted, md), (false, 0));

    let (accepted, _, md) = fallbacks_during(|| engine.record_remove_metadata("k", 120, peer_b));
    assert_eq!((accepted, md), (true, 0));

    let (accepted, _, md) = fallbacks_during(|| engine.record_insert_metadata("k", 120, peer_b));
    assert_eq!((accepted, md), (false, 0));

    let ((), lk, md) = fallbacks_during(|| engine.apply_insert("k", b"r150".to_vec(), 150, peer_b));
    assert_eq!((lk, md), (0, 0));
    assert_eq!(engine.get("k"), Some(b"r150".to_vec()));

    engine.clock.update(150);
    let (removed, lk, md) = fallbacks_during(|| engine.delete_local("k"));
    assert_eq!((removed, lk, md), (Some(b"r150".to_vec()), 0, 0));
    assert!(!engine.key_locks.contains_key("k"));

    let (prev, lk, md) = fallbacks_during(|| engine.put_local("k", b"revived".to_vec()));
    assert_eq!((prev, lk, md), (None, 1, 0));
    assert_eq!(engine.get("k"), Some(b"revived".to_vec()));

    let (removed, lk, md) = fallbacks_during(|| engine.delete_local("never-seen"));
    assert_eq!((removed, lk, md), (None, 1, 1));
    assert!(!engine.key_locks.contains_key("never-seen"));
}

#[test]
fn concurrent_insert_remove_and_gc_preserve_lock_reuse_and_lww_convergence() {
    use std::sync::Barrier;

    let engine = Arc::new(new_engine());
    engine.put_local("hot", b"init".to_vec());

    let barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|scope| {
        for tid in 0..4u64 {
            let eng = Arc::clone(&engine);
            let bar = Arc::clone(&barrier);
            scope.spawn(move || {
                let peer = ReplicaId::new();
                bar.wait();
                for step in 1..=128u64 {
                    match tid {
                        0 => {
                            let _ = eng.put_local("hot", format!("p{step}").into_bytes());
                        }
                        1 => {
                            if step % 2 == 0 {
                                let _ = eng.delete_local("hot");
                            } else {
                                let lock = eng.key_lock_for("hot");
                                eng.try_cleanup_key_lock("hot", &lock);
                            }
                        }
                        2 => {
                            let ts = step * 3;
                            let _ = eng.apply_remote_ops(vec![
                                Operation::insert("hot".to_string(), b"rem".to_vec(), ts, peer),
                                Operation::remove("hot".to_string(), ts.saturating_sub(1), peer),
                            ]);
                        }
                        _ => {
                            let _ = eng.gc_tombstones(Duration::ZERO);
                            let _ = eng.get("hot");
                        }
                    }
                }
            });
        }
    });

    let meta_is_live = engine.metadata.get("hot").is_some_and(|versions| {
        versions
            .iter()
            .max_by_key(|v| v.version_key())
            .is_some_and(|winner| !winner.is_tombstone)
    });
    assert_eq!(
        engine.store.contains_key("hot"),
        meta_is_live,
        "store presence must match winning LWW metadata after concurrent access"
    );

    let _ = engine.delete_local("hot");
    assert!(!engine.key_locks.contains_key("hot"));
    assert_eq!(engine.gc_tombstones(Duration::ZERO), 1);
    assert!(!engine.metadata.contains_key("hot"));
    assert!(!engine.store.contains_key("hot"));
}
