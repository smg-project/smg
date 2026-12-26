use std::time::{Duration, Instant};

use super::{RetiredWorkers, RETIRED_WORKER_TTL};
use crate::engine::view::WorkerId;

#[test]
fn has_live_tracks_retirements_partial_admits_and_expiry() {
    let mut fence = RetiredWorkers::default();
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(2);
    let t2 = t0 + Duration::from_secs(4);
    let a = WorkerId(1);
    let b = WorkerId(2);

    assert!(!fence.has_live(t0));

    fence.retire(a, t0);
    assert!(fence.has_live(t0));
    assert!(fence.is_retired(a, t0));

    // Re-retiring `a` after `b` then admitting `a` leaves `b` as the newest live retirement.
    fence.retire(b, t1);
    fence.retire(a, t2);
    fence.admit(a);
    assert!(!fence.is_retired(a, t2));
    assert!(fence.is_retired(b, t2));
    assert!(fence.has_live(t2));
    assert!(fence.has_live(t1 + RETIRED_WORKER_TTL - Duration::from_millis(1)));
    assert!(!fence.has_live(t1 + RETIRED_WORKER_TTL));

    // Admitting the last retired worker clears `has_live` immediately.
    fence.admit(b);
    assert!(!fence.has_live(t2));
    assert!(fence.is_empty());
}

#[test]
fn fence_snapshot_handles_small_many_and_lazy_expiry() {
    use super::Fence;

    let mut retired = RetiredWorkers::default();
    let fence = Fence::new("consistent-hash");
    let t0 = Instant::now();
    assert!(!fence.is_flagged());

    let blocks = |id, t| {
        fence
            .load_live(t)
            .is_some_and(|g| g.as_deref().is_some_and(|f| f.blocks(id, t)))
    };

    retired.retire(WorkerId(10), t0);
    fence.publish(&retired, t0);
    assert!(fence.is_flagged());
    assert!(blocks(WorkerId(10), t0));
    assert!(!blocks(WorkerId(11), t0));

    // Expiry clears `is_flagged` lazily without locking.
    assert!(fence.load_live(t0 + RETIRED_WORKER_TTL).is_none());
    assert!(!fence.is_flagged());

    // Burst beyond linear-scan limit uses binary search on sorted entries.
    for id in 100..112 {
        retired.retire(WorkerId(id), t0);
    }
    fence.publish(&retired, t0);
    assert!(fence.is_flagged());
    assert!(blocks(WorkerId(100), t0));
    assert!(blocks(WorkerId(111), t0));
    assert!(!blocks(WorkerId(200), t0));
}
