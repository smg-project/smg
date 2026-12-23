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
