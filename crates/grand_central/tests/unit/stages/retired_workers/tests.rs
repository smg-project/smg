use std::time::{Duration, Instant};

use super::*;

pub(crate) fn known_len(fence: &RetirementFence) -> usize {
    fence.state.read().0.len()
}

pub(crate) fn fenced_len(fence: &RetirementFence) -> usize {
    fence.state.read().1.fenced.len()
}

fn is_retired_at(fence: &RetirementFence, id: WorkerId, now: Instant) -> bool {
    fence.is_retired(id, now)
}

#[test]
fn retired_workers_has_live_tracks_admit_dedup_and_ttl() {
    let mut rw = RetiredWorkers::default();
    let t0 = Instant::now();
    assert!(!rw.has_live(t0));

    rw.retire(WorkerId(1), t0);
    rw.retire(WorkerId(1), t0);
    assert_eq!(rw.retired.len(), 1, "same-timestamp retire deduplicates");
    assert!(rw.has_live(t0));

    let t1 = t0 + Duration::from_secs(2);
    rw.retire(WorkerId(2), t1);
    assert!(rw.has_live(t1));

    rw.admit(WorkerId(2));
    assert!(rw.has_live(t1), "worker 1 is still live");
    assert_eq!(rw.retired.len(), 1, "admit trims stale back entry");

    let expired = t0 + RETIRED_WORKER_TTL;
    assert!(!rw.has_live(expired));

    rw.admit(WorkerId(1));
    assert!(rw.is_empty());
    assert!(rw.retired.is_empty());
}

#[test]
fn retirement_fence_updates_solely_from_membership_deltas_and_clears_lazily() {
    let fence = RetirementFence::default();
    let t0 = Instant::now();
    let (a, b, c) = (WorkerId(10), WorkerId(20), WorkerId(30));

    fence.apply(&Membership::Added(a), t0);
    fence.apply(&Membership::Added(b), t0);
    assert_eq!(known_len(&fence), 2);
    assert!(!fence.is_fenced());

    // Non-membership updates are ignored.
    fence.apply(&Membership::Relabelled(a), t0);
    fence.apply(&Membership::Resized(a), t0);
    fence.apply(&Membership::left(a, &["m".to_owned()]), t0);
    assert_eq!(known_len(&fence), 2);
    assert!(!fence.is_fenced());

    // Replaced retires old and admits new.
    fence.apply(&Membership::replaced(a, c), t0);
    assert!(fence.is_fenced());
    assert!(is_retired_at(&fence, a, t0));
    assert!(!is_retired_at(&fence, c, t0));
    assert_eq!(known_len(&fence), 2);

    // Snapshot admits returning worker a and fences omitted worker c.
    let t1 = t0 + Duration::from_secs(1);
    fence.apply(&Membership::Snapshot(&[a, b]), t1);
    assert!(fence.is_fenced());
    assert!(!is_retired_at(&fence, a, t1));
    assert!(is_retired_at(&fence, c, t1));
    assert_eq!(known_len(&fence), 2);

    // Second snapshot dropping readmitted a fences a again.
    let t2 = t1 + Duration::from_secs(1);
    fence.apply(&Membership::Snapshot(&[b]), t2);
    assert!(is_retired_at(&fence, a, t2));
    assert!(is_retired_at(&fence, c, t2));
    assert_eq!(known_len(&fence), 1);

    // Expiry lazily clears the AtomicBool fast path on read.
    let past = t2 + RETIRED_WORKER_TTL;
    assert!(!is_retired_at(&fence, a, past));
    assert!(!fence.is_fenced());

    // Empty snapshot fences all remaining known workers.
    fence.apply(&Membership::Snapshot(&[]), past);
    assert_eq!(known_len(&fence), 0);
    assert!(fence.is_fenced());
    assert!(is_retired_at(&fence, b, past));

    // Same-id Replaced keeps worker known and unfenced.
    fence.apply(&Membership::replaced(b, b), past);
    assert_eq!(known_len(&fence), 1);
    assert!(!is_retired_at(&fence, b, past));
    assert!(!fence.is_fenced());
}

#[test]
fn out_of_order_retire_keeps_newer_timestamp_live_and_admit_clears_all() {
    let mut rw = RetiredWorkers::default();
    let t1 = Instant::now();
    let t2 = t1 + Duration::from_secs(3);
    rw.retire(WorkerId(7), t2);
    rw.retire(WorkerId(7), t1);
    assert!(
        rw.has_live(t1 + RETIRED_WORKER_TTL),
        "t2 stays live past t1 expiry"
    );
    assert!(!rw.has_live(t2 + RETIRED_WORKER_TTL));

    rw.admit(WorkerId(7));
    assert!(rw.is_empty());
    assert!(rw.retired.is_empty());
}

#[test]
fn retirement_fence_succeed_copies_known_and_live_fence() {
    let stood = RetirementFence::default();
    let now = Instant::now();
    stood.apply(&Membership::Added(WorkerId(1)), now);
    stood.apply(&Membership::Added(WorkerId(2)), now);
    stood.apply(&Membership::Removed(WorkerId(1)), now);

    let next = RetirementFence::default();
    next.succeed(&stood);
    assert_eq!(known_len(&next), 1);
    assert!(next.is_fenced());
    assert!(is_retired_at(&next, WorkerId(1), now));
    assert!(!is_retired_at(&next, WorkerId(2), now));

    next.succeed(&next);
    assert_eq!(known_len(&next), 1);
}
