//! Zero-allocation `prefill_throughput` and O(1) pending-queue tests for `LoadTracker`.

use std::{
    cell::Cell,
    panic::{catch_unwind, AssertUnwindSafe},
};

use engine_zmq_client::LoadSignal;

use super::*;
use crate::{
    metrics::{Identity, ServicerMetrics},
    servicer::Shared,
    testing::counting_alloc,
};

struct StubWireState {
    shared: Shared,
}

impl StubWireState {
    fn new() -> Arc<Self> {
        let identity = Identity {
            model: "test".into(),
            wire: "test",
            ranks: 2,
            max_model_len: 1024,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        };
        let metrics = ServicerMetrics::new(&identity, false).expect("disabled metrics");
        Arc::new(Self {
            shared: Shared::new(None, metrics, None, None),
        })
    }
}

impl WireState for StubWireState {
    fn shared(&self) -> &Shared {
        &self.shared
    }
}

#[test]
fn estimate_at_allocates_zero_heap_memory_across_0_1_16_and_64_prefill_entries() {
    for count in [0usize, 1, 16, PREFILL_ENTRIES] {
        let tracker = LoadTracker::default();
        let origin = tracker.epoch;
        for index in 0..count {
            let start = ((count - 1 - index) as f64) * 2.0;
            let at = origin + Duration::from_millis(index as u64 * 500);
            tracker.prefill_computed_at(0, 1_000, start, start + 1.0, at);
        }
        tracker.submitted(0, &Arc::from("req-0"), 256);
        let now = origin + Duration::from_millis(count as u64 * 500);
        assert_eq!(tracker.prefill_entries(0), count);

        let before_total = counting_alloc::total_calls();
        let before = counting_alloc::THREAD_CALLS.with(Cell::get);
        let estimate = tracker.estimate_at(0, 4, now);
        let allocs = counting_alloc::THREAD_CALLS.with(Cell::get) - before;
        assert!(counting_alloc::total_calls() >= before_total);

        assert_eq!(
            allocs, 0,
            "estimate_at allocated {allocs} times with {count} prefill entries"
        );
        assert_eq!(estimate.queued_token_work, 256);
        let expected = (count >= 2).then_some(1_000.0);
        assert_eq!(estimate.prefill_throughput, expected);
    }
}

#[test]
fn prefill_union_at_capacity_handles_unsorted_overlapping_and_nested_intervals() {
    let tracker = LoadTracker::default();
    let origin = tracker.epoch;
    // 64 distinct entries fed out of order (step 17 mod 64, coprime to 64), all within TTL.
    for index in 0..PREFILL_ENTRIES {
        let logical = (index * 17) % PREFILL_ENTRIES;
        let start = logical as f64 * 0.5;
        let end = start + 1.0;
        let at = origin + Duration::from_millis(index as u64 * 500);
        tracker.prefill_computed_at(0, 500, start, end, at);
    }
    assert_eq!(tracker.prefill_entries(0), PREFILL_ENTRIES);
    // All 64 intervals cover [0.0, 32.5] continuously: 32_000 tokens / 32.5 s.
    let now = origin + Duration::from_millis((PREFILL_ENTRIES as u64 - 1) * 500);
    let rate = tracker
        .estimate_at(0, 0, now)
        .prefill_throughput
        .expect("64-entry rate");
    let expected = (PREFILL_ENTRIES as f64 * 500.0) / 32.5;
    assert!((rate - expected).abs() < 1e-9, "{rate} vs {expected}");

    // Nested + equal-start intervals count active wall seconds once.
    let nested = LoadTracker::default();
    let base = nested.epoch;
    nested.prefill_computed_at(0, 600, 10.0, 11.0, base);
    nested.prefill_computed_at(0, 1_400, 10.0, 14.0, base + Duration::from_secs(2));
    nested.prefill_computed_at(0, 1_000, 11.0, 12.0, base + Duration::from_secs(4));
    assert_eq!(
        nested
            .estimate_at(0, 0, base + Duration::from_secs(4))
            .prefill_throughput,
        Some(750.0)
    );
}

#[test]
fn pending_guard_handles_normal_drop_cancelled_drop_double_first_output_and_panic() {
    let state = StubWireState::new();
    let loads = &state.shared().loads;
    let signal = &state.shared().engine.load_signal;
    let now = Instant::now();

    // 1. Normal lifecycle: submitted -> first_output -> PendingGuard drop.
    let req1: Arc<str> = Arc::from("req-1");
    let v0 = signal.version();
    loads.submitted(0, &req1, 500);
    assert_eq!((loads.pending(), loads.pending_slots()), (1, 1));
    assert_eq!(signal.version(), v0 + 1);
    {
        let _guard = PendingGuard::new(Arc::clone(&state), &req1);
        loads.first_output(0, &req1, 500, 100);
        assert_eq!((loads.pending(), loads.pending_slots()), (0, 0));
        assert_eq!(signal.version(), v0 + 2);
        // Double first_output is harmless and leaves pending at 0.
        loads.first_output(0, &req1, 500, 100);
        assert_eq!((loads.pending(), loads.pending_slots()), (0, 0));
        assert_eq!(signal.version(), v0 + 3);
    }
    // Dropping guard after first_output still bumps signal and keeps queue empty.
    assert_eq!((loads.pending(), loads.pending_slots()), (0, 0));
    assert_eq!(signal.version(), v0 + 4);

    // 2. Cancelled request: PendingGuard dropped without first_output still removes entry.
    let req2: Arc<str> = Arc::from("req-2");
    loads.submitted(0, &req2, 800);
    assert_eq!(loads.pending(), 1);
    {
        let _guard = PendingGuard::new(Arc::clone(&state), &req2);
    }
    assert_eq!((loads.pending(), loads.pending_slots()), (0, 0));
    assert_eq!(loads.estimate_at(0, 4, now).queued_token_work, 0);

    // 3. Panic unwind: PendingGuard drop removes pending entry cleanly.
    let req3: Arc<str> = Arc::from("req-3");
    loads.submitted(0, &req3, 600);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _guard = PendingGuard::new(Arc::clone(&state), &req3);
        panic!("stream task aborted");
    }));
    assert!(unwound.is_err());
    assert_eq!((loads.pending(), loads.pending_slots()), (0, 0));
}

#[test]
fn out_of_order_completion_across_ranks_trims_ends_and_compacts_at_slack() {
    let tracker = LoadTracker::default();
    let now = Instant::now();

    // Front and back trim shrink pending_slots immediately.
    let a: Arc<str> = Arc::from("a");
    let b: Arc<str> = Arc::from("b");
    let c: Arc<str> = Arc::from("c");
    tracker.submitted(0, &a, 100);
    tracker.submitted(1, &b, 200);
    tracker.submitted(0, &c, 300);
    assert_eq!((tracker.pending(), tracker.pending_slots()), (3, 3));
    tracker.finished("c");
    assert_eq!((tracker.pending(), tracker.pending_slots()), (2, 2));
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 100);
    tracker.finished("a");
    assert_eq!((tracker.pending(), tracker.pending_slots()), (1, 1));
    assert_eq!(tracker.estimate_at(1, 2, now).queued_token_work, 200);
    tracker.finished("b");
    assert_eq!((tracker.pending(), tracker.pending_slots()), (0, 0));

    // Small-queue mode stays unindexed up to PENDING_INDEX_THRESHOLD and transitions at +1.
    let small: Vec<Arc<str>> = (0..=PENDING_INDEX_THRESHOLD)
        .map(|i| Arc::from(format!("s-{i}")))
        .collect();
    for id in &small[..PENDING_INDEX_THRESHOLD] {
        tracker.submitted(0, id, 25);
    }
    assert!(!tracker.pending_indexed());
    assert_eq!(tracker.pending(), PENDING_INDEX_THRESHOLD);
    tracker.submitted(0, &small[PENDING_INDEX_THRESHOLD], 25);
    assert!(tracker.pending_indexed());
    assert_eq!(
        (tracker.pending(), tracker.pending_slots()),
        (PENDING_INDEX_THRESHOLD + 1, PENDING_INDEX_THRESHOLD + 1)
    );
    // Indexed front and back trim shrink pending_slots immediately.
    tracker.finished(&small[PENDING_INDEX_THRESHOLD]);
    assert_eq!(
        (tracker.pending(), tracker.pending_slots()),
        (PENDING_INDEX_THRESHOLD, PENDING_INDEX_THRESHOLD)
    );
    tracker.finished(&small[0]);
    assert_eq!(
        (tracker.pending(), tracker.pending_slots()),
        (PENDING_INDEX_THRESHOLD - 1, PENDING_INDEX_THRESHOLD - 1)
    );
    for id in &small[1..PENDING_INDEX_THRESHOLD] {
        tracker.finished(id);
    }
    assert!(!tracker.pending_indexed());
    assert_eq!((tracker.pending(), tracker.pending_slots()), (0, 0));

    // Exact slack boundary: 63 dead in the middle does not compact; 64th dead (> live) compacts.
    let head: Arc<str> = Arc::from("head");
    let tail: Arc<str> = Arc::from("tail");
    tracker.submitted(0, &head, 111);
    let mids: Vec<Arc<str>> = (0..PENDING_COMPACT_SLACK)
        .map(|i| Arc::from(format!("m-{i}")))
        .collect();
    for id in &mids {
        tracker.submitted(0, id, 50);
    }
    tracker.submitted(0, &tail, 222);
    for id in &mids[..PENDING_COMPACT_SLACK - 1] {
        tracker.first_output(0, id, 0, 0);
    }
    assert_eq!(tracker.pending(), 3);
    assert_eq!(tracker.pending_slots(), PENDING_COMPACT_SLACK + 2);
    tracker.first_output(0, &mids[PENDING_COMPACT_SLACK - 1], 0, 0);
    assert_eq!(tracker.pending(), 2);
    assert_eq!(tracker.pending_slots(), 2);
    assert_eq!(tracker.estimate_at(0, 1, now).queued_token_work, 222);
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 333);
    // Remaining requests after compaction still drop cleanly.
    tracker.finished("head");
    tracker.finished("tail");
    assert_eq!((tracker.pending(), tracker.pending_slots()), (0, 0));

    // Compaction also requires dead > live_pending: 64 live + 64 dead stays uncompacted until dead > live.
    let live: Vec<Arc<str>> = (0..PENDING_COMPACT_SLACK)
        .map(|i| Arc::from(format!("live-{i}")))
        .collect();
    let dead: Vec<Arc<str>> = (0..PENDING_COMPACT_SLACK)
        .map(|i| Arc::from(format!("dead-{i}")))
        .collect();
    tracker.submitted(1, &live[0], 10);
    for id in &dead {
        tracker.submitted(1, id, 10);
    }
    for id in &live[1..] {
        tracker.submitted(1, id, 10);
    }
    for id in &dead {
        tracker.finished(id);
    }
    assert_eq!(tracker.pending(), PENDING_COMPACT_SLACK);
    assert_eq!(tracker.pending_slots(), 2 * PENDING_COMPACT_SLACK);
    // Dropping one interior live request makes dead = 65 > live = 63, triggering compaction.
    tracker.finished(&live[1]);
    assert_eq!(tracker.pending(), PENDING_COMPACT_SLACK - 1);
    assert_eq!(tracker.pending_slots(), PENDING_COMPACT_SLACK - 1);
}

#[test]
fn duplicate_request_ids_preserve_fifo_removal_even_across_compaction() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    let dup: Arc<str> = Arc::from("dup");
    let keep_head: Arc<str> = Arc::from("keep-head");
    let keep_tail: Arc<str> = Arc::from("keep-tail");

    tracker.submitted(0, &keep_head, 50);
    tracker.submitted(0, &dup, 100);
    let mids: Vec<Arc<str>> = (0..PENDING_COMPACT_SLACK)
        .map(|i| Arc::from(format!("mid-{i}")))
        .collect();
    for id in &mids {
        tracker.submitted(0, id, 10);
    }
    tracker.submitted(0, &dup, 400);
    tracker.submitted(0, &keep_tail, 60);
    // Trigger compaction while both duplicate entries are live.
    for id in &mids {
        tracker.finished(id);
    }
    assert_eq!(tracker.pending(), 4);
    assert_eq!(tracker.pending_slots(), 4);
    // First removal takes the oldest "dup" (100), leaving youngest "dup" (400).
    tracker.first_output(0, "dup", 0, 0);
    assert_eq!(tracker.pending(), 3);
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 460);
    assert_eq!(tracker.estimate_at(0, 3, now).queued_token_work, 510);
    // Second removal takes the second "dup" (400).
    tracker.finished("dup");
    assert_eq!(tracker.pending(), 2);
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 110);
    // Third removal is a no-op that leaves remaining entries intact.
    tracker.finished("dup");
    assert_eq!(tracker.pending(), 2);
    tracker.finished("keep-head");
    tracker.finished("keep-tail");
    assert_eq!((tracker.pending(), tracker.pending_slots()), (0, 0));
}

#[test]
fn finished_on_absent_id_bumps_signal_without_touching_live_entries() {
    let signal = LoadSignal::default();
    let tracker = LoadTracker::new(signal.clone());
    let now = Instant::now();

    // Empty queue (lock-free fast path).
    let v0 = signal.version();
    tracker.finished("never-submitted");
    assert_eq!(signal.version(), v0 + 1);
    assert_eq!(tracker.pending(), 0);

    // Non-empty queue (O(1) map miss).
    tracker.submitted(0, &Arc::from("live"), 300);
    let v1 = signal.version();
    tracker.finished("already-gone");
    assert_eq!(signal.version(), v1 + 1);
    assert_eq!(tracker.pending(), 1);
    assert_eq!(tracker.estimate_at(0, 1, now).queued_token_work, 300);
}
