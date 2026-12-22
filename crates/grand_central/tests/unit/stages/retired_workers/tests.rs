use std::cell::Cell;

use super::*;

thread_local! {
    static FENCE_PROBES: Cell<usize> = const { Cell::new(0) };
    static WINDOW_BUILDS: Cell<usize> = const { Cell::new(0) };
    static BIT_CHECKS: Cell<usize> = const { Cell::new(0) };
    static TIME_READS: Cell<usize> = const { Cell::new(0) };
    static WORD_READS: Cell<usize> = const { Cell::new(0) };
    static MASK_LOADS: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn record_probe() {
    FENCE_PROBES.set(FENCE_PROBES.get() + 1);
}

pub(crate) fn take_probes() -> usize {
    FENCE_PROBES.replace(0)
}

pub(crate) fn record_window_build() {
    WINDOW_BUILDS.set(WINDOW_BUILDS.get() + 1);
}

pub(crate) fn take_window_builds() -> usize {
    WINDOW_BUILDS.replace(0)
}

pub(crate) fn record_bit_check() {
    BIT_CHECKS.set(BIT_CHECKS.get() + 1);
}

pub(crate) fn take_bit_checks() -> usize {
    BIT_CHECKS.replace(0)
}

pub(crate) fn record_time_read() {
    TIME_READS.set(TIME_READS.get() + 1);
}

pub(crate) fn take_time_reads() -> usize {
    TIME_READS.replace(0)
}

pub(crate) fn record_word_read() {
    WORD_READS.set(WORD_READS.get() + 1);
}

pub(crate) fn take_word_reads() -> usize {
    WORD_READS.replace(0)
}

pub(crate) fn record_mask_load() {
    MASK_LOADS.set(MASK_LOADS.get() + 1);
}

pub(crate) fn take_mask_loads() -> usize {
    MASK_LOADS.replace(0)
}

pub(crate) fn snap_gen(fence: &RetiredFence) -> (u64, usize) {
    let ptr = fence
        .snap
        .load()
        .as_deref()
        .map_or(0, |s| Arc::as_ptr(&s.fenced) as usize);
    (fence.state.load(Ordering::Acquire) >> 2, ptr)
}

#[test]
fn bits_mask_skips_times_allocation_for_simultaneous_retirements() {
    let t0 = Instant::now();
    let t1 = t0 + RETIRED_WORKER_TTL / 2;
    let t2 = t1 + RETIRED_WORKER_TTL / 4;
    let by_id: FxHashMap<WorkerId, u32> = (0..16u32)
        .map(|i| (WorkerId(u64::from(i) + 1), i))
        .collect();
    let places = PoolPlaces::from_map(by_id);
    let fence = RetiredFence::default();
    fence.register_pool(&places);

    let _ = take_window_builds();
    fence.edit(true, |w| {
        for i in 0..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t0);
        }
    });
    assert_eq!(take_window_builds(), 1);
    let snap = fence.snap.load_full().expect("active snapshot");
    match snap.masks.get(&places.id) {
        Some(PoolMask::Bits {
            base,
            mixed,
            oldest,
            newest,
        }) => {
            assert!(
                mixed.is_none(),
                "simultaneous retirements must not allocate mixed-age state"
            );
            assert_eq!((*oldest, *newest), (t0, t0));
            assert_eq!(base.words.len(), 1);
            assert_eq!(base.words[0], (1u64 << 12) - 1);
            assert_eq!(base.eligible_count, 4);
            assert_eq!(base.valid_from, None);
            assert_eq!(base.next_expiry, t0.checked_add(RETIRED_WORKER_TTL));
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }

    let _ = take_window_builds();
    fence.edit(true, |w| {
        for i in 6..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t1);
        }
    });
    assert_eq!(take_window_builds(), 1);
    let snap = fence.snap.load_full().expect("active snapshot");
    match snap.masks.get(&places.id) {
        Some(PoolMask::Bits {
            base,
            mixed,
            oldest,
            newest,
        }) => {
            let mixed = mixed
                .as_deref()
                .expect("mixed-age retirements must allocate expiry state");
            assert_eq!((*oldest, *newest), (t0, t1));
            assert_eq!(base.words[0], (1u64 << 12) - 1);
            assert_eq!(base.eligible_count, 4);
            assert!(Arc::ptr_eq(&mixed.active.load_full(), base));
            assert!(mixed.prev.load().is_none());
            assert_eq!(mixed.by_time.len(), 6);
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }

    let _ = take_window_builds();
    fence.edit(true, |w| {
        for i in 9..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t2);
        }
    });
    assert_eq!(take_window_builds(), 1);
    let snap = fence.snap.load_full().expect("active snapshot");
    match snap.masks.get(&places.id) {
        Some(PoolMask::Bits {
            base,
            mixed,
            oldest,
            newest,
        }) => {
            let mixed = mixed
                .as_deref()
                .expect("three-wave retirements must keep single active mask");
            assert_eq!((*oldest, *newest), (t0, t2));
            assert!(Arc::ptr_eq(&mixed.active.load_full(), base));
            assert_eq!(mixed.by_time.len(), 9);
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }
}

#[test]
fn staggered_512_retirements_build_single_active_mask_without_quadratic_windows() {
    let t0 = Instant::now();
    let rows: Vec<Candidate> = (0..512u32)
        .map(|i| Candidate::ready(i, WorkerId(u64::from(i) + 1), Default::default()))
        .collect();
    let places = PoolPlaces::of_candidates(&rows);
    let fence = RetiredFence::default();
    fence.register_pool(&places);

    let _ = take_window_builds();
    fence.edit(true, |w| {
        for i in 0..512u32 {
            w.retire(
                WorkerId(u64::from(i) + 1),
                t0 + Duration::from_millis(u64::from(i)),
            );
        }
    });
    assert_eq!(
        take_window_builds(),
        1,
        "512 individually staggered retirements must build one active mask, not 512 windows"
    );

    let snap = fence.snap.load_full().expect("active snapshot");
    match snap.masks.get(&places.id) {
        Some(PoolMask::Bits { base, mixed, .. }) => {
            let mixed = mixed.as_deref().expect("mixed-age state");
            assert_eq!(base.words.len(), 512 / 64, "active mask bitmap is O(len/8)");
            assert_eq!(base.eligible_count, 0);
            assert!(Arc::ptr_eq(&mixed.active.load_full(), base));
            assert!(mixed.prev.load().is_none());
            assert_eq!(mixed.by_time.len(), 511);
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }

    // Lazy pool registration after 512 staggered retirements also builds only one active mask.
    let lazy_places = PoolPlaces::of_candidates(&rows);
    let _ = take_window_builds();
    fence.register_pool(&lazy_places);
    assert_eq!(
        take_window_builds(),
        1,
        "lazy pool registration with 512 staggered retirements must build one active mask"
    );

    // Bounded single-worker lookup right at partial expiry is O(1) with zero rebuilds.
    let mid = t0 + Duration::from_millis(255) + RETIRED_WORKER_TTL;
    let live = fence.load_live_with(|| {}, || mid).expect("live");
    let mut hits = [0u32; INDEX_CAP];
    let mut count = 0usize;
    let _ = (
        take_probes(),
        take_window_builds(),
        take_bit_checks(),
        take_time_reads(),
    );
    let ResolveOutcome::Bits(mask) = live.resolve_into(&places, &rows, &mut hits, &mut count)
    else {
        panic!("expected ResolveOutcome::Bits");
    };
    assert!(!mask.contains(255), "0..256 expired at +255ms + TTL");
    assert!(mask.contains(256), "256..512 still live at +255ms + TTL");
    assert_eq!(take_probes(), 0);
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_bit_checks(), 2);
    assert_eq!(take_time_reads(), 2);

    // Publish +255ms expiry transition outside placement (2 pools x (256 expired + 1 live peek)).
    let _ = (take_window_builds(), take_time_reads());
    fence.sweep(mid);
    assert_eq!(take_window_builds(), 2);
    assert_eq!(take_time_reads(), 2 * 257);

    // Cached reads at +255ms perform zero rebuilds and zero timestamp reads.
    let mut out = Vec::new();
    for _ in 0..2 {
        out.clear();
        let _ = (take_window_builds(), take_time_reads());
        mask.extend_eligible(512, &mut out);
        assert_eq!(out, (0..256u32).collect::<Vec<_>>());
        assert_eq!(take_window_builds(), 0);
        assert_eq!(take_time_reads(), 0);
    }

    // Publish +399ms expiry transition outside placement (2 pools x (144 expired + 1 live peek)),
    // retaining +255ms in prev.
    let late = t0 + Duration::from_millis(399) + RETIRED_WORKER_TTL;
    let _ = (take_window_builds(), take_time_reads());
    fence.sweep(late);
    assert_eq!(take_window_builds(), 2);
    assert_eq!(take_time_reads(), 2 * 145);

    let late_live = fence.load_live_with(|| {}, || late).expect("live");
    let ResolveOutcome::Bits(late_mask) =
        late_live.resolve_into(&places, &rows, &mut hits, &mut count)
    else {
        panic!("expected ResolveOutcome::Bits");
    };
    out.clear();
    let _ = (take_window_builds(), take_time_reads());
    late_mask.extend_eligible(512, &mut out);
    assert_eq!(out, (0..400u32).collect::<Vec<_>>());
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_time_reads(), 0);

    // Delayed 1 wave behind (+255ms): served from retained `prev` with 0 rebuilds and 0 time reads.
    for _ in 0..2 {
        out.clear();
        let _ = (take_window_builds(), take_time_reads());
        mask.extend_eligible(512, &mut out);
        assert_eq!(out, (0..256u32).collect::<Vec<_>>());
        assert_eq!(take_window_builds(), 0);
        assert_eq!(take_time_reads(), 0);
    }

    // Delayed >= 2 waves behind (+99ms): O(log D) partition_point fallback, zero locks/rebuilds.
    let older = t0 + Duration::from_millis(99) + RETIRED_WORKER_TTL;
    let older_live = fence.load_live_with(|| {}, || older).expect("live");
    let ResolveOutcome::Bits(older_mask) =
        older_live.resolve_into(&places, &rows, &mut hits, &mut count)
    else {
        panic!("expected ResolveOutcome::Bits");
    };
    for _ in 0..2 {
        out.clear();
        let _ = (take_window_builds(), take_time_reads());
        older_mask.extend_eligible(512, &mut out);
        assert_eq!(out, (0..100u32).collect::<Vec<_>>());
        assert_eq!(take_window_builds(), 0);
        assert_eq!(
            take_time_reads(),
            10,
            "delayed read on 511-entry by_time must do O(log D) = 10 time reads, not 512"
        );
    }
    out.clear();
    late_mask.extend_eligible(512, &mut out);
    assert_eq!(out, (0..400u32).collect::<Vec<_>>());
    assert_eq!(take_window_builds(), 0);
    assert_eq!(take_time_reads(), 0);
}

#[test]
fn non_monotonic_partial_word_expiry_pins_by_time_order_and_tail_mask_fallback() {
    let t0 = Instant::now();
    let rows: Vec<Candidate> = (0..100u32)
        .map(|i| Candidate::ready(i, WorkerId(u64::from(i) + 1), Default::default()))
        .collect();
    let places = PoolPlaces::of_candidates(&rows);
    let fence = RetiredFence::default();
    fence.register_pool(&places);

    let waves: [(Duration, &[u32]); 5] = [
        (Duration::ZERO, &[70, 71, 72]),
        (Duration::from_secs(1), &[2, 3, 4]),
        (Duration::from_secs(2), &[64, 65, 66]),
        (Duration::from_secs(3), &[5, 6, 7]),
        (Duration::from_secs(4), &[96, 97, 98, 99]),
    ];
    fence.edit(true, |w| {
        for (offset, positions) in waves {
            let at = t0 + offset;
            for &pos in positions {
                w.retire(WorkerId(u64::from(pos) + 1), at);
            }
        }
    });

    let eligible_without =
        |fenced: &[u32]| -> Vec<u32> { (0..100u32).filter(|p| !fenced.contains(p)).collect() };
    let resolve_at = |now: Instant| -> (LiveFence, Vec<u32>, usize, usize) {
        let live = fence.load_live_with(|| {}, || now).expect("live");
        let mut hits = [0u32; INDEX_CAP];
        let mut count = 0usize;
        let ResolveOutcome::Bits(mask) = live.resolve_into(&places, &rows, &mut hits, &mut count)
        else {
            panic!("expected ResolveOutcome::Bits");
        };
        let mut out = Vec::new();
        let _ = (take_window_builds(), take_time_reads());
        mask.extend_eligible(100, &mut out);
        (live, out, take_window_builds(), take_time_reads())
    };

    // A: advance past t0 (rows 70..=72); fails if by_time is sorted by position.
    assert_eq!(fence.next_expiry(t0), t0.checked_add(RETIRED_WORKER_TTL));
    let now_a = t0 + RETIRED_WORKER_TTL + Duration::from_millis(500);
    let _ = (take_window_builds(), take_time_reads());
    fence.sweep(now_a);
    assert_eq!(take_window_builds(), 1);
    assert_eq!(take_time_reads(), 4);
    assert_eq!(
        fence.next_expiry(now_a),
        (t0 + Duration::from_secs(1)).checked_add(RETIRED_WORKER_TTL)
    );
    let (_live_a, out_a, builds_a, reads_a) = resolve_at(now_a);
    assert_eq!(
        out_a,
        eligible_without(&[2, 3, 4, 5, 6, 7, 64, 65, 66, 96, 97, 98, 99])
    );
    assert_eq!(builds_a, 0);
    assert_eq!(reads_a, 0);

    // B: advance past t0+3s (prev retains A's mask).
    let now_b = t0 + Duration::from_secs(3) + RETIRED_WORKER_TTL + Duration::from_millis(1);
    let _ = (take_window_builds(), take_time_reads());
    fence.sweep(now_b);
    assert_eq!(take_window_builds(), 1);
    assert_eq!(take_time_reads(), 9);
    assert_eq!(
        fence.next_expiry(now_b),
        (t0 + Duration::from_secs(4)).checked_add(RETIRED_WORKER_TTL)
    );
    let (_live_b, out_b, builds_b, reads_b) = resolve_at(now_b);
    assert_eq!(out_b, eligible_without(&[96, 97, 98, 99]));
    assert_eq!(builds_b, 0);
    assert_eq!(reads_b, 0);

    // C: delayed read two boundaries behind B (misses both active and prev), pinning unretired
    // rows (!word) and the partial last-word tail mask (& valid) on a 100-row pool.
    let now_c = t0 + Duration::from_secs(1) + RETIRED_WORKER_TTL + Duration::from_millis(500);
    let (_live_c, out_c, builds_c, reads_c) = resolve_at(now_c);
    assert_eq!(
        out_c,
        eligible_without(&[5, 6, 7, 64, 65, 66, 96, 97, 98, 99])
    );
    assert_eq!(builds_c, 0);
    assert!(
        (1..=5).contains(&reads_c),
        "delayed fallback on 12-entry by_time must read O(log D) timestamps, got {reads_c}"
    );

    // Full expiry clears the fence outside placement.
    let now_done = t0 + Duration::from_secs(4) + RETIRED_WORKER_TTL;
    fence.sweep(now_done);
    assert!(!fence.is_active());
    assert_eq!(fence.next_expiry(now_done), None);
}
