use std::cell::Cell;

use super::*;

thread_local! {
    static FENCE_PROBES: Cell<usize> = const { Cell::new(0) };
    static WINDOW_BUILDS: Cell<usize> = const { Cell::new(0) };
    static BIT_CHECKS: Cell<usize> = const { Cell::new(0) };
    static ELIGIBLE_READS: Cell<usize> = const { Cell::new(0) };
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

pub(crate) fn record_eligible_read() {
    ELIGIBLE_READS.set(ELIGIBLE_READS.get() + 1);
}

pub(crate) fn take_eligible_reads() -> usize {
    ELIGIBLE_READS.replace(0)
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
            words,
            eligible,
            mixed,
            oldest,
            newest,
        }) => {
            assert!(
                mixed.is_none(),
                "simultaneous retirements must not allocate mixed-age windows"
            );
            assert_eq!((*oldest, *newest), (t0, t0));
            assert_eq!(words[0], (1u64 << 12) - 1);
            assert_eq!(&**eligible, &[12, 13, 14, 15]);
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }

    let _ = take_window_builds();
    fence.edit(true, |w| {
        for i in 6..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t1);
        }
    });
    assert_eq!(take_window_builds(), 2);
    let snap = fence.snap.load_full().expect("active snapshot");
    match snap.masks.get(&places.id) {
        Some(PoolMask::Bits {
            words,
            eligible,
            mixed,
            oldest,
            newest,
        }) => {
            let mixed = mixed
                .as_deref()
                .expect("mixed-age retirements must precompute expiry windows");
            assert_eq!((*oldest, *newest), (t0, t1));
            assert_eq!(words[0], (1u64 << 12) - 1);
            assert_eq!(&**eligible, &[12, 13, 14, 15]);
            assert!(mixed.boundaries.is_empty());
            assert_eq!(mixed.windows.len(), 1);
            assert_eq!(
                mixed.windows[0].words[0],
                ((1u64 << 12) - 1) ^ ((1u64 << 6) - 1)
            );
            assert_eq!(&*mixed.windows[0].rows, &[0, 1, 2, 3, 4, 5, 12, 13, 14, 15]);
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }

    let _ = take_window_builds();
    fence.edit(true, |w| {
        for i in 9..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t2);
        }
    });
    assert_eq!(take_window_builds(), 3);
    let snap = fence.snap.load_full().expect("active snapshot");
    match snap.masks.get(&places.id) {
        Some(PoolMask::Bits {
            mixed,
            oldest,
            newest,
            ..
        }) => {
            let mixed = mixed
                .as_deref()
                .expect("three-wave retirements must precompute two expiry windows");
            assert_eq!((*oldest, *newest), (t0, t2));
            assert_eq!(&*mixed.boundaries, &[t1]);
            assert_eq!(mixed.windows.len(), 2);
            assert_eq!(
                mixed.windows[0].words[0],
                ((1u64 << 12) - 1) ^ ((1u64 << 6) - 1)
            );
            assert_eq!(&*mixed.windows[0].rows, &[0, 1, 2, 3, 4, 5, 12, 13, 14, 15]);
            assert_eq!(
                mixed.windows[1].words[0],
                ((1u64 << 12) - 1) ^ ((1u64 << 9) - 1)
            );
            assert_eq!(
                &*mixed.windows[1].rows,
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15]
            );
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }
}
