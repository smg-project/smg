use std::cell::Cell;

use super::*;

thread_local! {
    static FENCE_PROBES: Cell<usize> = const { Cell::new(0) };
    static TIME_READS: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn record_probe() {
    FENCE_PROBES.set(FENCE_PROBES.get() + 1);
}

pub(crate) fn take_probes() -> usize {
    FENCE_PROBES.replace(0)
}

pub(crate) fn record_time_read() {
    TIME_READS.set(TIME_READS.get() + 1);
}

pub(crate) fn take_time_reads() -> usize {
    TIME_READS.replace(0)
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
    let by_id: FxHashMap<WorkerId, u32> = (0..16u32)
        .map(|i| (WorkerId(u64::from(i) + 1), i))
        .collect();
    let places = PoolPlaces::from_map(by_id);
    let fence = RetiredFence::default();
    fence.register_pool(&places);

    fence.edit(true, |w| {
        for i in 0..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t0);
        }
    });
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
                "simultaneous retirements must not allocate mixed-age times"
            );
            assert_eq!((*oldest, *newest), (t0, t0));
            assert_eq!(words[0], (1u64 << 12) - 1);
            assert_eq!(&**eligible, &[12, 13, 14, 15]);
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }

    fence.edit(true, |w| {
        for i in 6..12u32 {
            w.retire(WorkerId(u64::from(i) + 1), t1);
        }
    });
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
                .expect("mixed-age retirements must allocate mixed-age state");
            assert_eq!((*oldest, *newest), (t0, t1));
            assert_eq!(words[0], (1u64 << 12) - 1);
            assert_eq!(&**eligible, &[12, 13, 14, 15]);
            assert_eq!(mixed.times.len(), 16);
            assert!(mixed.times[..6].iter().all(|&at| at == t0));
            assert!(mixed.times[6..12].iter().all(|&at| at == t1));
        }
        other => panic!("expected PoolMask::Bits, got {other:?}"),
    }
}
