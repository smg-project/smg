use std::sync::{
    atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::SeqCst},
    Arc,
};

use super::{
    super::{Hold, LoadLimits, Tally, WorkerLoad, UNCOUNTED, UNREPORTED},
    Sizing, NO_SLOT,
};
use crate::engine::view::WorkerId;

fn stub_load(id: u64) -> Arc<WorkerLoad> {
    Arc::new(WorkerLoad {
        on: Tally::default(),
        sent: Tally::default(),
        over: AtomicU64::new(UNCOUNTED | UNREPORTED),
        stated: Box::new([]),
        near: Tally::default(),
        restating: AtomicU32::new(0),
        live_worker: None,
        unsent_in_flight: AtomicI64::new(0),
        tx_active: AtomicU32::new(0),
        tx_epoch: AtomicU64::new(0),
        rejudge: AtomicBool::new(false),
        worker: (WorkerId(id), 0, 1),
        report_at: AtomicU64::new(0),
        load_panicked: AtomicBool::new(false),
    })
}

fn snapshot_dirty(sizing: &Sizing) -> Vec<u32> {
    let summary = sizing.dirty.summary.load(SeqCst);
    let mut slots = Vec::new();
    for (word, bits) in sizing.dirty.words.iter().enumerate() {
        let mut mask = bits.load(SeqCst);
        if mask != 0 {
            assert_ne!(
                summary & (1_u64 << word),
                0,
                "non-zero dirty word {word} must have its summary bit set"
            );
        }
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            slots.push(u32::try_from((word << 6) + bit).expect("inline slot fits u32"));
            mask &= mask - 1;
        }
    }
    let overflow = sizing.dirty.overflow.lock();
    if !overflow.is_empty() {
        assert!(
            sizing.dirty.overflowed.load(SeqCst),
            "non-empty overflow set must have overflowed flag set"
        );
    }
    slots.extend(overflow.iter().copied());
    slots.sort_unstable();
    slots
}

pub(crate) fn dirty_slots(limits: &LoadLimits, pool: usize) -> Vec<u32> {
    let sizing = limits.sizing(pool).expect("sized pool");
    snapshot_dirty(sizing)
}

pub(crate) fn overflow_slots(limits: &LoadLimits, pool: usize) -> Vec<u32> {
    let sizing = limits.sizing(pool).expect("sized pool");
    let mut slots: Vec<u32> = sizing.dirty.overflow.lock().iter().copied().collect();
    slots.sort_unstable();
    slots
}

pub(crate) fn member_slots(limits: &LoadLimits, pool: usize) -> Vec<(u32, bool)> {
    let sizing = limits.sizing(pool).expect("sized pool");
    let g = sizing.inner.lock();
    g.members
        .iter()
        .enumerate()
        .filter_map(|(idx, entry)| {
            entry
                .as_ref()
                .map(|(_, unobs)| (u32::try_from(idx).expect("slot fits u32"), *unobs))
        })
        .collect()
}

pub(crate) fn free_len(limits: &LoadLimits, pool: usize) -> usize {
    limits
        .sizing(pool)
        .expect("sized pool")
        .inner
        .lock()
        .free
        .len()
}

pub(crate) fn cached_share(limits: &LoadLimits, pool: usize) -> u64 {
    limits.sizing(pool).expect("sized pool").inner.lock().share
}

pub(crate) fn refresh_slot(limits: &LoadLimits, pool: usize, slot: u32) {
    limits.sizing(pool).expect("sized pool").refresh_slot(slot);
}

#[test]
fn register_recycles_freed_slots_and_guards_double_and_stale_unregister() {
    let sizing = Sizing::of(&Hold::NONE);
    let a = stub_load(1);
    let b = stub_load(2);
    let c = stub_load(3);

    let sa = sizing.register(&a, false);
    let sb = sizing.register(&b, true);
    assert_eq!((sa, sb), (0, 1));
    assert_eq!(Arc::strong_count(&a), 2);

    sizing.mark_dirty(sa);
    sizing.unregister(sa, &a);
    assert_eq!(Arc::strong_count(&a), 1, "unregister releases WorkerLoad");
    assert!(
        snapshot_dirty(&sizing).is_empty(),
        "unregister clears dirty bit"
    );
    assert_eq!(sizing.inner.lock().free, vec![0]);

    sizing.unregister(sa, &a);
    assert_eq!(
        sizing.inner.lock().free,
        vec![0],
        "double unregister must not double-push free slot"
    );

    let sc = sizing.register(&c, true);
    assert_eq!(sc, 0, "new member recycles freed slot 0");
    assert_eq!(sizing.inner.lock().free.len(), 0);
    sizing.mark_dirty(sc);

    sizing.unregister(sa, &a);
    assert_eq!(
        Arc::strong_count(&c),
        2,
        "stale unregister from old member must not evict new occupant"
    );
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0],
        "stale unregister must not clear new occupant dirty bit"
    );

    sizing.mark_dirty(NO_SLOT);
    sizing.refresh_slot(NO_SLOT);
    sizing.unregister(NO_SLOT, &c);
    assert_eq!(snapshot_dirty(&sizing), vec![0]);

    sizing.unregister(sc, &c);
    sizing.unregister(sb, &b);
    assert_eq!(Arc::strong_count(&b), 1);
    assert_eq!(Arc::strong_count(&c), 1);
    assert!(sizing.inner.lock().members.iter().all(Option::is_none));
}

#[test]
fn dirty_bitmask_splits_inline_and_overflow_slots_and_clears_individually() {
    let sizing = Sizing::of(&Hold::NONE);
    let total = 4105_usize;
    let loads: Vec<_> = (0..total).map(|i| stub_load(i as u64)).collect();
    for (i, load) in loads.iter().enumerate() {
        assert_eq!(
            sizing.register(load, i % 2 == 1),
            u32::try_from(i).expect("slot fits u32")
        );
    }

    for slot in [0_u32, 63, 64, 4095] {
        sizing.mark_dirty(slot);
    }
    assert!(!sizing.dirty.overflowed.load(SeqCst));
    assert!(sizing.dirty.overflow.lock().is_empty());
    assert_eq!(snapshot_dirty(&sizing), vec![0, 63, 64, 4095]);

    for slot in [4096_u32, 4100, 4104] {
        sizing.mark_dirty(slot);
    }
    assert!(sizing.dirty.overflowed.load(SeqCst));
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 63, 64, 4095, 4096, 4100, 4104]
    );

    sizing.refresh_slot(63);
    sizing.refresh_slot(4100);
    assert_eq!(snapshot_dirty(&sizing), vec![0, 64, 4095, 4096, 4104]);

    let mut drained = Vec::new();
    sizing.dirty.drain(|slot| drained.push(slot));
    drained.sort_unstable();
    assert_eq!(drained, vec![0, 64, 4095, 4096, 4104]);
    assert!(snapshot_dirty(&sizing).is_empty());
    assert_eq!(sizing.dirty.summary.load(SeqCst), 0);
    assert!(!sizing.dirty.overflowed.load(SeqCst));

    sizing.mark_dirty(4102);
    sizing.unregister(4102, &loads[4102]);
    assert!(sizing.dirty.overflow.lock().is_empty());
    assert_eq!(sizing.register(&loads[4102], false), 4102);
}

#[test]
fn odd_restating_preserves_dirty_bit_and_requests_rejudge() {
    let sizing = Sizing::of(&Hold::NONE);
    let inline = stub_load(1);
    let overflow_loads: Vec<_> = (0..4097).map(|i| stub_load(i + 2)).collect();
    let s0 = sizing.register(&inline, false);
    assert_eq!(s0, 0);
    let mut overflow_slot = 0;
    for load in &overflow_loads {
        overflow_slot = sizing.register(load, false);
    }
    assert_eq!(overflow_slot, 4097);

    inline.restating.store(1, SeqCst);
    overflow_loads[4096].restating.store(3, SeqCst);
    sizing.mark_dirty(s0);
    sizing.mark_dirty(overflow_slot);

    sizing.refresh_slot(s0);
    sizing.refresh_slot(overflow_slot);
    assert!(inline.rejudge.load(SeqCst));
    assert!(overflow_loads[4096].rejudge.load(SeqCst));
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 4097],
        "odd restating must re-mark both inline and overflow slots dirty"
    );

    inline.restating.store(2, SeqCst);
    overflow_loads[4096].restating.store(4, SeqCst);
    sizing.refresh_slot(s0);
    sizing.refresh_slot(overflow_slot);
    assert!(
        snapshot_dirty(&sizing).is_empty(),
        "even restating must clear dirty bits"
    );
}
