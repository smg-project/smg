use std::sync::{
    atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering::SeqCst},
    Arc,
};

use parking_lot::ReentrantMutex;

use super::{
    super::{LoadLimits, Tally, WorkerLoad, UNCOUNTED, UNREPORTED},
    DirtyPage, Sizing, NO_SLOT, PAGE_SLOTS,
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
        judging: ReentrantMutex::new(()),
    })
}

fn snapshot_page(page: &DirtyPage, base: usize, slots: &mut Vec<u32>) -> bool {
    let summary = page.summary.load(SeqCst);
    let mut any = false;
    for (word, bits) in page.words.iter().enumerate() {
        let mut mask = bits.load(SeqCst);
        if mask != 0 {
            any = true;
            assert_ne!(
                summary & (1_u64 << word),
                0,
                "non-zero dirty word {word} at base {base} must have its summary bit set"
            );
        }
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            slots.push(u32::try_from(base + (word << 6) + bit).expect("slot fits u32"));
            mask &= mask - 1;
        }
    }
    any
}

fn overflow_pages(sizing: &Sizing) -> Vec<Arc<DirtyPage>> {
    sizing
        .dirty
        .overflow
        .load()
        .as_deref()
        .map_or_else(Vec::new, |o| o.pages.to_vec())
}

fn assert_bit_marked(page: &DirtyPage, offset: usize, what: &str) {
    let word = offset >> 6;
    let bit = 1_u64 << (offset & 63);
    let word_bit = 1_u64 << word;
    assert_ne!(
        page.words[word].load(SeqCst) & bit,
        0,
        "{what} must have its word bit set"
    );
    assert_ne!(
        page.summary.load(SeqCst) & word_bit,
        0,
        "{what} must have its summary bit set"
    );
}

fn snapshot_overflow(sizing: &Sizing, slots: &mut Vec<u32>) -> bool {
    let overflow = sizing.dirty.overflow.load();
    let mut any = false;
    if let Some(o) = overflow.as_deref() {
        for (i, page) in o.pages.iter().enumerate() {
            if snapshot_page(page, (i + 1) * PAGE_SLOTS, slots) {
                any = true;
                let group_idx = i / PAGE_SLOTS;
                assert_bit_marked(
                    &o.groups[group_idx],
                    i % PAGE_SLOTS,
                    "non-empty overflow page in group bitmap",
                );
                assert_bit_marked(
                    &o.root,
                    group_idx,
                    "non-empty overflow group in root bitmap",
                );
            }
        }
    }
    if any {
        assert!(
            sizing.dirty.overflowed.load(SeqCst),
            "non-empty overflow page must have overflowed flag set"
        );
    }
    any
}

fn snapshot_dirty(sizing: &Sizing) -> Vec<u32> {
    let mut slots = Vec::new();
    snapshot_page(&sizing.dirty.inline, 0, &mut slots);
    snapshot_overflow(sizing, &mut slots);
    slots.sort_unstable();
    slots
}

pub(crate) fn dirty_slots(limits: &LoadLimits, pool: usize) -> Vec<u32> {
    let sizing = limits.sizing(pool).expect("sized pool");
    snapshot_dirty(sizing)
}

pub(crate) fn overflow_slots(limits: &LoadLimits, pool: usize) -> Vec<u32> {
    let sizing = limits.sizing(pool).expect("sized pool");
    let mut slots = Vec::new();
    snapshot_overflow(sizing, &mut slots);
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

pub(crate) fn while_members_locked<T>(
    limits: &LoadLimits,
    pool: usize,
    f: impl FnOnce() -> T,
) -> T {
    let _g = limits.sizing(pool).expect("sized pool").inner.lock();
    f()
}

pub(crate) fn refresh_slot(limits: &LoadLimits, pool: usize, slot: u32) {
    let sizing = limits.sizing(pool).expect("sized pool");
    let load = sizing
        .inner
        .lock()
        .members
        .get(slot as usize)
        .and_then(Option::as_ref)
        .map(|(load, _)| Arc::clone(load));
    if let Some(load) = load {
        sizing.refresh_slot(slot, &load);
    }
}

#[test]
fn register_recycles_freed_slots_and_guards_double_and_stale_unregister() {
    let sizing = Sizing::new();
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
    sizing.refresh_slot(NO_SLOT, &c);
    sizing.unregister(NO_SLOT, &c);
    assert_eq!(snapshot_dirty(&sizing), vec![0]);

    sizing.unregister(sc, &c);
    sizing.unregister(sb, &b);
    assert_eq!(Arc::strong_count(&b), 1);
    assert_eq!(Arc::strong_count(&c), 1);
    assert!(sizing.inner.lock().members.iter().all(Option::is_none));
}

#[test]
fn dirty_bitmask_splits_inline_and_overflow_pages_and_clears_individually() {
    let sizing = Sizing::new();
    let total = 8200_usize;
    let loads: Vec<_> = (0..total).map(|i| stub_load(i as u64)).collect();
    for (i, load) in loads.iter().enumerate().take(4105) {
        assert_eq!(
            sizing.register(load, i % 2 == 1),
            u32::try_from(i).expect("slot fits u32")
        );
    }
    assert_eq!(
        overflow_pages(&sizing).len(),
        1,
        "registration past 4096 pre-allocates the first overflow page"
    );

    for slot in [0_u32, 63, 64, 4095, 64] {
        sizing.mark_dirty(slot);
    }
    assert!(!sizing.dirty.overflowed.load(SeqCst));
    assert_eq!(snapshot_dirty(&sizing), vec![0, 63, 64, 4095]);

    for slot in [4096_u32, 4100, 4104, 4096] {
        sizing.mark_dirty(slot);
    }
    assert!(sizing.dirty.overflowed.load(SeqCst));
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 63, 64, 4095, 4096, 4100, 4104]
    );

    for (i, load) in loads.iter().enumerate().skip(4105) {
        assert_eq!(
            sizing.register(load, i % 2 == 1),
            u32::try_from(i).expect("slot fits u32")
        );
    }
    assert_eq!(
        overflow_pages(&sizing).len(),
        2,
        "registration past 8192 pre-allocates the second overflow page"
    );
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 63, 64, 4095, 4096, 4100, 4104],
        "growing overflow page slice preserves dirty bits on existing pages"
    );

    for slot in [8192_u32, 8199] {
        sizing.mark_dirty(slot);
    }
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 63, 64, 4095, 4096, 4100, 4104, 8192, 8199]
    );

    sizing.refresh_slot(63, &loads[63]);
    sizing.refresh_slot(4100, &loads[4100]);
    sizing.refresh_slot(8192, &loads[8192]);
    assert_eq!(snapshot_dirty(&sizing), vec![0, 64, 4095, 4096, 4104, 8199]);

    let mut drained = Vec::new();
    sizing.dirty.drain(|slot| drained.push(slot));
    drained.sort_unstable();
    assert_eq!(drained, vec![0, 64, 4095, 4096, 4104, 8199]);
    assert!(snapshot_dirty(&sizing).is_empty());
    assert_eq!(sizing.dirty.inline.summary.load(SeqCst), 0);
    assert!(!sizing.dirty.overflowed.load(SeqCst));

    sizing.mark_dirty(4102);
    sizing.unregister(4102, &loads[4102]);
    assert!(snapshot_dirty(&sizing).is_empty());
    assert_eq!(sizing.register(&loads[4102], false), 4102);
}

#[test]
fn odd_restating_preserves_dirty_bit_and_requests_rejudge() {
    let sizing = Sizing::new();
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

    {
        let _inner = sizing.inner.lock();
        sizing.refresh_slot(s0, &inline);
        sizing.refresh_slot(overflow_slot, &overflow_loads[4096]);
    }
    assert!(inline.rejudge.load(SeqCst));
    assert!(overflow_loads[4096].rejudge.load(SeqCst));
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 4097],
        "odd restating must re-mark both inline and overflow slots dirty without locking inner"
    );

    inline.restating.store(2, SeqCst);
    overflow_loads[4096].restating.store(4, SeqCst);
    {
        let _inner = sizing.inner.lock();
        sizing.refresh_slot(s0, &inline);
        sizing.refresh_slot(overflow_slot, &overflow_loads[4096]);
    }
    assert!(
        snapshot_dirty(&sizing).is_empty(),
        "even restating must clear dirty bits"
    );
}

#[test]
fn sparse_overflow_drain_visits_only_dirty_pages_after_growth() {
    let sizing = Sizing::new();
    let overflow_count = 16_usize;
    let total = (overflow_count + 1) * PAGE_SLOTS;
    let target_page = 11_usize;
    let target = (target_page + 1) * PAGE_SLOTS + 7;
    let target_u32 = u32::try_from(target).expect("slot fits u32");
    let loads: Vec<_> = (0..total).map(|i| stub_load(i as u64)).collect();
    for (i, load) in loads.iter().enumerate() {
        assert_eq!(
            sizing.register(load, false),
            u32::try_from(i).expect("slot fits u32")
        );
    }
    for (i, load) in loads.iter().enumerate() {
        if i != 0 && i != target {
            sizing.unregister(u32::try_from(i).expect("slot fits u32"), load);
        }
    }

    let pages = overflow_pages(&sizing);
    assert_eq!(pages.len(), overflow_count);
    assert!(snapshot_dirty(&sizing).is_empty());

    for (i, page) in pages.iter().enumerate() {
        if i != target_page {
            page.summary.store(1, SeqCst);
        }
    }
    sizing.mark_dirty(target_u32);
    let mut drained = Vec::new();
    sizing.dirty.drain(|slot| drained.push(slot));
    assert_eq!(drained, vec![target]);
    assert_eq!(pages[target_page].summary.load(SeqCst), 0);
    assert!(!sizing.dirty.overflowed.load(SeqCst));
    for (i, page) in pages.iter().enumerate() {
        if i != target_page {
            assert_eq!(
                page.summary.load(SeqCst),
                1,
                "clean overflow page {i} must not be visited by sparse drain"
            );
        }
    }

    loads[target].restating.store(1, SeqCst);
    sizing.mark_dirty(target_u32);
    {
        let _members = sizing.members();
    }
    assert!(loads[target].rejudge.load(SeqCst));
    for (i, page) in pages.iter().enumerate() {
        if i != target_page {
            assert_eq!(
                page.summary.load(SeqCst),
                1,
                "clean overflow page {i} must not be visited by members() sparse drain"
            );
            page.summary.store(0, SeqCst);
        }
    }
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![target_u32],
        "odd restating re-mark must preserve overflow hierarchy"
    );

    loads[target].restating.store(2, SeqCst);
    {
        let _members = sizing.members();
    }
    assert!(snapshot_dirty(&sizing).is_empty());
}

#[test]
fn sparse_overflow_drain_skips_clean_groups_across_group_boundary() {
    let sizing = Sizing::new();
    let slot_g0 = u32::try_from(PAGE_SLOTS + 3).expect("slot fits u32");
    sizing.dirty.ensure_slot(slot_g0);
    sizing.mark_dirty(slot_g0);

    let grow_to = u32::try_from((PAGE_SLOTS + 2) * PAGE_SLOTS).expect("slot fits u32");
    sizing.dirty.ensure_slot(grow_to);
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![slot_g0],
        "growing across group boundary must preserve existing dirty bits"
    );
    let mut initial = Vec::new();
    sizing.dirty.drain(|slot| initial.push(slot));
    assert_eq!(initial, vec![slot_g0 as usize]);

    let overflow = sizing.dirty.overflow.load();
    let o = overflow.as_deref().expect("overflow allocated");
    assert_eq!(o.groups.len(), 2);
    assert_eq!(o.pages.len(), PAGE_SLOTS + 2);

    o.groups[0].summary.store(1, SeqCst);
    o.pages[0].summary.store(1, SeqCst);
    o.pages[PAGE_SLOTS + 1].summary.store(1, SeqCst);

    let slot_g1 = (PAGE_SLOTS + 1) * PAGE_SLOTS + 5;
    let slot_g1_u32 = u32::try_from(slot_g1).expect("slot fits u32");
    sizing.mark_dirty(slot_g1_u32);
    assert_eq!(snapshot_dirty(&sizing), vec![slot_g1_u32]);

    let mut drained = Vec::new();
    sizing.dirty.drain(|slot| drained.push(slot));
    assert_eq!(drained, vec![slot_g1]);
    assert_eq!(
        o.groups[0].summary.load(SeqCst),
        1,
        "clean group 0 must not be visited"
    );
    assert_eq!(
        o.pages[0].summary.load(SeqCst),
        1,
        "clean page in group 0 must not be visited"
    );
    assert_eq!(
        o.pages[PAGE_SLOTS + 1].summary.load(SeqCst),
        1,
        "clean sibling page in group 1 must not be visited"
    );
    assert_eq!(o.root.summary.load(SeqCst), 0);
    assert_eq!(o.groups[1].summary.load(SeqCst), 0);
    assert_eq!(o.pages[PAGE_SLOTS].summary.load(SeqCst), 0);
    assert!(!sizing.dirty.overflowed.load(SeqCst));

    o.groups[0].summary.store(0, SeqCst);
    o.pages[0].summary.store(0, SeqCst);
    o.pages[PAGE_SLOTS + 1].summary.store(0, SeqCst);
    assert!(snapshot_dirty(&sizing).is_empty());
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "has no dirty page; register must allocate it")]
fn mark_missing_overflow_page_triggers_debug_assert() {
    let sizing = Sizing::new();
    sizing.mark_dirty(u32::try_from(PAGE_SLOTS).expect("page size fits u32"));
}

#[test]
fn concurrent_mark_on_already_dirty_slot_synchronizes_release_store_with_drain() {
    use std::{
        hint::spin_loop,
        sync::atomic::Ordering::{Acquire, Relaxed, Release},
        thread,
        time::{Duration, Instant},
    };

    use super::Dirty;

    #[repr(align(64))]
    struct Aligned(AtomicU64);

    struct State {
        room: Aligned,
        dirty: Dirty,
        dirty_gen: Aligned,
        clean_gen: Aligned,
        cached: Aligned,
        round: Aligned,
        acked: Aligned,
        done: AtomicBool,
    }

    let state = Arc::new(State {
        room: Aligned(AtomicU64::new(0)),
        dirty: Dirty::new(),
        dirty_gen: Aligned(AtomicU64::new(0)),
        clean_gen: Aligned(AtomicU64::new(0)),
        cached: Aligned(AtomicU64::new(0)),
        round: Aligned(AtomicU64::new(0)),
        acked: Aligned(AtomicU64::new(0)),
        done: AtomicBool::new(false),
    });

    let reconcile = |st: &State| -> bool {
        let want = st.dirty_gen.0.load(SeqCst);
        if st.clean_gen.0.load(SeqCst) >= want {
            return false;
        }
        let target = st.dirty_gen.0.load(SeqCst);
        st.dirty.drain(|_| {
            st.cached.0.store(st.room.0.load(Acquire), Relaxed);
        });
        st.clean_gen.0.store(target, SeqCst);
        true
    };

    const MAX_SPINS: u32 = 64;
    const MAX_YIELDS: u32 = 512;
    const WAIT_TIMEOUT: Duration = Duration::from_secs(10);

    let reader_st = Arc::clone(&state);
    let reader = thread::spawn(move || {
        let mut last = 0_u64;
        let mut idle = 0_u32;
        let mut wait_start = Instant::now();
        while !reader_st.done.load(Acquire) {
            let drained = reconcile(&reader_st);
            let r = reader_st.round.0.load(Acquire);
            if r != last {
                reconcile(&reader_st);
                let got = reader_st.cached.0.load(Relaxed);
                let want = r * 2;
                if got != want {
                    reader_st.done.store(true, Release);
                    reader_st.acked.0.store(u64::MAX, Release);
                    assert_eq!(
                        got, want,
                        "lost concurrent room update on already-dirty slot in round {r}"
                    );
                }
                last = r;
                idle = 0;
                reader_st.acked.0.store(r, Release);
            } else if drained {
                idle = 0;
            } else {
                if idle == 0 {
                    wait_start = Instant::now();
                }
                if idle < MAX_SPINS {
                    spin_loop();
                } else if idle < MAX_YIELDS {
                    thread::yield_now();
                } else {
                    assert!(
                        wait_start.elapsed() < WAIT_TIMEOUT,
                        "reader timed out waiting for writer after round {last}"
                    );
                    thread::park_timeout(Duration::from_millis(1));
                }
                idle = idle.saturating_add(1);
            }
        }
    });

    for r in 1..=100_000_u64 {
        if state.done.load(Acquire) {
            break;
        }
        // First update leaves slot 0 dirty; second update races with reader draining slot 0.
        state.room.0.store(r * 2 - 1, Release);
        state.dirty.mark(0);
        state.dirty_gen.0.fetch_add(1, SeqCst);

        for _ in 0..(r & 31) {
            spin_loop();
        }
        state.room.0.store(r * 2, Release);
        state.dirty.mark(0);
        state.dirty_gen.0.fetch_add(1, SeqCst);

        state.round.0.store(r, Release);
        let mut spins = 0_u32;
        let wait_start = Instant::now();
        while state.acked.0.load(Acquire) < r {
            if spins < MAX_SPINS {
                spin_loop();
            } else if spins < MAX_YIELDS {
                thread::yield_now();
            } else {
                assert!(
                    wait_start.elapsed() < WAIT_TIMEOUT,
                    "writer timed out waiting for reader ack on round {r}"
                );
                thread::park_timeout(Duration::from_millis(1));
            }
            spins = spins.saturating_add(1);
        }
    }
    state.done.store(true, Release);
    reader.join().expect("reader thread");
}
