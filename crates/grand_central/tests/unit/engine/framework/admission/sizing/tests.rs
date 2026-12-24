use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering::SeqCst},
        Arc,
    },
};

use parking_lot::ReentrantMutex;

use super::{
    super::{
        booked::{FirstPass, Measure},
        has_room, reaches, Counts, Hold, LoadLimitRule, LoadLimits, Part, Tally, WorkerLoad,
        UNCOUNTED, UNREPORTED,
    },
    DirtyPage, Sizing, NO_SLOT, PAGE_SLOTS,
};
use crate::engine::view::WorkerId;

thread_local! {
    static PROBES: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn record_probe() {
    PROBES.with(|p| p.set(p.get() + 1));
}

pub(crate) fn reset_probes() {
    PROBES.with(|p| p.set(0));
}

pub(crate) fn probes() -> usize {
    PROBES.with(Cell::get)
}

fn stub_sizing() -> Box<Sizing> {
    Sizing::of(&Hold::NONE, 0, &[])
}

fn stub_limits() -> Arc<LoadLimits> {
    let counts = Arc::new(Counts::default());
    let owes = Arc::new((AtomicBool::new(false), AtomicI32::new(0)));
    let first = FirstPass::default();
    let rules: Arc<[LoadLimitRule]> = Arc::from([]);
    Arc::new_cyclic(|own| {
        LoadLimits::new(
            "stub",
            (0, 0),
            &rules,
            Hold::NONE,
            (&counts, &owes, &first),
            ("m", own),
        )
    })
}

pub(crate) fn linear_oracle_measure(limits: &LoadLimits, level: usize) -> Measure {
    if limits.waiting_for_count() || limits.closed() & super::super::crossed_for(level) != 0 {
        return Measure::FULL;
    }
    let enforced = limits.enforced_queue_pools();
    let measures = limits
        .rules
        .iter()
        .enumerate()
        .filter(|(_, rule)| {
            enforced & (1 << rule.pool) != 0
                && !limits.counts_nothing(rule)
                && (rule.reads_sends() || rule.reads_request())
        })
        .filter_map(|(at, rule)| {
            let sizing = limits.pools.get(rule.pool)?.sizing.as_ref()?;
            let g = sizing.inner.lock();
            let mut whole = f64::INFINITY;
            let mut best: Option<(f64, f64, f64, f64)> = None;
            let mut keep = |s: f64, q: f64, m: f64| {
                let t = s.min(q);
                best = Some(best.map_or((s, q, t, m), |(a, b, most, at)| {
                    let (most, at) = if t > most { (t, m) } else { (most, at) };
                    (a.max(s), b.max(q), most, at)
                }));
            };
            for (member, _) in g.members.iter().flatten() {
                if !has_room(member.over.load(SeqCst) & limits.queue_rules, level) {
                    continue;
                }
                let turn = member.restating.load(SeqCst);
                let stated = member.stated.get(at)?;
                let (held, cap) = stated.read();
                if cap.is_infinite() {
                    return None;
                }
                let mark = limits.hold.entries.ceiling_of(level, cap);
                let req = if rule.reads_request() {
                    stated.room(level)
                } else {
                    f64::INFINITY
                };
                if !rule.reads_sends() {
                    if req == f64::INFINITY {
                        return None;
                    }
                    whole = whole.min(cap);
                    keep(f64::INFINITY, req, mark);
                    continue;
                }
                let ((used, _), added) = rule.live(member, turn, held, stated);
                let load = used + added;
                let room = if reaches(load, mark, 0.0) {
                    (mark - load).min(0.0)
                } else {
                    mark - load
                };
                whole = whole.min(cap);
                keep(room, req, mark);
            }
            let (room, request_room, most, mark) = best?;
            Some((
                most / mark,
                Measure {
                    room,
                    request_room,
                    whole,
                    request: rule.terms.sent_requests + rule.terms.in_flight,
                    token: rule.terms.sent_tokens,
                    uncached: rule.uncached,
                    request_terms: rule.request_terms,
                    pool: 1 << rule.pool,
                },
            ))
        });
    measures
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(Measure::NONE, |(_, measure)| measure)
}

pub(crate) fn linear_oracle_taken_on(
    limits: &LoadLimits,
    pool: usize,
    asked: (usize, Part),
    rejudge: bool,
) -> bool {
    let Some(sizing) = limits
        .pools
        .get(pool)
        .and_then(|room| room.sizing.as_deref())
    else {
        return true;
    };
    let g = sizing.inner.lock();
    g.members
        .iter()
        .flatten()
        .any(|(member, _)| limits.takes(member, pool, asked, rejudge))
}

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

pub(crate) fn refresh_slot(limits: &LoadLimits, pool: usize, slot: u32) {
    limits
        .sizing(pool)
        .expect("sized pool")
        .refresh_slot(limits, slot);
}

pub(crate) fn root_room(limits: &LoadLimits, pool: usize, tree: usize) -> f64 {
    let g = limits.sizing(pool).expect("sized pool").inner.lock();
    g.trees
        .get(tree)
        .and_then(|t| t.nodes.get(1))
        .map_or(f64::NEG_INFINITY, |n| n.room)
}

#[test]
fn register_recycles_freed_slots_and_guards_double_and_stale_unregister() {
    let lim = stub_limits();
    let sizing = stub_sizing();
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
    sizing.refresh_slot(&lim, NO_SLOT);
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
    let lim = stub_limits();
    let sizing = stub_sizing();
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

    sizing.refresh_slot(&lim, 63);
    sizing.refresh_slot(&lim, 4100);
    sizing.refresh_slot(&lim, 8192);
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
    let lim = stub_limits();
    let sizing = stub_sizing();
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

    sizing.refresh_slot(&lim, s0);
    sizing.refresh_slot(&lim, overflow_slot);
    assert!(inline.rejudge.load(SeqCst));
    assert!(overflow_loads[4096].rejudge.load(SeqCst));
    assert_eq!(
        snapshot_dirty(&sizing),
        vec![0, 4097],
        "odd restating must re-mark both inline and overflow slots dirty"
    );

    inline.restating.store(2, SeqCst);
    overflow_loads[4096].restating.store(4, SeqCst);
    sizing.refresh_slot(&lim, s0);
    sizing.refresh_slot(&lim, overflow_slot);
    assert!(
        snapshot_dirty(&sizing).is_empty(),
        "even restating must clear dirty bits"
    );
}

#[test]
fn sparse_overflow_drain_visits_only_dirty_pages_after_growth() {
    let lim = stub_limits();
    let sizing = stub_sizing();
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
        let mut g = sizing.inner.lock();
        sizing.dirty.drain(|s| {
            let _ = sizing.refresh(&lim, &mut g, s);
        });
    }
    assert!(loads[target].rejudge.load(SeqCst));
    for (i, page) in pages.iter().enumerate() {
        if i != target_page {
            assert_eq!(
                page.summary.load(SeqCst),
                1,
                "clean overflow page {i} must not be visited by drain_dirty sparse drain"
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
        let mut g = sizing.inner.lock();
        sizing.dirty.drain(|s| {
            let _ = sizing.refresh(&lim, &mut g, s);
        });
    }
    assert!(snapshot_dirty(&sizing).is_empty());
}

#[test]
fn sparse_overflow_drain_skips_clean_groups_across_group_boundary() {
    let sizing = stub_sizing();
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
    let sizing = stub_sizing();
    sizing.mark_dirty(u32::try_from(PAGE_SLOTS).expect("page size fits u32"));
}
