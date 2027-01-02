//! Dense recycled-slot member list and lock-free paged dirty bitmask for sized queue admissions.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc,
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};

use super::{BandEntries, LoadLimits, WorkerLoad};

pub(super) const NO_SLOT: u32 = u32::MAX;
const PAGE_SLOTS: usize = 4096;
const LEVELS: usize = BandEntries::LEVELS;
pub(super) type SlotLoads = [f64; LEVELS];

#[derive(Debug)]
struct DirtyPage {
    summary: AtomicU64,
    words: [AtomicU64; 64],
}

impl DirtyPage {
    fn new() -> Self {
        Self {
            summary: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
    #[inline(always)]
    fn mark(&self, offset: usize) {
        let (word, bit, word_bit) = (offset >> 6, 1_u64 << (offset & 63), 1_u64 << (offset >> 6));
        // Publish word bit before summary; drain swaps summary before words.
        if self.words[word].load(SeqCst) & bit == 0 {
            self.words[word].fetch_or(bit, SeqCst);
        }
        if self.summary.load(SeqCst) & word_bit == 0 {
            self.summary.fetch_or(word_bit, SeqCst);
        }
    }
    fn clear(&self, offset: usize) {
        self.words[offset >> 6].fetch_and(!(1_u64 << (offset & 63)), SeqCst);
    }
    fn drain(&self, base: usize, visit: &mut impl FnMut(usize)) {
        if self.summary.load(SeqCst) != 0 {
            let mut summary = self.summary.swap(0, SeqCst);
            while summary != 0 {
                let word = summary.trailing_zeros() as usize;
                summary &= summary - 1;
                let mut bits = self.words[word].swap(0, SeqCst);
                while bits != 0 {
                    visit(base + (word << 6) + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
        }
    }
}

#[derive(Debug)]
struct Overflow {
    root: Arc<DirtyPage>,
    groups: Box<[Arc<DirtyPage>]>,
    pages: Box<[Arc<DirtyPage>]>,
}

#[derive(Debug)]
struct Dirty {
    inline: DirtyPage,
    overflowed: AtomicBool,
    overflow: ArcSwapOption<Overflow>,
}

impl Dirty {
    fn new() -> Self {
        Self {
            inline: DirtyPage::new(),
            overflowed: AtomicBool::new(false),
            overflow: ArcSwapOption::empty(),
        }
    }
    fn ensure_slot(&self, slot: u32) {
        let idx = slot as usize;
        if idx < PAGE_SLOTS || slot == NO_SLOT {
            return;
        }
        let need_pages = idx / PAGE_SLOTS;
        let cur = self.overflow.load();
        if cur.as_deref().is_some_and(|o| o.pages.len() >= need_pages) {
            return;
        }
        let need_groups = need_pages.div_ceil(PAGE_SLOTS);
        let root = cur
            .as_deref()
            .map_or_else(|| Arc::new(DirtyPage::new()), |o| Arc::clone(&o.root));
        let mut groups = Vec::with_capacity(need_groups);
        let mut pages = Vec::with_capacity(need_pages);
        if let Some(existing) = cur.as_deref() {
            groups.extend(existing.groups.iter().cloned());
            pages.extend(existing.pages.iter().cloned());
        }
        groups.resize_with(need_groups, || Arc::new(DirtyPage::new()));
        pages.resize_with(need_pages, || Arc::new(DirtyPage::new()));
        self.overflow.store(Some(Arc::new(Overflow {
            root,
            groups: groups.into_boxed_slice(),
            pages: pages.into_boxed_slice(),
        })));
    }
    #[inline(always)]
    fn mark(&self, slot: u32) {
        let idx = slot as usize;
        if idx < PAGE_SLOTS {
            self.inline.mark(idx);
        } else {
            self.mark_overflow(slot);
        }
    }
    #[cold]
    fn mark_overflow(&self, slot: u32) {
        if slot == NO_SLOT {
            return;
        }
        let idx = slot as usize;
        let page_idx = (idx / PAGE_SLOTS) - 1;
        let group_idx = page_idx / PAGE_SLOTS;
        let overflow = self.overflow.load();
        let page = overflow
            .as_deref()
            .and_then(|o| Some((o, o.pages.get(page_idx)?, o.groups.get(group_idx)?)));
        debug_assert!(
            page.is_some(),
            "slot {slot} has no dirty page; register must allocate it"
        );
        if let Some((o, page, group)) = page {
            // Publish page -> group -> root -> overflowed; drain swaps in reverse order.
            page.mark(idx % PAGE_SLOTS);
            group.mark(page_idx % PAGE_SLOTS);
            o.root.mark(group_idx);
            if !self.overflowed.load(SeqCst) {
                self.overflowed.store(true, SeqCst);
            }
        }
    }
    fn clear(&self, slot: u32) {
        let idx = slot as usize;
        if idx < PAGE_SLOTS {
            self.inline.clear(idx);
        } else if slot != NO_SLOT {
            let page_idx = (idx / PAGE_SLOTS) - 1;
            let overflow = self.overflow.load();
            if let Some(page) = overflow.as_deref().and_then(|o| o.pages.get(page_idx)) {
                page.clear(idx % PAGE_SLOTS);
            }
        }
    }
    #[inline(always)]
    fn has_dirty(&self) -> bool {
        self.inline.summary.load(SeqCst) != 0 || self.overflowed.load(SeqCst)
    }
    fn drain(&self, mut visit: impl FnMut(usize)) {
        self.inline.drain(0, &mut visit);
        if self.overflowed.load(SeqCst) && self.overflowed.swap(false, SeqCst) {
            let overflow = self.overflow.load();
            if let Some(o) = overflow.as_deref() {
                o.root.drain(0, &mut |group_idx| {
                    if let Some(group) = o.groups.get(group_idx) {
                        group.drain(group_idx * PAGE_SLOTS, &mut |page_idx| {
                            if let Some(page) = o.pages.get(page_idx) {
                                page.drain((page_idx + 1) * PAGE_SLOTS, &mut visit);
                            }
                        });
                    }
                });
            }
        }
    }
}

#[derive(Debug, Default)]
struct MinTree(Vec<f64>);

impl MinTree {
    fn ensure(&mut self, slot: usize) {
        let old = self.0.len() >> 1;
        if slot >= old {
            let cap = (slot + 1).next_power_of_two();
            let mut nodes = vec![f64::INFINITY; cap * 2];
            nodes[cap..cap + old].copy_from_slice(&self.0[old..old * 2]);
            for i in (1..cap).rev() {
                nodes[i] = nodes[i << 1].min(nodes[(i << 1) | 1]);
            }
            self.0 = nodes;
        }
    }
    fn set(&mut self, slot: usize, val: f64) -> Option<f64> {
        let mut i = (self.0.len() >> 1) + slot;
        if i >= self.0.len() || self.0[i].to_bits() == val.to_bits() {
            return None;
        }
        let prev = self.0[1];
        self.0[i] = val;
        while i > 1 {
            i >>= 1;
            let next = self.0[i << 1].min(self.0[(i << 1) | 1]);
            if self.0[i].to_bits() == next.to_bits() {
                break;
            }
            self.0[i] = next;
        }
        (self.0[1].to_bits() != prev.to_bits()).then_some(self.0[1])
    }
}

#[derive(Debug, Default)]
struct Inner {
    members: Vec<Option<(Arc<WorkerLoad>, bool)>>,
    free: Vec<u32>,
    trees: [MinTree; LEVELS],
}

pub(super) struct Members<'a> {
    guard: MutexGuard<'a, Inner>,
}

impl Members<'_> {
    pub(super) fn iter(&self) -> impl Iterator<Item = &Arc<WorkerLoad>> {
        self.guard.members.iter().flatten().map(|(load, _)| load)
    }
}

struct SyncGuard<'a>(&'a AtomicBool);
impl Drop for SyncGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, SeqCst);
    }
}

/// Dense recycled-slot member list with a lock-free paged dirty bitmask.
/// Exact sized pools also maintain per-level `MinTree` and lock-free `min_load` summaries.
#[derive(Debug)]
pub(super) struct Sizing {
    dirty: Dirty,
    levels: usize,
    syncing: AtomicBool,
    min_load: [AtomicU64; LEVELS],
    #[cfg(test)]
    evals: AtomicU64,
    inner: Mutex<Inner>,
}

impl Sizing {
    #[cfg(test)]
    pub(super) fn new() -> Box<Self> {
        Self::with_summary(0)
    }
    pub(super) fn with_summary(levels: usize) -> Box<Self> {
        Box::new(Self {
            dirty: Dirty::new(),
            levels: levels.min(LEVELS),
            syncing: AtomicBool::new(false),
            min_load: std::array::from_fn(|_| AtomicU64::new(f64::INFINITY.to_bits())),
            #[cfg(test)]
            evals: AtomicU64::new(0),
            inner: Mutex::new(Inner::default()),
        })
    }
    pub(super) fn register(&self, load: &Arc<WorkerLoad>, unobservable: bool) -> u32 {
        let mut g = self.inner.lock();
        let entry = Some((Arc::clone(load), unobservable));
        if let Some(slot) = g.free.pop() {
            g.members[slot as usize] = entry;
            return slot;
        }
        let slot = u32::try_from(g.members.len()).unwrap_or(NO_SLOT);
        if slot != NO_SLOT {
            self.dirty.ensure_slot(slot);
            for t in &mut g.trees[..self.levels] {
                t.ensure(slot as usize);
            }
            g.members.push(entry);
        }
        slot
    }
    pub(super) fn unregister(&self, slot: u32, load: &Arc<WorkerLoad>) {
        let (mut g, idx) = (self.inner.lock(), slot as usize);
        let eq = |(cur, _): &(Arc<WorkerLoad>, bool)| Arc::ptr_eq(cur, load);
        if g.members.get(idx).and_then(Option::as_ref).is_some_and(eq) {
            let _sync = self.begin_sync();
            g.members[idx] = None;
            self.dirty.clear(slot);
            self.write_slot(&mut g.trees, slot, Some([f64::INFINITY; LEVELS]));
            g.free.push(slot);
        }
    }
    /// Callers must mark after writing load or mark state so [`Self::drain_dirty`] observes it.
    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        self.dirty.mark(slot);
    }
    fn begin_sync(&self) -> SyncGuard<'_> {
        self.syncing.store(true, SeqCst);
        SyncGuard(&self.syncing)
    }
    pub(super) fn refresh_slot(&self, slot: u32, load: &WorkerLoad) {
        if slot != NO_SLOT {
            self.dirty.clear(slot);
            self.refresh_load(slot, load);
        }
    }
    pub(super) fn refresh_slot_in(&self, slot: u32, load: &WorkerLoad, at: (&LoadLimits, usize)) {
        if slot == NO_SLOT || self.levels == 0 {
            return self.refresh_slot(slot, load);
        }
        let (mut g, _sync) = (self.inner.lock(), self.begin_sync());
        self.dirty.clear(slot);
        let cur = g.members.get(slot as usize).and_then(Option::as_ref);
        if cur.is_some_and(|(c, _)| std::ptr::eq(Arc::as_ptr(c), load)) {
            self.write_slot(&mut g.trees, slot, at.0.eval_exact_slot(at.1, load));
        }
    }
    fn refresh_load(&self, slot: u32, load: &WorkerLoad) {
        let turn = load.restating.load(SeqCst);
        if turn & 1 != 0 && load.leave_to_restate(turn) {
            self.dirty.mark(slot);
        }
    }
    fn write_slot(&self, trees: &mut [MinTree; LEVELS], slot: u32, loads: Option<SlotLoads>) {
        let loads = loads.unwrap_or_else(|| {
            self.dirty.mark(slot);
            [f64::INFINITY; LEVELS]
        });
        for (lvl, (&val, tree)) in loads.iter().zip(trees).take(self.levels).enumerate() {
            if let Some(min) = tree.set(slot as usize, val) {
                self.min_load[lvl].store(min.to_bits(), SeqCst);
            }
        }
    }
    fn drain_dirty(&self, g: &mut Inner, at: Option<(&LoadLimits, usize)>) {
        if self.levels > 0 && at.is_none() {
            debug_assert!(at.is_some(), "an exact summary drains only with its limits");
            return;
        }
        let _sync = self.begin_sync();
        let Inner { members, trees, .. } = g;
        self.dirty.drain(|slot| {
            if let Some((load, _)) = members.get(slot).and_then(Option::as_ref) {
                let s = u32::try_from(slot).unwrap_or(NO_SLOT);
                if let Some((limits, pool)) = at.filter(|_| self.levels > 0) {
                    #[cfg(test)]
                    self.evals.fetch_add(1, SeqCst);
                    self.write_slot(trees, s, limits.eval_exact_slot(pool, load));
                } else {
                    self.refresh_load(s, load);
                }
            }
        });
    }
    pub(super) fn try_min_load(&self, level: usize) -> Option<f64> {
        // Dekker order with `drain_dirty`: check `dirty` before `syncing` before `min_load`.
        if self.dirty.has_dirty() || self.syncing.load(SeqCst) {
            return None;
        }
        Some(f64::from_bits(self.min_load[level].load(SeqCst)))
    }
    pub(super) fn min_load(&self, level: usize, limits: &LoadLimits, pool: usize) -> f64 {
        self.try_min_load(level).unwrap_or_else(|| {
            self.drain_dirty(&mut self.inner.lock(), Some((limits, pool)));
            #[cfg(test)]
            tests::run_at_drain_dirty();
            f64::from_bits(self.min_load[level].load(SeqCst))
        })
    }
    pub(super) fn members(&self, at: Option<(&LoadLimits, usize)>) -> Members<'_> {
        #[cfg(test)]
        tests::scanned(self);
        let mut guard = self.inner.lock();
        self.drain_dirty(&mut guard, at);
        Members { guard }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/sizing/tests.rs"]
pub(crate) mod tests;
