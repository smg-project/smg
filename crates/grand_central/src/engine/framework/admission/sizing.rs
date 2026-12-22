//! Dense recycled-slot member list and lock-free paged dirty bitmask for sized queue admissions.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc,
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};

use super::WorkerLoad;

pub(super) const NO_SLOT: u32 = u32::MAX;
const PAGE_SLOTS: usize = 4096;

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
    fn drain_while(&self, base: usize, visit: &mut impl FnMut(usize) -> bool) -> bool {
        if self.summary.load(SeqCst) != 0 {
            let mut summary = self.summary.swap(0, SeqCst);
            while summary != 0 {
                let word = summary.trailing_zeros() as usize;
                summary &= summary - 1;
                let mut bits = self.words[word].swap(0, SeqCst);
                while bits != 0 {
                    if !visit(base + (word << 6) + bits.trailing_zeros() as usize) {
                        self.words[word].fetch_or(bits, SeqCst);
                        self.summary.fetch_or((1_u64 << word) | summary, SeqCst);
                        return true;
                    }
                    bits &= bits - 1;
                }
            }
        }
        false
    }
}

#[derive(Debug)]
struct Overflow {
    root: Arc<DirtyPage>,
    groups: Box<[Arc<DirtyPage>]>,
    pages: Box<[Arc<DirtyPage>]>,
}

#[derive(Debug)]
pub(super) struct Dirty {
    inline: DirtyPage,
    overflowed: AtomicBool,
    overflow: ArcSwapOption<Overflow>,
}

impl Dirty {
    pub(super) fn new() -> Self {
        Self {
            inline: DirtyPage::new(),
            overflowed: AtomicBool::new(false),
            overflow: ArcSwapOption::empty(),
        }
    }
    pub(super) fn ensure_slot(&self, slot: u32) {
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
    pub(super) fn mark(&self, slot: u32) {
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
    pub(super) fn clear(&self, slot: u32) {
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
    pub(super) fn drain(&self, mut visit: impl FnMut(usize)) {
        let _ = self.drain_while(|slot| {
            visit(slot);
            true
        });
    }
    pub(super) fn drain_while(&self, mut visit: impl FnMut(usize) -> bool) -> bool {
        if self.inline.drain_while(0, &mut visit) {
            return true;
        }
        if self.overflowed.load(SeqCst) && self.overflowed.swap(false, SeqCst) {
            let overflow = self.overflow.load();
            let more = overflow.as_deref().is_some_and(|o| {
                o.root.drain_while(0, &mut |g| {
                    o.groups.get(g).is_none_or(|grp| {
                        !grp.drain_while(g * PAGE_SLOTS, &mut |p| {
                            o.pages
                                .get(p)
                                .is_none_or(|pg| !pg.drain_while((p + 1) * PAGE_SLOTS, &mut visit))
                        })
                    })
                })
            });
            if more {
                self.overflowed.store(true, SeqCst);
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Default)]
struct Inner {
    members: Vec<Option<(Arc<WorkerLoad>, bool)>>,
    free: Vec<u32>,
}

pub(super) struct Members<'a> {
    guard: MutexGuard<'a, Inner>,
}

impl Members<'_> {
    pub(super) fn iter(&self) -> impl Iterator<Item = &Arc<WorkerLoad>> {
        self.guard.members.iter().flatten().map(|(load, _)| load)
    }
}

/// Dense recycled-slot member list with a lock-free paged dirty bitmask.
#[derive(Debug)]
pub(super) struct Sizing {
    dirty: Dirty,
    inner: Mutex<Inner>,
}

impl Sizing {
    pub(super) fn new() -> Box<Self> {
        Box::new(Self {
            dirty: Dirty::new(),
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
            g.members.push(entry);
        }
        slot
    }
    pub(super) fn unregister(&self, slot: u32, load: &Arc<WorkerLoad>) {
        let (mut g, idx) = (self.inner.lock(), slot as usize);
        let eq = |(cur, _): &(Arc<WorkerLoad>, bool)| Arc::ptr_eq(cur, load);
        if g.members.get(idx).and_then(Option::as_ref).is_some_and(eq) {
            g.members[idx] = None;
            self.dirty.clear(slot);
            g.free.push(slot);
        }
    }
    /// Callers must mark after writing load or mark state so [`Self::drain_dirty`] observes it.
    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        self.dirty.mark(slot);
    }
    pub(super) fn refresh_slot(&self, slot: u32, load: &WorkerLoad) {
        if slot != NO_SLOT {
            self.dirty.clear(slot);
            self.refresh_load(slot, load);
        }
    }
    fn refresh_load(&self, slot: u32, load: &WorkerLoad) {
        let turn = load.restating.load(SeqCst);
        if turn & 1 != 0 && load.leave_to_restate(turn) {
            self.dirty.mark(slot);
        }
    }
    fn drain_dirty(&self, g: &Inner) {
        self.dirty.drain(|slot| {
            if let Some((load, _)) = g.members.get(slot).and_then(Option::as_ref) {
                self.refresh_load(u32::try_from(slot).unwrap_or(NO_SLOT), load);
            }
        });
    }
    pub(super) fn members(&self) -> Members<'_> {
        let guard = self.inner.lock();
        self.drain_dirty(&guard);
        Members { guard }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/sizing/tests.rs"]
pub(crate) mod tests;
