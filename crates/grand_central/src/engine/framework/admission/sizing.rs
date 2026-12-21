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
struct Dirty {
    inline: DirtyPage,
    overflowed: AtomicBool,
    overflow: ArcSwapOption<Box<[Arc<DirtyPage>]>>,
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
        let need = idx / PAGE_SLOTS;
        let cur = self.overflow.load();
        if cur.as_deref().is_some_and(|pages| pages.len() >= need) {
            return;
        }
        let mut pages = Vec::with_capacity(need);
        if let Some(existing) = cur.as_deref() {
            pages.extend(existing.iter().cloned());
        }
        pages.resize_with(need, || Arc::new(DirtyPage::new()));
        self.overflow
            .store(Some(Arc::new(pages.into_boxed_slice())));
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
        let overflow = self.overflow.load();
        if let Some(page) = overflow.as_deref().and_then(|pages| pages.get(page_idx)) {
            // Publish page bits before overflowed; drain swaps overflowed before visiting pages.
            page.mark(idx % PAGE_SLOTS);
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
            if let Some(page) = overflow.as_deref().and_then(|pages| pages.get(page_idx)) {
                page.clear(idx % PAGE_SLOTS);
            }
        }
    }
    fn drain(&self, mut visit: impl FnMut(usize)) {
        self.inline.drain(0, &mut visit);
        if self.overflowed.load(SeqCst) && self.overflowed.swap(false, SeqCst) {
            let overflow = self.overflow.load();
            if let Some(pages) = overflow.as_deref() {
                for (i, page) in pages.iter().enumerate() {
                    page.drain((i + 1) * PAGE_SLOTS, &mut visit);
                }
            }
        }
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
        if turn & 1 != 0 {
            // Store rejudge before re-reading restating so the turn's end sees it.
            load.rejudge.store(true, SeqCst);
            if load.restating.load(SeqCst) == turn {
                self.dirty.mark(slot);
            }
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
