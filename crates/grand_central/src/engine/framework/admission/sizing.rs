//! Dense recycled-slot member list and lock-free dirty bitmask for sized queue admissions.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    Arc,
};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashSet;

use super::{Hold, LoadLimits, WorkerLoad};

pub(super) const NO_SLOT: u32 = u32::MAX;

#[derive(Debug)]
struct Dirty {
    summary: AtomicU64,
    words: [AtomicU64; 64],
    overflowed: AtomicBool,
    overflow: Mutex<FxHashSet<u32>>,
}

impl Dirty {
    #[inline(always)]
    fn mark(&self, slot: u32) {
        let idx = slot as usize;
        if idx >= 4096 {
            self.mark_overflow(slot);
            return;
        }
        let (word, bit, word_bit) = (idx >> 6, 1_u64 << (idx & 63), 1_u64 << (idx >> 6));
        self.words[word].fetch_or(bit, SeqCst);
        if self.summary.load(SeqCst) & word_bit == 0 {
            self.summary.fetch_or(word_bit, SeqCst);
        }
    }
    #[cold]
    fn mark_overflow(&self, slot: u32) {
        if slot != NO_SLOT {
            self.overflow.lock().insert(slot);
            self.overflowed.store(true, SeqCst);
        }
    }
    fn clear(&self, slot: u32) {
        let idx = slot as usize;
        if idx < 4096 {
            self.words[idx >> 6].fetch_and(!(1_u64 << (idx & 63)), SeqCst);
        } else if slot != NO_SLOT {
            self.overflow.lock().remove(&slot);
        }
    }
    fn drain(&self, mut visit: impl FnMut(usize)) {
        if self.summary.load(SeqCst) != 0 {
            let mut summary = self.summary.swap(0, SeqCst);
            while summary != 0 {
                let word = summary.trailing_zeros() as usize;
                summary &= summary - 1;
                let mut bits = self.words[word].swap(0, SeqCst);
                while bits != 0 {
                    visit((word << 6) + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
        }
        if self.overflowed.load(SeqCst) && self.overflowed.swap(false, SeqCst) {
            let slots: Vec<u32> = self.overflow.lock().drain().collect();
            slots.into_iter().for_each(|slot| visit(slot as usize));
        }
    }
}

#[derive(Debug, Default)]
struct Inner {
    members: Vec<Option<(Arc<WorkerLoad>, bool)>>,
    free: Vec<u32>,
    share: u64,
}

pub(super) struct Members<'a> {
    guard: MutexGuard<'a, Inner>,
}

impl Members<'_> {
    pub(super) fn iter(&self) -> impl Iterator<Item = &Arc<WorkerLoad>> {
        self.guard.members.iter().flatten().map(|(load, _)| load)
    }
}

/// Dense recycled-slot member list with a 4,096-slot inline dirty bitmask and overflow set.
#[derive(Debug)]
pub(super) struct Sizing {
    dirty: Dirty,
    inner: Mutex<Inner>,
}

impl Sizing {
    pub(super) fn of(hold: &Hold) -> Box<Self> {
        let dirty = Dirty {
            summary: 0.into(),
            words: std::array::from_fn(|_| 0.into()),
            overflowed: false.into(),
            overflow: Mutex::default(),
        };
        let inner = Mutex::new(Inner {
            share: hold.share.to_bits(),
            ..Inner::default()
        });
        Box::new(Self { dirty, inner })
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
    #[inline(always)]
    pub(super) fn mark_dirty(&self, slot: u32) {
        self.dirty.mark(slot);
    }
    pub(super) fn invalidate_share(&self) {
        self.inner.lock().share = u64::MAX;
    }
    pub(super) fn refresh_slot(&self, slot: u32) {
        if slot != NO_SLOT {
            let g = self.inner.lock();
            self.dirty.clear(slot);
            self.refresh(&g, slot as usize);
        }
    }
    fn refresh(&self, g: &Inner, slot: usize) {
        let Some((load, _)) = g.members.get(slot).and_then(Option::as_ref) else {
            return;
        };
        let turn = load.restating.load(SeqCst);
        if turn & 1 != 0 {
            load.rejudge.store(true, SeqCst);
            if load.restating.load(SeqCst) == turn {
                self.dirty.mark(u32::try_from(slot).unwrap_or(NO_SLOT));
            }
        }
    }
    fn drain_dirty(&self, lim: &LoadLimits, g: &mut Inner) {
        let (len, share) = (g.members.len(), lim.share.load(SeqCst));
        let all = std::mem::replace(&mut g.share, share) != share;
        self.dirty.drain(|slot| {
            if !all && slot < len {
                self.refresh(g, slot);
            }
        });
        if all {
            (0..len).for_each(|slot| self.refresh(g, slot));
        }
    }
    pub(super) fn members(&self, lim: &LoadLimits) -> Members<'_> {
        let mut guard = self.inner.lock();
        self.drain_dirty(lim, &mut guard);
        Members { guard }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/sizing/tests.rs"]
pub(crate) mod tests;
