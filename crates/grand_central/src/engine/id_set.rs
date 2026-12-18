//! Reusable open-addressed set for constant-time `WorkerId` exclusion checks.

#[cfg(test)]
use std::cell::Cell;
use std::{cell::RefCell, marker::PhantomData};

use super::view::WorkerId;

#[cfg(test)]
thread_local! {
    static FILLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn id_set_fill_count() -> usize {
    FILLS.with(Cell::get)
}

/// Exclusion count above which full passes index `tried` and `excluded` once
/// instead of scanning both slices per candidate.
pub(crate) const TRIED_LINEAR_LIMIT: usize = 4;

type SliceKey = (*const WorkerId, usize, *const WorkerId, usize);

#[inline(always)]
fn slice_key(first: &[WorkerId], second: &[WorkerId]) -> SliceKey {
    (first.as_ptr(), first.len(), second.as_ptr(), second.len())
}

/// Reusable flat open-addressed table for `WorkerId` membership checks.
/// Uses `0` as the empty sentinel and tracks `WorkerId(0)` separately.
pub(crate) struct IdSet {
    slots: Vec<u64>,
    mask: usize,
    has_zero: bool,
}

impl IdSet {
    pub(crate) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            has_zero: false,
        }
    }

    #[inline]
    fn slot_of(id: u64, mask: usize) -> usize {
        // SplitMix64 finalizer mixes all 64 bits so IDs differing only in
        // upper bits spread across slots instead of colliding in bucket 0.
        let mut x = id ^ (id >> 30);
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x as usize) & mask
    }

    pub(crate) fn fill(&mut self, first: &[WorkerId], second: &[WorkerId]) {
        #[cfg(test)]
        FILLS.with(|c| c.set(c.get() + 1));
        let needed = (first.len() + second.len())
            .saturating_mul(2)
            .max(16)
            .next_power_of_two();
        self.slots.clear();
        self.slots.resize(needed, 0);
        self.mask = needed - 1;
        self.has_zero = false;
        for &WorkerId(raw) in first.iter().chain(second) {
            if raw == 0 {
                self.has_zero = true;
                continue;
            }
            let mut idx = Self::slot_of(raw, self.mask);
            while let Some(slot) = self.slots.get_mut(idx) {
                if *slot == 0 || *slot == raw {
                    *slot = raw;
                    break;
                }
                idx = (idx + 1) & self.mask;
            }
        }
    }

    #[inline]
    pub(crate) fn contains(&self, id: WorkerId) -> bool {
        let raw = id.0;
        if raw == 0 {
            return self.has_zero;
        }
        let mut idx = Self::slot_of(raw, self.mask);
        while let Some(&entry) = self.slots.get(idx) {
            if entry == raw {
                return true;
            }
            if entry == 0 {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
        false
    }
}

struct ThreadIds {
    set: IdSet,
    bound: Option<SliceKey>,
    filled_for: Option<SliceKey>,
    depth: usize,
}

impl ThreadIds {
    const fn new() -> Self {
        Self {
            set: IdSet::new(),
            bound: None,
            filled_for: None,
            depth: 0,
        }
    }
}

thread_local! {
    static IDS: RefCell<ThreadIds> = const { RefCell::new(ThreadIds::new()) };
}

/// Shares one populated [`IdSet`] across folded and staged passes of a
/// decision while `first` and `second` stay borrowed.
pub(crate) struct TriedScope<'a> {
    active: bool,
    _borrow: PhantomData<(&'a [WorkerId], &'a [WorkerId])>,
}

impl<'a> TriedScope<'a> {
    /// Enters a sharing scope when `first` and `second` exceed
    /// [`TRIED_LINEAR_LIMIT`]; touches no thread-local state otherwise.
    #[inline(always)]
    pub(crate) fn enter(first: &'a [WorkerId], second: &'a [WorkerId]) -> Self {
        if first.len() + second.len() <= TRIED_LINEAR_LIMIT {
            return Self {
                active: false,
                _borrow: PhantomData,
            };
        }
        Self::enter_indexed(first, second)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn enter_indexed(first: &'a [WorkerId], second: &'a [WorkerId]) -> Self {
        let key = slice_key(first, second);
        let active = IDS.with(|cell| {
            let Ok(mut state) = cell.try_borrow_mut() else {
                return false;
            };
            if state.depth == 0 {
                state.bound = Some(key);
                state.filled_for = None;
                state.depth = 1;
                true
            } else if state.bound == Some(key) {
                state.depth += 1;
                true
            } else {
                false
            }
        });
        Self {
            active,
            _borrow: PhantomData,
        }
    }

    #[cold]
    #[inline(never)]
    fn leave() {
        let _ = IDS.try_with(|cell| {
            if let Ok(mut state) = cell.try_borrow_mut() {
                state.depth = state.depth.saturating_sub(1);
                if state.depth == 0 {
                    state.bound = None;
                    state.filled_for = None;
                }
            }
        });
    }
}

impl Drop for TriedScope<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.active {
            Self::leave();
        }
    }
}

/// Fills or reuses a per-thread [`IdSet`] from `first` and `second` without
/// per-decision allocation once grown, and lends it to `run`. Passes `None`
/// when the thread-local table is already borrowed for other slices.
pub(crate) fn with_id_set<R>(
    first: &[WorkerId],
    second: &[WorkerId],
    run: impl FnOnce(Option<&IdSet>) -> R,
) -> R {
    let key = slice_key(first, second);
    IDS.with(|cell| {
        if let Ok(mut state) = cell.try_borrow_mut() {
            if !(state.bound == Some(key) && state.filled_for == Some(key)) {
                state.set.fill(first, second);
                state.filled_for = (state.bound == Some(key)).then_some(key);
            }
            drop(state);
            let state = cell.borrow();
            run(Some(&state.set))
        } else if let Ok(state) = cell.try_borrow() {
            if state.bound == Some(key) && state.filled_for == Some(key) {
                run(Some(&state.set))
            } else {
                run(None)
            }
        } else {
            run(None)
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/engine/id_set/tests.rs"]
mod tests;
