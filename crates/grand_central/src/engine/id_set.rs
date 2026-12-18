//! Reusable open-addressed sets for constant-time `WorkerId` exclusion checks.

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

/// Slice length above which full passes index `tried` or `excluded` once
/// instead of scanning that slice per candidate.
pub(crate) const TRIED_LINEAR_LIMIT: usize = 4;

type SliceKey = (*const WorkerId, usize);

#[inline(always)]
fn slice_key(ids: &[WorkerId]) -> SliceKey {
    (ids.as_ptr(), ids.len())
}

/// Whether either slice exceeds [`TRIED_LINEAR_LIMIT`] and should be indexed.
#[inline(always)]
pub(crate) fn needs_index(tried: &[WorkerId], excluded: &[WorkerId]) -> bool {
    tried.len() > TRIED_LINEAR_LIMIT || excluded.len() > TRIED_LINEAR_LIMIT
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
        // SplitMix64 finalizer mixes all 64 bits so upper-bit IDs spread evenly.
        let mut x = id ^ (id >> 30);
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x as usize) & mask
    }

    pub(crate) fn fill(&mut self, ids: &[WorkerId]) {
        #[cfg(test)]
        FILLS.with(|c| c.set(c.get() + 1));
        let needed = ids.len().saturating_mul(2).max(16).next_power_of_two();
        self.slots.clear();
        self.slots.resize(needed, 0);
        self.mask = needed - 1;
        self.has_zero = false;
        for &WorkerId(raw) in ids {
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

/// Borrowed per-slice exclusion tables lent for one lookup pass.
#[derive(Clone, Copy)]
pub(crate) enum IdSets<'a> {
    /// One indexed slice while the other slice is empty.
    One(&'a IdSet),
    /// General case: either slice may be indexed or linearly scanned.
    Pair {
        tried: Option<&'a IdSet>,
        excluded: Option<&'a IdSet>,
    },
}

impl<'a> IdSets<'a> {
    fn from_parts(
        tried_slice: &[WorkerId],
        excluded_slice: &[WorkerId],
        tried: Option<&'a IdSet>,
        excluded: Option<&'a IdSet>,
    ) -> Self {
        match (tried, excluded) {
            (None, Some(set)) if tried_slice.is_empty() => Self::One(set),
            (Some(set), None) if excluded_slice.is_empty() => Self::One(set),
            _ => Self::Pair { tried, excluded },
        }
    }

    #[inline(always)]
    pub(crate) fn contains(self, id: WorkerId, tried: &[WorkerId], excluded: &[WorkerId]) -> bool {
        match self {
            Self::One(set) => set.contains(id),
            Self::Pair {
                tried: tried_set,
                excluded: excluded_set,
            } => {
                tried_set.map_or_else(|| tried.contains(&id), |s| s.contains(id))
                    || excluded_set.map_or_else(|| excluded.contains(&id), |s| s.contains(id))
            }
        }
    }
}

struct Slot {
    set: IdSet,
    bound: Option<SliceKey>,
    filled: bool,
}

impl Slot {
    const fn new() -> Self {
        Self {
            set: IdSet::new(),
            bound: None,
            filled: false,
        }
    }

    fn bind(&mut self, ids: &[WorkerId]) {
        self.bound = (ids.len() > TRIED_LINEAR_LIMIT).then(|| slice_key(ids));
        self.filled = false;
    }

    fn clear(&mut self) {
        self.bound = None;
        self.filled = false;
    }

    fn prepare(&mut self, ids: &[WorkerId]) -> bool {
        if ids.len() <= TRIED_LINEAR_LIMIT {
            return false;
        }
        let matches = self.bound == Some(slice_key(ids));
        if !(matches && self.filled) {
            self.set.fill(ids);
            self.filled = matches;
        }
        true
    }

    fn cached(&self, ids: &[WorkerId]) -> Option<Option<&IdSet>> {
        if ids.len() <= TRIED_LINEAR_LIMIT {
            return Some(None);
        }
        (self.bound == Some(slice_key(ids)) && self.filled).then_some(Some(&self.set))
    }
}

struct ThreadIds {
    tried: Slot,
    excluded: Slot,
    scoped: bool,
}

thread_local! {
    static IDS: RefCell<ThreadIds> = const {
        RefCell::new(ThreadIds {
            tried: Slot::new(),
            excluded: Slot::new(),
            scoped: false,
        })
    };
}

/// Shares per-slice [`IdSet`] tables across passes while `tried` and `excluded`
/// stay borrowed. Only the outermost scope binds and clears the slots, so nested
/// scopes are no-ops and out-of-order drops cannot leave stale keys behind.
pub(crate) struct TriedScope<'a> {
    active: bool,
    _borrow: PhantomData<(&'a [WorkerId], &'a [WorkerId], *const ())>,
}

impl<'a> TriedScope<'a> {
    /// Enters a sharing scope when either slice exceeds [`TRIED_LINEAR_LIMIT`].
    #[inline(always)]
    pub(crate) fn enter(tried: &'a [WorkerId], excluded: &'a [WorkerId]) -> Self {
        if !needs_index(tried, excluded) {
            return Self {
                active: false,
                _borrow: PhantomData,
            };
        }
        Self::enter_indexed(tried, excluded)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn enter_indexed(tried: &'a [WorkerId], excluded: &'a [WorkerId]) -> Self {
        let active = IDS.with(|cell| {
            let Ok(mut state) = cell.try_borrow_mut() else {
                return false;
            };
            if state.scoped {
                return false;
            }
            state.scoped = true;
            state.tried.bind(tried);
            state.excluded.bind(excluded);
            true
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
            let borrow = cell.try_borrow_mut();
            debug_assert!(borrow.is_ok(), "TriedScope dropped while IdSet is borrowed");
            if let Ok(mut state) = borrow {
                state.scoped = false;
                state.tried.clear();
                state.excluded.clear();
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

/// Fills or reuses per-thread [`IdSet`] tables for `tried` and `excluded`,
/// passing `None` if already borrowed for other slices.
pub(crate) fn with_id_sets<R>(
    tried: &[WorkerId],
    excluded: &[WorkerId],
    run: impl FnOnce(Option<IdSets<'_>>) -> R,
) -> R {
    IDS.with(|cell| {
        if let Ok(mut state) = cell.try_borrow_mut() {
            let has_tried = state.tried.prepare(tried);
            let has_excluded = state.excluded.prepare(excluded);
            drop(state);
            let state = cell.borrow();
            run(Some(IdSets::from_parts(
                tried,
                excluded,
                has_tried.then_some(&state.tried.set),
                has_excluded.then_some(&state.excluded.set),
            )))
        } else if let Ok(state) = cell.try_borrow() {
            match (state.tried.cached(tried), state.excluded.cached(excluded)) {
                (Some(t), Some(e)) => run(Some(IdSets::from_parts(tried, excluded, t, e))),
                _ => run(None),
            }
        } else {
            run(None)
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/engine/id_set/tests.rs"]
mod tests;
