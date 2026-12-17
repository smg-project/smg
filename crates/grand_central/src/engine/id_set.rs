//! Reusable open-addressed set for constant-time `WorkerId` exclusion checks.

use std::cell::RefCell;

use super::view::WorkerId;

/// Exclusion count above which full passes index `tried` and `excluded` once
/// instead of scanning both slices per candidate.
pub(crate) const TRIED_LINEAR_LIMIT: usize = 4;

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
        let mixed = id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((mixed ^ (mixed >> 32)) as usize) & mask
    }

    pub(crate) fn fill(&mut self, first: &[WorkerId], second: &[WorkerId]) {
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

/// Fills a per-thread reusable [`IdSet`] from `first` and `second` without
/// per-decision allocation once grown, and lends it to `run`.
pub(crate) fn with_id_set<R>(
    first: &[WorkerId],
    second: &[WorkerId],
    run: impl FnOnce(Option<&IdSet>) -> R,
) -> R {
    thread_local! {
        static IDS: RefCell<IdSet> = const { RefCell::new(IdSet::new()) };
    }
    IDS.with(|cell| {
        if let Ok(mut ids) = cell.try_borrow_mut() {
            ids.fill(first, second);
            run(Some(&ids))
        } else {
            run(None)
        }
    })
}

#[cfg(test)]
#[path = "../../tests/unit/engine/id_set/tests.rs"]
mod tests;
