//! Reusable open-addressed sets for constant-time `WorkerId` exclusion checks.

#[cfg(test)]
use std::cell::Cell;

use super::view::{Candidate, WorkerId};

#[cfg(test)]
thread_local! {
    static FILLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn id_set_fill_count() -> usize {
    FILLS.with(Cell::get)
}

/// Slice length above which full passes index `tried` or `excluded` once.
pub(crate) const TRIED_LINEAR_LIMIT: usize = 4;

/// Minimum kept rows for staged `NotTried` filtering to pay for indexing.
pub(crate) const NOT_TRIED_INDEX_MIN_KEPT: usize = 8;

#[inline(always)]
pub(crate) fn needs_index(tried: &[WorkerId], excluded: &[WorkerId]) -> bool {
    tried.len() > TRIED_LINEAR_LIMIT || excluded.len() > TRIED_LINEAR_LIMIT
}

/// Open-addressed `WorkerId` set (`0` sentinel; `WorkerId(0)` tracked separately).
#[derive(Debug, Default)]
pub(crate) struct IdSet {
    slots: Vec<u64>,
    mask: usize,
    has_zero: bool,
}

impl IdSet {
    #[inline]
    fn slot_of(id: u64, mask: usize) -> usize {
        // SplitMix64 finalizer spreads IDs differing only in upper bits.
        let mut x = id ^ (id >> 30);
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x as usize) & mask
    }

    fn needed(len: usize) -> usize {
        len.saturating_mul(2).max(16).next_power_of_two()
    }

    fn reserve(&mut self, len: usize) {
        let needed = Self::needed(len);
        if len > TRIED_LINEAR_LIMIT && self.slots.capacity() < needed {
            self.slots.reserve(needed.saturating_sub(self.slots.len()));
        }
    }

    pub(crate) fn fill(&mut self, ids: &[WorkerId]) {
        #[cfg(test)]
        FILLS.with(|c| c.set(c.get() + 1));
        let needed = Self::needed(ids.len());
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

#[derive(Clone, Copy)]
pub(crate) enum Lookup<'a> {
    Indexed(&'a IdSet),
    Scan(&'a [WorkerId]),
}

/// Borrowed exclusion tables for one filtering pass.
#[derive(Clone, Copy)]
pub(crate) enum IdSets<'a> {
    One(&'a IdSet),
    Pair {
        tried: Lookup<'a>,
        excluded: Lookup<'a>,
    },
}

impl<'a> IdSets<'a> {
    #[inline(always)]
    fn lookup(source: Lookup<'_>, id: WorkerId) -> bool {
        match source {
            Lookup::Indexed(set) => set.contains(id),
            Lookup::Scan(ids) => ids.contains(&id),
        }
    }

    #[inline(always)]
    pub(crate) fn contains(self, id: WorkerId) -> bool {
        match self {
            Self::One(set) => set.contains(id),
            Self::Pair { tried, excluded } => Self::lookup(tried, id) || Self::lookup(excluded, id),
        }
    }
}

#[derive(Debug, Default)]
struct Slot {
    set: IdSet,
    ptr: usize,
    len: usize,
}

impl Slot {
    fn prepare(&mut self, ids: &[WorkerId]) -> Option<&IdSet> {
        if ids.len() <= TRIED_LINEAR_LIMIT {
            return None;
        }
        let (ptr, len) = (ids.as_ptr().addr(), ids.len());
        if self.ptr != ptr || self.len != len {
            self.set.fill(ids);
            (self.ptr, self.len) = (ptr, len);
        }
        Some(&self.set)
    }
}

/// Per-buffer exclusion tables reset at each top-level `Engine` decision entry
/// while keeping allocated capacity.
#[derive(Debug, Default)]
pub(crate) struct Exclusions {
    tried: Slot,
    excluded: Slot,
}

impl Exclusions {
    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.tried.len = 0;
        self.excluded.len = 0;
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn reserve(&mut self, tried: usize, excluded: usize) {
        self.tried.set.reserve(tried);
        self.excluded.set.reserve(excluded);
    }

    #[inline]
    pub(crate) fn prepare<'a>(
        &'a mut self,
        tried: &'a [WorkerId],
        excluded: &'a [WorkerId],
    ) -> IdSets<'a> {
        match (self.tried.prepare(tried), self.excluded.prepare(excluded)) {
            (None, Some(set)) if tried.is_empty() => IdSets::One(set),
            (Some(set), None) if excluded.is_empty() => IdSets::One(set),
            (t, e) => IdSets::Pair {
                tried: t.map_or(Lookup::Scan(tried), Lookup::Indexed),
                excluded: e.map_or(Lookup::Scan(excluded), Lookup::Indexed),
            },
        }
    }

    #[inline(never)]
    pub(crate) fn retain_not_tried(
        &mut self,
        tried: &[WorkerId],
        excluded: &[WorkerId],
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
    ) {
        match self.prepare(tried, excluded) {
            IdSets::One(set) => kept.retain(|&i| !set.contains(candidates[i as usize].id)),
            ids @ IdSets::Pair { .. } => kept.retain(|&i| !ids.contains(candidates[i as usize].id)),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/id_set/tests.rs"]
mod tests;
