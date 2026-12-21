use std::{
    array,
    cell::Cell,
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
};

use super::{refusal::RefusalBlock, unplaced::Unplaced, InProcess, Loaded};
#[cfg(feature = "controller")]
use crate::engine::decision::Decision;
use crate::engine::decision::ShedReason;

const NAMES: usize = 64;

const OTHER: &str = "other";

const REASONS: [ShedReason; 5] = [
    ShedReason::Saturated,
    ShedReason::FlowLimit,
    ShedReason::NoEndpoints,
    ShedReason::PolicyDeclined,
    ShedReason::Deadline,
];

const fn place(reason: ShedReason) -> usize {
    match reason {
        ShedReason::Saturated => 0,
        ShedReason::FlowLimit => 1,
        ShedReason::NoEndpoints => 2,
        ShedReason::PolicyDeclined => 3,
        ShedReason::Deadline => 4,
    }
}

#[derive(Debug)]
pub(super) struct Sheds {
    /// First shed order, with no gaps, so readers can stop at the first empty slot.
    names: [OnceLock<&'static str>; NAMES],
    counts: [[AtomicU64; REASONS.len()]; NAMES + 1],
    read: [[AtomicU64; REASONS.len()]; NAMES + 1],
}

impl Sheds {
    pub(super) fn new() -> Box<Self> {
        Box::new(Self {
            names: array::from_fn(|_| OnceLock::new()),
            counts: array::from_fn(|_| array::from_fn(|_| AtomicU64::new(0))),
            read: array::from_fn(|_| array::from_fn(|_| AtomicU64::new(0))),
        })
    }

    fn count(&self, reason: ShedReason, name: &'static str) {
        self.counts[self.row(name)][place(reason)].fetch_add(1, Ordering::Relaxed);
    }

    fn take_back(&self, reason: ShedReason, name: &'static str) {
        let mut names = self.names.iter().map_while(OnceLock::get);
        let row = names.position(|kept| *kept == name).unwrap_or(NAMES);
        let less = |count: u64| count.checked_sub(1);
        let count = &self.counts[row][place(reason)];
        let _ = count.try_update(Ordering::Relaxed, Ordering::Relaxed, less);
    }

    /// Claim the first free slot or read the winner's name before advancing, so concurrent
    /// sheds under one name share a row.
    fn row(&self, name: &'static str) -> usize {
        if name == OTHER {
            return NAMES;
        }
        let kept = |place: &OnceLock<&'static str>| *place.get_or_init(|| name) == name;
        self.names.iter().position(kept).unwrap_or(NAMES)
    }

    /// A drop looks like a restart to rate calculations, so keep reporting a peak a scrape saw
    /// until the same name and reason catch up.
    fn told(&self, mut tell: impl FnMut(ShedReason, &'static str, u64)) {
        let names = self.names.iter().map_while(OnceLock::get).copied();
        for (name, row) in names.zip(0..).chain([(OTHER, NAMES)]) {
            let counts = self.counts[row].iter().zip(&self.read[row]);
            for (reason, (count, read)) in REASONS.into_iter().zip(counts) {
                let count = count.load(Ordering::Relaxed);
                let count = read.fetch_max(count, Ordering::Relaxed).max(count);
                if count > 0 {
                    tell(reason, name, count);
                }
            }
        }
    }
}

impl InProcess {
    #[cold]
    #[inline(never)]
    pub(super) fn count_shed(&self, reason: ShedReason, name: &'static str) {
        self.sheds.count(reason, name);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn count_unplaced(&self, unplaced: &Unplaced) {
        if let Unplaced::Shed {
            reason, emptied_by, ..
        } = *unplaced
        {
            self.sheds.count(reason, emptied_by);
        }
    }

    /// Before retrying within the same host call, undo the shed returned by this engine's placement
    /// call; the retry counts its own answer as usual.
    #[cold]
    #[inline(never)]
    pub fn take_back(&self, shed: &Unplaced) {
        if let Unplaced::Shed {
            reason, emptied_by, ..
        } = *shed
        {
            self.sheds.take_back(reason, emptied_by);
        }
    }

    #[cfg(feature = "controller")]
    #[cold]
    #[inline(never)]
    pub(super) fn count_decided(&self, decision: &Decision) {
        if let Decision::Shed(shed) = decision {
            self.sheds.count(shed.reason, shed.emptied_by);
        }
    }

    pub(super) fn sheds_told(&self, tell: impl FnMut(ShedReason, &'static str, u64)) {
        self.sheds.told(tell);
    }
}

/// Construct by fields: even a constructor call before handoff can force a copy of the whole answer
/// on every call, including successful placements.
pub(super) struct Owed<'e> {
    pub(super) engine: &'e InProcess,
    pub(super) reason: ShedReason,
    pub(super) name: &'static str,
    pub(super) kept: Option<&'e Cell<Option<RefusalBlock>>>,
}

impl Drop for Owed<'_> {
    fn drop(&mut self) {
        self.engine.count_shed(self.reason, self.name);
        if self.reason == ShedReason::Saturated {
            super::refusal::told_overload(self.kept);
        }
    }
}

impl Loaded<'_, '_> {
    #[cfg(feature = "controller")]
    pub(crate) fn count_answered(self, decision: &Decision) {
        self.object.count_decided(decision);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/sheds/tests.rs"]
pub(super) mod tests;
