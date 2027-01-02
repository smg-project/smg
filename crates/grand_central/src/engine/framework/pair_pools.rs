#[cfg(feature = "in-process")]
use std::sync::Arc;

use rustc_hash::FxHashMap;
#[cfg(feature = "in-process")]
use smg_worker::{
    identity::basic::Worker,
    overflow::{OverflowTarget, PoolOverflowSnapshot, PrefillVerdicts, PressureStatus},
};

#[cfg(feature = "in-process")]
use super::pair_classes::PartnerClasses;
#[cfg(doc)]
use super::Engine;
use super::{column_fits, debug_assert_cells, debug_assert_indexed, ClassBits};
#[cfg(feature = "in-process")]
use crate::engine::{
    in_process::request::LocalWorkerRule, records::PoolRecords, view::Constraints,
};
use crate::{
    engine::{
        decision::PairSide,
        demands::{DemandFacts, Demands},
        view::{AffinityFacts, Candidate, Phase, RequestFacts, WorkerId},
    },
    load::signals::SignalCells,
    Draw,
};

#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
pub(crate) struct OverflowLookup<'a> {
    pub(crate) records: &'a PoolRecords,
    pub(crate) workers: &'a [Arc<dyn Worker>],
    pub(crate) snapshot: Option<&'a PoolOverflowSnapshot>,
    pub(crate) retired: bool,
    /// Original pre-`vetoes::written` side masks so scoped profiles keep request vetoes.
    pub(crate) stalled: &'a [u32],
    pub(crate) held: &'a [u32],
    pub(crate) prefill_verdicts: PrefillVerdicts,
}

#[cfg(feature = "in-process")]
impl<'a> OverflowLookup<'a> {
    #[inline]
    pub(crate) fn pressure_status(self, cx: &Constraints<'_>) -> PressureStatus {
        if self.retired {
            return PressureStatus::Retired;
        }
        let Some(snapshot) = self.snapshot else {
            return PressureStatus::Fallback;
        };
        let scope = self.records.overflow_scope(cx.places);
        let stalled = if self.stalled.is_empty() {
            cx.stalled
        } else {
            self.stalled
        };
        let held = if self.held.is_empty() {
            cx.held
        } else {
            self.held
        };
        snapshot.pressure_status(scope, stalled, held, self.prefill_verdicts)
    }

    #[inline]
    pub(crate) fn targets_for(self, cx: &Constraints<'_>) -> Option<(&'a [OverflowTarget], bool)> {
        let snapshot = self.snapshot?;
        let scope = self.records.overflow_scope(cx.places);
        Some(snapshot.targets_for(scope))
    }

    #[inline]
    pub(crate) fn live_in_flight(self, pos: u32, fallback: u32) -> u32 {
        if let Some(load) = self.records.worker_in_flight(pos) {
            return load;
        }
        self.workers
            .get(pos as usize)
            .map_or(fallback, |w| u32::try_from(w.load()).unwrap_or(u32::MAX))
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
pub(crate) struct LocalAdmits<'a> {
    pub(crate) prefills: &'a [Arc<dyn Worker>],
    pub(crate) decodes: &'a [Arc<dyn Worker>],
    pub(crate) rule: LocalWorkerRule<'a>,
}

#[cfg(feature = "in-process")]
impl LocalAdmits<'_> {
    #[inline]
    pub(crate) fn keep(self, side: PairSide, position: u32) -> bool {
        let workers = match side {
            PairSide::Prefill => self.prefills,
            PairSide::Decode => self.decodes,
        };
        workers
            .get(position as usize)
            .is_some_and(|worker| (self.rule)(worker.as_ref()))
    }
}

/// Optional overflow-only inputs carried behind a single reference on [`PairPools`] so non-overflow
/// pair decisions avoid copying them.
#[derive(Clone, Copy, Default)]
pub(crate) struct PairOverflow<'a> {
    #[cfg(feature = "in-process")]
    pub(crate) prefill_overflow: Option<OverflowLookup<'a>>,
    #[cfg(feature = "in-process")]
    pub(crate) decode_overflow: Option<OverflowLookup<'a>>,
    pub(crate) prefill_demands: Option<&'a [DemandFacts]>,
    pub(crate) decode_demands: Option<&'a [DemandFacts]>,
    pub(crate) local_demands: Demands,
    pub(crate) overflow_prompt_tokens: Option<u32>,
    #[cfg(feature = "in-process")]
    pub(crate) local_admits: Option<LocalAdmits<'a>>,
    #[cfg(feature = "in-process")]
    pub(crate) retry_on_retired: bool,
}

/// Open prefills and decodes, each row carrying its [`Candidate::pair_class`].
#[derive(Clone, Copy, Default)]
#[non_exhaustive]
pub struct PairPools<'a> {
    pub prefills: &'a [Candidate],
    pub decodes: &'a [Candidate],
    pub prefill_affinity: &'a [AffinityFacts],
    pub decode_affinity: &'a [AffinityFacts],
    pub prefill_signal_cells: Option<&'a SignalCells>,
    pub decode_signal_cells: Option<&'a SignalCells>,
    pub table: PairTable<'a>,
    pub first: FirstPartners<'a>,
    /// Only the encode path marks pools as partial when applying a request's hard demand.
    /// [`Engine::decide_pair`] then skips the whole-list saturation check on a shed.
    pub(crate) part: bool,
    /// `None` when duplicate ids exist.
    pub(crate) prefill_places: Option<&'a FxHashMap<WorkerId, u32>>,
    /// `None` when duplicate ids exist.
    pub(crate) decode_places: Option<&'a FxHashMap<WorkerId, u32>>,
    #[cfg(feature = "in-process")]
    pub(crate) classes: Option<&'a PartnerClasses>,
    pub(crate) overflow: Option<&'a PairOverflow<'a>>,
}

/// Maps each prefill class to its partner decode classes.
#[derive(Clone, Copy, Debug, Default)]
pub struct PairTable<'a> {
    ends: &'a [u32],
    classes: &'a [u32],
}

#[inline]
fn extend_key(classes: &mut Vec<u32>, open: impl Iterator<Item = u32>) -> u32 {
    let hash = open.fold(0x811c_9dc5_u32, |h, class| {
        classes.push(class);
        (h ^ class).wrapping_mul(0x0100_0193)
    });
    if classes.is_empty() {
        0
    } else {
        hash.max(1)
    }
}

impl<'a> PairTable<'a> {
    /// Store the exclusive end of prefill class `k`'s list in `ends[k - 1]`; decode classes number
    /// densely from 1, each in some list, and class 0 never pairs. Release decisions do not check
    /// the table: call [`Self::validate`] once.
    pub const fn new(ends: &'a [u32], classes: &'a [u32]) -> Self {
        Self { ends, classes }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub(crate) fn of<'c>(&self, class: &'c u32) -> &'c [u32]
    where
        'a: 'c,
    {
        if *class == 0 {
            return &[];
        }
        if self.is_empty() {
            return std::slice::from_ref(class);
        }
        let list = self.list(*class as usize - 1);
        // A list ascends, so the numbers above the count are its end.
        let held = |listed: &u32| *listed as usize <= self.classes.len();
        match list.last() {
            Some(last) if !held(last) => &list[..list.partition_point(held)],
            _ => list,
        }
    }

    fn list(&self, at: usize) -> &'a [u32] {
        let Some(&end) = self.ends.get(at) else {
            return &[];
        };
        let start = at.checked_sub(1).map_or(0, |before| self.ends[before]);
        self.cut(start as usize, end as usize)
    }

    /// Lookup and width must use the same slice, empty for invalid bounds.
    fn cut(&self, start: usize, end: usize) -> &'a [u32] {
        self.classes.get(start..end).unwrap_or(&[])
    }

    fn prefill_classes(&self) -> std::ops::RangeInclusive<u32> {
        1..=self.ends.len() as u32
    }

    #[inline(never)]
    pub(super) fn width(&self) -> usize {
        let count = self.classes.len();
        let (mut largest, mut start) = (0u32, 0usize);
        for &end in self.ends {
            let end = end as usize;
            if let Some(&last) = self.cut(start, end).last() {
                if last as usize > count {
                    return self.width_by_lists();
                }
                largest = largest.max(last);
            }
            start = end;
        }
        Self::capped(largest, count)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn width_by_lists(&self) -> usize {
        let largest = self
            .prefill_classes()
            .filter_map(|class| self.of(&class).last().copied())
            .max()
            .unwrap_or(0);
        Self::capped(largest, self.classes.len())
    }

    /// Keep the cap independent of how `partition_point` handles unordered lists.
    pub(super) fn capped(largest: u32, count: usize) -> usize {
        (largest as usize).min(count) + 1
    }

    /// Checks that the ends never descend and cover the lists and that each list strictly ascends
    /// within the class count; `Err` names the first check that fails.
    pub fn validate(&self) -> Result<(), PairTableError> {
        self.laid_out(true)
    }

    fn laid_out(&self, counted: bool) -> Result<(), PairTableError> {
        if !self.ends.windows(2).all(|pair| pair[0] <= pair[1]) {
            return Err(PairTableError::EndsDescend);
        }
        let entries = self.classes.len();
        let end = self.ends.last().map_or(0, |&end| end as usize);
        if end > entries {
            return Err(PairTableError::EndPastLists);
        }
        if end < entries {
            return Err(PairTableError::EntriesPastEnds);
        }
        for list in (0..self.ends.len()).map(|at| self.list(at)) {
            if !list.windows(2).all(|pair| pair[0] < pair[1]) {
                return Err(PairTableError::ListOutOfOrder);
            }
            if list.first() == Some(&0) {
                return Err(PairTableError::ClassZero);
            }
            if counted && list.last().is_some_and(|&last| last as usize > entries) {
                return Err(PairTableError::NumberAboveCount);
            }
        }
        Ok(())
    }

    pub(super) fn partnered(
        &self,
        open: impl Iterator<Item = u32>,
        classes: &mut Vec<u32>,
        marks: &mut ClassBits,
    ) -> u32 {
        classes.clear();
        if self.is_empty() {
            classes.extend(open);
            classes.sort_unstable();
            let (mut last, mut hash) = (None, 0x811c_9dc5_u32);
            classes.retain(|&class| {
                let keep = last.replace(class) != Some(class);
                if keep {
                    hash = (hash ^ class).wrapping_mul(0x0100_0193);
                }
                keep
            });
            return last.map_or(0, |_| hash.max(1));
        }
        let width = self.width();
        marks.reset(width);
        // Once every number in `1..width` is open, later decodes cannot open another class.
        let mut closed = width.saturating_sub(1);
        let mut any = false;
        for class in open {
            if class == 0 || class as usize >= width || marks.has(class) {
                continue;
            }
            marks.insert(class);
            any = true;
            closed -= 1;
            if closed == 0 {
                break;
            }
        }
        if any {
            return extend_key(
                classes,
                self.prefill_classes()
                    .filter(|class| self.of(class).iter().any(|&listed| marks.has(listed))),
            );
        }
        0
    }

    pub(super) fn listed(&self, classes: &mut Vec<u32>, marks: &mut ClassBits) {
        if self.is_empty() {
            return;
        }
        marks.reset(self.width());
        for class in classes.iter() {
            for &listed in self.of(class) {
                marks.insert(listed);
            }
        }
        classes.clear();
        classes.extend(marks.classes());
    }
}

/// The clause of [`PairTable::validate`] a host's table fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PairTableError {
    #[error("an end stands before the end of the list before it")]
    EndsDescend,
    #[error("an end stands past the lists")]
    EndPastLists,
    #[error("the lists hold entries past the last end")]
    EntriesPastEnds,
    #[error("a list names its classes out of ascending order")]
    ListOutOfOrder,
    #[error("a list names class 0")]
    ClassZero,
    #[error("a list names a number above the count of the lists' entries")]
    NumberAboveCount,
}

/// A subset of each prefill class's partners in [`PairTable`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FirstPartners<'a> {
    lists: PairTable<'a>,
}

impl<'a> FirstPartners<'a> {
    /// Use [`Self::within`] because the class numbers belong to the full table.
    pub const fn new(ends: &'a [u32], classes: &'a [u32]) -> Self {
        Self {
            lists: PairTable::new(ends, classes),
        }
    }

    pub(crate) fn of(&self, class: u32) -> &'a [u32] {
        match class.checked_sub(1) {
            Some(at) => self.lists.list(at as usize),
            None => &[],
        }
    }

    pub(super) fn open(
        &self,
        table: &PairTable<'_>,
        marks: &ClassBits,
        classes: &mut Vec<u32>,
    ) -> u32 {
        if table.is_empty() {
            return 0;
        }
        classes.clear();
        let open = |class: &u32| self.of(*class).iter().any(|&listed| marks.has(listed));
        extend_key(classes, self.lists.prefill_classes().filter(open))
    }

    /// Checks this subset's layout and that each first partner pairs with its prefill class in
    /// `table`; `Err` names the first check that fails.
    pub fn within(&self, table: &PairTable<'_>) -> Result<(), FirstPartnersError> {
        self.lists
            .laid_out(false)
            .map_err(FirstPartnersError::Lists)?;
        let partners = |class: u32| {
            let listed = table.of(&class);
            let partner = |named: &u32| listed.binary_search(named).is_ok();
            self.of(class).iter().all(partner)
        };
        if self.lists.prefill_classes().all(partners) {
            Ok(())
        } else {
            Err(FirstPartnersError::NoPartner)
        }
    }
}

/// The clause of [`FirstPartners::within`] a host's first partners fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FirstPartnersError {
    #[error("the first partners' lists: {0}")]
    Lists(PairTableError),
    #[error("a first partner is no partner of its prefill class in the pair table")]
    NoPartner,
}

impl<'a> PairPools<'a> {
    /// Starts with empty affinity columns, no signal cells and the defaults for [`PairTable`] and
    /// [`FirstPartners`].
    #[must_use]
    pub fn of(prefills: &'a [Candidate], decodes: &'a [Candidate]) -> Self {
        Self {
            prefills,
            decodes,
            ..Self::default()
        }
    }

    pub(super) fn partners<'c>(&self, class: &'c u32, firsts: bool) -> &'c [u32]
    where
        'a: 'c,
    {
        if firsts {
            self.first.of(*class)
        } else {
            self.table.of(class)
        }
    }

    #[cfg(feature = "in-process")]
    pub(super) fn partner_id(&self, class: u32, firsts: bool) -> u32 {
        self.classes.map_or(
            if !firsts && self.table.is_empty() {
                class
            } else {
                0
            },
            |c| c.partner_id(class, firsts),
        )
    }

    /// Returns `None` for a nonempty column of the wrong length.
    pub(super) fn side(
        self,
        side: PairSide,
        facts: &RequestFacts<'a>,
    ) -> Option<(&'a [Candidate], RequestFacts<'a>)> {
        let (pool, affinity, signal_cells, phase, seed, ring_positions) = match side {
            PairSide::Prefill => (
                self.prefills,
                self.prefill_affinity,
                self.prefill_signal_cells,
                Phase::Prefill,
                facts.seed,
                facts.ring_positions,
            ),
            // Sharing a seed can replay prefill draws and correlate the picks.
            // Deriving the decode seed keeps both sequences replayable from the trace seed.
            PairSide::Decode => (
                self.decodes,
                self.decode_affinity,
                self.decode_signal_cells,
                Phase::Decode,
                Draw::new(facts.seed).next_u64(),
                facts.decode_ring_positions.unwrap_or(facts.ring_positions),
            ),
        };
        debug_assert_indexed(pool);
        debug_assert_cells(signal_cells, pool);
        column_fits(affinity, pool).then(|| {
            let facts = RequestFacts {
                phase,
                seed,
                affinity,
                named: None,
                signal_cells,
                ring_positions,
                decode_ring_positions: None,
                ..*facts
            };
            (pool, facts)
        })
    }
}
