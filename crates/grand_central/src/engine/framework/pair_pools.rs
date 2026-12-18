//! Inputs to [`Engine::decide_pair`]. This child module shares the framework's private
//! [`ClassBits`] and pool checks.

use rustc_hash::FxHashMap;

#[cfg(doc)]
use super::Engine;
use super::{column_fits, debug_assert_cells, debug_assert_indexed, ClassBits};
use crate::{
    engine::{
        decision::PairSide,
        view::{AffinityFacts, Candidate, Phase, RequestFacts, WorkerId},
    },
    load::signals::SignalCells,
    Draw,
};

/// Open prefills and decodes, each row carrying its [`Candidate::pair_class`].
/// Each side supplies [`RequestFacts::affinity`] by candidate index and its own
/// [`RequestFacts::signal_cells`]. Leave unused columns empty and unused cells absent.
/// Hosts can call [`PairTable::validate`] and [`FirstPartners::within`] once at construction.
/// Debug builds also check both during pairing.
///
/// Pools default to whole, even after host selection, route selection or encode admission.
/// Direct pair decisions treat the workers meeting a hard demand as whole for saturation checks.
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
    /// Id-to-row index for `prefills` (`map[&id] == i` iff `prefills[i].id == id`;
    /// `None` when duplicate ids exist).
    pub(crate) prefill_places: Option<&'a FxHashMap<WorkerId, u32>>,
    /// Id-to-row index for `decodes` (`map[&id] == i` iff `decodes[i].id == id`;
    /// `None` when duplicate ids exist).
    pub(crate) decode_places: Option<&'a FxHashMap<WorkerId, u32>>,
}

/// Maps each prefill class to its partner decode classes. Each worker appears once
/// in its pool with one class. Workers on a side with identical partners and first
/// partners share a class. Narrowing either pool preserves the table because it
/// names classes instead of row positions.
///
/// The default has no table and pairs equal nonzero class numbers.
#[derive(Clone, Copy, Debug, Default)]
pub struct PairTable<'a> {
    ends: &'a [u32],
    classes: &'a [u32],
}

impl<'a> PairTable<'a> {
    /// Borrow the host's slices without validation. Concatenate the ascending decode
    /// class lists in `classes`, starting with prefill class 1. Store the exclusive end
    /// of prefill class `k`'s list in `ends[k - 1]`.
    ///
    /// Number decode classes densely from 1 and include each in at least one list.
    /// Class 0 never pairs. In ascending lists, decode numbers above `classes.len()`
    /// are ignored. Release decisions skip [`Self::validate`]. Invalid tables can lose
    /// pairs but cannot force a bit width above the entry count plus one.
    pub const fn new(ends: &'a [u32], classes: &'a [u32]) -> Self {
        Self { ends, classes }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Class 0 has no partners. With a table, a missing list is empty and an ascending
    /// list ends at the first number above the total entry count, excluding that number.
    /// Without a table, borrowing `class` lets a nonzero class serve as its own list.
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

    /// The untrimmed list at zero-based index `at`, empty if missing.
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

    /// For ascending lists, the bit width is one past the largest retained decode
    /// class, or 1 for none. The last entries give the maximum unless one exceeds
    /// the entry count. Then [`Self::width_by_lists`] uses [`Self::of`] to trim each list.
    /// Even unordered lists cannot push the width past the entry count plus one.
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

    /// Reports the first failed check. The default is valid.
    /// Ends must be nondecreasing and cover exactly `classes`. Each list must be
    /// strictly increasing with all numbers in `1..=classes.len()`.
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

    /// Writes prefill classes with an open partner to `classes` in ascending order.
    /// Supply nonzero classes of decodes that pass the hard filters. With a table,
    /// this marks open classes in `1..width` for [`FirstPartners::open`] and may stop
    /// consuming `open` early. Without a table, the open classes are the result.
    pub(super) fn partnered(
        &self,
        open: impl Iterator<Item = u32>,
        classes: &mut Vec<u32>,
        marks: &mut ClassBits,
    ) {
        classes.clear();
        if self.is_empty() {
            classes.extend(open);
            classes.sort_unstable();
            classes.dedup();
            return;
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
            classes.extend(
                self.prefill_classes()
                    .filter(|class| self.of(class).iter().any(|&listed| marks.has(listed))),
            );
        }
    }

    /// Replaces ascending prefill classes with their partner decode classes in ascending
    /// order. Without a table the input stays unchanged.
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

/// A subset of each prefill class's partners in [`PairTable`]. By default none go first.
/// With a table, [`Engine::decide_pair`] first tries prefills with an open first partner
/// and only their first partners. A prefill picker's decline stands. If the prefill
/// stages reject all such prefills, the request waits if the admission limit alone
/// blocks any of them. Otherwise that rejection allows the decision to consider
/// all open partners, as when no first partner is open.
#[derive(Clone, Copy, Debug, Default)]
pub struct FirstPartners<'a> {
    lists: PairTable<'a>,
}

impl<'a> FirstPartners<'a> {
    /// Borrows the slices in [`PairTable::new`] layout without checking them.
    /// Use [`Self::within`] because the class numbers belong to the full table.
    pub const fn new(ends: &'a [u32], classes: &'a [u32]) -> Self {
        Self {
            lists: PairTable::new(ends, classes),
        }
    }

    /// Returns the original list, empty for class 0 or a missing list.
    pub(crate) fn of(&self, class: u32) -> &'a [u32] {
        match class.checked_sub(1) {
            Some(at) => self.lists.list(at as usize),
            None => &[],
        }
    }

    /// With a table, use the marks left by [`PairTable::partnered`] to list prefill
    /// classes with an open first partner in ascending order and report whether any exist.
    /// Without a table, that pass sets no marks and this returns `false` without reading
    /// first partners or changing `classes`.
    pub(super) fn open(
        &self,
        table: &PairTable<'_>,
        marks: &ClassBits,
        classes: &mut Vec<u32>,
    ) -> bool {
        if table.is_empty() {
            return false;
        }
        classes.clear();
        let open = |class: &u32| self.of(*class).iter().any(|&listed| marks.has(listed));
        classes.extend(self.lists.prefill_classes().filter(open));
        !classes.is_empty()
    }

    /// Reports the first failed check. Apply [`PairTable::validate`]'s layout rules
    /// except for the upper bound on class numbers. A subset can name classes above
    /// its own entry count. Each first partner must pair with its prefill class under
    /// `table`, including the default rule for equal numbers. The default
    /// [`FirstPartners`] passes for every table.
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
    /// Starts with empty affinity columns, no signal cells and the defaults for
    /// [`PairTable`] and [`FirstPartners`]. Assign optional inputs as in
    /// `let mut pools = PairPools::of(prefills, decodes); pools.table = table;`.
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

    /// Keep each pool with its own phase, draws, affinity column and signal cells.
    /// Pool positions would index the wrong cells on the request, and its named rows
    /// index neither pool. Returns `None` for a nonempty column of the wrong length.
    ///
    /// Stages see only their side's ring positions in [`RequestFacts::ring_positions`].
    /// Decode uses [`RequestFacts::decode_ring_positions`] when supplied. Neither side
    /// forwards the separate list.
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
