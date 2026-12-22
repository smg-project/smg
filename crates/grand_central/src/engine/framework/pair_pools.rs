use rustc_hash::FxHashMap;

#[cfg(doc)]
use super::Engine;
use super::{
    column_fits, debug_assert_cells, debug_assert_indexed, pair_classes::PartnerClasses, ClassBits,
};
use crate::{
    engine::{
        decision::PairSide,
        view::{AffinityFacts, Candidate, Phase, RequestFacts, WorkerId},
    },
    load::signals::SignalCells,
    Draw,
};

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
    pub(crate) classes: Option<&'a PartnerClasses>,
}

/// Maps each prefill class to its partner decode classes.
#[derive(Clone, Copy, Debug, Default)]
pub struct PairTable<'a> {
    ends: &'a [u32],
    classes: &'a [u32],
}

#[inline]
pub(super) fn dedup_key(classes: &mut Vec<u32>) -> u32 {
    classes.sort_unstable();
    let (mut last, mut hash) = (None, 0x811c_9dc5_u32);
    classes.retain(|&class| {
        let keep = last.replace(class) != Some(class);
        if keep {
            hash = (hash ^ class).wrapping_mul(0x0100_0193);
        }
        keep
    });
    last.map_or(0, |_| hash.max(1))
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

    #[inline]
    pub(super) fn open(&self, marks: &ClassBits, classes: &mut Vec<u32>) -> u32 {
        classes.clear();
        if self.is_empty() {
            return 0;
        }
        extend_key(
            classes,
            self.prefill_classes()
                .filter(|class| self.of(class).iter().any(|&listed| marks.has(listed))),
        )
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
            return dedup_key(classes);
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

    pub(super) const fn is_empty(&self) -> bool {
        self.lists.classes.is_empty()
    }

    pub(super) fn listed(&self, width: usize, marks: &mut ClassBits) {
        #[cfg(test)]
        FIRST_LISTED_BUILDS.with(|n| n.set(n.get() + 1));
        marks.reset(width);
        for class in self
            .lists
            .prefill_classes()
            .flat_map(|c| self.of(c).iter().copied())
        {
            if class != 0 && (class as usize) < width {
                marks.insert(class);
            }
        }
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

    #[inline]
    pub(super) fn decode_width(&self) -> usize {
        if self.table.is_empty() {
            0
        } else if let Some(classes) = self.classes {
            classes.decode_width()
        } else {
            self.table.width()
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

#[cfg(test)]
thread_local! {
    static FIRST_LISTED_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_first_listed_builds() -> usize {
    FIRST_LISTED_BUILDS.with(|count| count.replace(0))
}
