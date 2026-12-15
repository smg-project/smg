//! The caller decides which workers pair. [`PartnerClasses`] groups them by partner list.

use rustc_hash::FxHashMap;

use super::{FirstPartners, PairTable};

/// Each side's classes start at `1` in order of first appearance. Class `0` means no partner.
/// Copy the classes in list order into each worker's
/// [`Candidate::pair_class`](super::super::view::Candidate::pair_class) and use the matching
/// [`Self::table`] and [`Self::first`] for the decision.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartnerClasses {
    prefills: Box<[u32]>,
    decodes: Box<[u32]>,
    ends: Box<[u32]>,
    listed: Box<[u32]>,
    first_ends: Box<[u32]>,
    first_listed: Box<[u32]>,
    one_pair: bool,
}

impl PartnerClasses {
    /// Supply one list per prefill, in prefill order, with each partner's zero-based decode
    /// index once, in ascending order. Indices at or above `decodes` name no partner.
    /// Prefills with identical lists share a class, as do decodes named by the same prefills.
    /// Every nonzero decode class appears in the table, which passes [`PairTable::validate`].
    ///
    /// Run once per membership change, never per request. This allocates memory and
    /// the work grows with the number of pairs.
    pub fn number<'p>(decodes: usize, partners: impl IntoIterator<Item = &'p [u32]>) -> Self {
        Self::number_first(decodes, partners.into_iter().map(|list| (list, &[][..])))
    }

    /// As in [`Self::number`], with a second ascending list per prefill for first partners.
    /// Only indices in the partner list count as first partners.
    ///
    /// Prefills with partners share a class if both input lists match. Decodes share a
    /// class when the same prefill classes name them and the same subset names them first.
    /// First partners thus cover whole decode classes in the table ([`FirstPartners::within`]).
    /// If every prefill lists all its partners first, none takes precedence and
    /// [`Self::first`] is empty.
    pub fn number_first<'p>(
        decodes: usize,
        partners: impl IntoIterator<Item = (&'p [u32], &'p [u32])>,
    ) -> Self {
        let mut by_list: FxHashMap<(&'p [u32], &'p [u32]), u32> = FxHashMap::default();
        let mut lists: Vec<(&'p [u32], &'p [u32])> = Vec::new();
        let prefills: Box<[u32]> = partners
            .into_iter()
            .map(|both| {
                if !both.0.iter().any(|&place| (place as usize) < decodes) {
                    return 0;
                }
                *by_list.entry(both).or_insert_with(|| {
                    lists.push(both);
                    lists.len() as u32
                })
            })
            .collect();
        let held = |list: &'p [u32]| list.iter().map(|&place| place as usize);
        let mut starts = vec![0usize; decodes + 1];
        for place in lists.iter().flat_map(|both| held(both.0)) {
            if let Some(count) = starts.get_mut(place + 1).filter(|_| place < decodes) {
                *count += 1;
            }
        }
        for at in 0..decodes {
            starts[at + 1] += starts[at];
        }
        let mut named_by = vec![0u32; starts[decodes]];
        let mut filled = starts.clone();
        // Visiting classes in order gives each decode a sorted key without a separate sort.
        for (class, (list, first)) in (1u32..).zip(&lists) {
            for place in held(list).filter(|&place| place < decodes) {
                let goes_first = first.binary_search(&(place as u32)).is_ok();
                named_by[filled[place]] = class << 1 | u32::from(goes_first);
                filled[place] += 1;
            }
        }
        let mut by_names: FxHashMap<&[u32], u32> = FxHashMap::default();
        let decode_classes: Box<[u32]> = (0..decodes)
            .map(|at| {
                let names = &named_by[starts[at]..starts[at + 1]];
                if names.is_empty() {
                    return 0;
                }
                let next = by_names.len() as u32 + 1;
                *by_names.entry(names).or_insert(next)
            })
            .collect();
        let mut ends = Vec::with_capacity(lists.len());
        let mut listed: Vec<u32> = Vec::new();
        for (list, _) in &lists {
            let from = listed.len();
            listed.extend(
                held(list)
                    .filter(|&place| place < decodes)
                    .map(|place| decode_classes[place]),
            );
            listed[from..].sort_unstable();
            let mut kept = from;
            for at in from..listed.len() {
                if at == from || listed[at] != listed[kept - 1] {
                    listed[kept] = listed[at];
                    kept += 1;
                }
            }
            listed.truncate(kept);
            ends.push(listed.len() as u32);
        }
        let (mut first_ends, mut first_listed) = (Vec::new(), Vec::new());
        if lists.iter().any(|(_, first)| !first.is_empty()) {
            for (list, first) in &lists {
                let partner = |place: &usize| list.binary_search(&(*place as u32)).is_ok();
                let own = held(first).filter(|place| *place < decodes && partner(place));
                let mut classes: Vec<u32> = own.map(|place| decode_classes[place]).collect();
                classes.sort_unstable();
                classes.dedup();
                first_listed.extend(classes);
                first_ends.push(first_listed.len() as u32);
            }
            if first_listed == listed {
                first_ends.clear();
                first_listed.clear();
            }
        }
        Self {
            prefills,
            decodes: decode_classes,
            ends: ends.into(),
            listed: listed.into(),
            first_ends: first_ends.into(),
            first_listed: first_listed.into(),
            one_pair: false,
        }
        .with_its_word()
    }

    /// Supply classes in worker order, numbered as in [`Self::number_first`]. Every nonzero
    /// decode class must occur in the table. Use the [`PairTable::new`] layout for both
    /// tables. First partners must be whole classes from the corresponding partner list.
    /// Leave both first-partner slices empty when no pair takes precedence.
    #[must_use]
    pub(crate) fn derived(
        prefills: Box<[u32]>,
        decodes: Box<[u32]>,
        [ends, listed]: [Box<[u32]>; 2],
        [first_ends, first_listed]: [Box<[u32]>; 2],
    ) -> Self {
        Self {
            prefills,
            decodes,
            ends,
            listed,
            first_ends,
            first_listed,
            one_pair: false,
        }
        .with_its_word()
    }

    /// Cache the one-pair test once per membership so requests need no scan for this test.
    fn with_its_word(mut self) -> Self {
        let whole = |classes: &[u32]| {
            let first = classes.first().copied().unwrap_or(0);
            first != 0 && classes.iter().all(|&class| class == first)
        };
        self.one_pair = whole(&self.prefills)
            && whole(&self.decodes)
            && self.pairs(0, 0)
            && !self.pairs_first(0, 0);
        self
    }

    /// Each full list must be nonempty and all its rows must share one nonzero class.
    /// The two classes must pair without priority. Returns `false` if either requested
    /// length exceeds its class list because the extra rows have no class.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn one_pair_over(&self, prefills: usize, decodes: usize) -> bool {
        self.one_pair && self.prefills.len() >= prefills && self.decodes.len() >= decodes
    }

    /// Each prefill's class, in the prefill list's order.
    #[must_use]
    pub fn prefills(&self) -> &[u32] {
        &self.prefills
    }

    /// Each decode's class, in the decode list's order.
    #[must_use]
    pub fn decodes(&self) -> &[u32] {
        &self.decodes
    }

    /// The table for [`PairPools::table`](super::PairPools::table).
    #[must_use]
    pub fn table(&self) -> PairTable<'_> {
        PairTable::new(&self.ends, &self.listed)
    }

    /// Supplies [`PairPools::first`](super::PairPools::first), with no entries if no
    /// partner goes first.
    #[must_use]
    pub fn first(&self) -> FirstPartners<'_> {
        FirstPartners::new(&self.first_ends, &self.first_listed)
    }

    /// Whether the workers at these list indices pair. Out-of-bounds indices return `false`.
    #[must_use]
    pub fn pairs(&self, prefill: usize, decode: usize) -> bool {
        let (Some(class), Some(&partner)) = (self.prefills.get(prefill), self.decodes.get(decode))
        else {
            return false;
        };
        partner != 0 && self.table().of(class).contains(&partner)
    }

    /// Tests list indices against [`Self::first`]. Returns `false` if either index is out of
    /// bounds or no partner goes first.
    #[must_use]
    pub fn pairs_first(&self, prefill: usize, decode: usize) -> bool {
        let (Some(&class), Some(&partner)) = (self.prefills.get(prefill), self.decodes.get(decode))
        else {
            return false;
        };
        partner != 0 && self.first().of(class).contains(&partner)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/pair_classes/tests.rs"]
mod tests;
