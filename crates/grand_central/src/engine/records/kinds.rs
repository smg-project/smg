//! Workers registered alike share the facts used to check hard demands. Grouping the fixed
//! records once per list lets [`Kinds::meeting`] judge each represented kind once.

use super::HeldPlaces;
use crate::engine::demands::{DemandFacts, Demands, UnmetDemand};

/// One bit per kind. Lists with more kinds fall back to judging individual rows.
const MOST: usize = u64::BITS as usize;

/// The row's vision bit and the demand facts supplied alongside it.
pub(super) type Stated = (bool, DemandFacts);

/// Workers with equal [`Stated`] values form one kind, numbered by first appearance.
#[derive(Debug)]
pub(super) struct Kinds {
    stated: Box<[Stated]>,
    /// Each row's kind, by its place in the list.
    of_row: Box<[u8]>,
    /// The places of each kind's rows, ascending, one kind behind another.
    places: Box<[u32]>,
    /// Where each kind's places end in `places`.
    ends: Box<[u32]>,
    keys: Box<[u64]>,
}

impl Kinds {
    /// `stated_at` supplies each place's fixed facts. Called once per kind, `key_of` must
    /// match the rotation key a pass computes over those rows in the supplied order.
    ///
    /// Empty and single-kind lists return `None` without allocating. Lists with more than
    /// `MOST` kinds also return `None`.
    pub(super) fn of(
        rows: usize,
        stated_at: impl Fn(usize) -> Stated,
        key_of: impl Fn(&[u32]) -> u64,
    ) -> Option<Self> {
        if rows == 0 {
            return None;
        }
        let first = stated_at(0);
        let second = (1..rows).find(|&place| stated_at(place) != first)?;
        let mut stated = vec![first];
        let mut of_row = vec![0u8; rows];
        for (place, kind_of) in of_row.iter_mut().enumerate().skip(second) {
            let row = stated_at(place);
            let kind = match stated.iter().position(|kind| *kind == row) {
                Some(kind) => kind,
                None if stated.len() == MOST => return None,
                None => {
                    stated.push(row);
                    stated.len() - 1
                }
            };
            *kind_of = kind as u8;
        }
        let mut next = vec![0u32; stated.len()];
        for &kind in &of_row {
            if let Some(count) = next.get_mut(usize::from(kind)) {
                *count += 1;
            }
        }
        let mut start = 0;
        for count in &mut next {
            let held = *count;
            *count = start;
            start += held;
        }
        // Filling in list order keeps each kind's places ascending and turns starts into ends.
        let mut places = vec![0u32; rows];
        for (place, &kind) in (0u32..).zip(&of_row) {
            let Some(at) = next.get_mut(usize::from(kind)) else {
                continue;
            };
            if let Some(slot) = places.get_mut(*at as usize) {
                *slot = place;
            }
            *at += 1;
        }
        let mut kinds = Self {
            stated: stated.into(),
            of_row: of_row.into(),
            places: places.into(),
            ends: next.into(),
            keys: Box::default(),
        };
        let keys = (0..kinds.stated.len()).map(|kind| key_of(kinds.places_of(kind)));
        let keys: Box<[u64]> = keys.collect();
        kinds.keys = keys;
        Some(kinds)
    }

    /// Append matching places to `kept`. Order and failure must agree with the row walk in
    /// [`PoolRecords::meeting`](super::PoolRecords::meeting). Return the last in [`UnmetDemand`]
    /// order among the first failures of the kinds judged, or `None` if none failed.
    ///
    /// With `among`, preserve its order, skip unknown places and judge a kind only at its
    /// first valid occurrence. Otherwise use list order and judge every kind.
    pub(super) fn meeting(
        &self,
        demands: Demands,
        among: Option<&[u32]>,
        kept: &mut Vec<u32>,
    ) -> Option<UnmetDemand> {
        let Some(among) = among else {
            let (meet, unmet) = self.judged(demands);
            if meet.is_power_of_two() {
                kept.extend_from_slice(self.places_of(meet.trailing_zeros() as usize));
            } else if meet != 0 {
                self.keep_several(meet, kept);
            }
            return unmet;
        };
        let mut meet = 0u64;
        let mut unmet = None;
        let mut judged = 0u64;
        for &place in among {
            let Some(&kind) = self.of_row.get(place as usize) else {
                continue;
            };
            let bit = 1u64 << kind;
            if judged & bit == 0 {
                judged |= bit;
                let Some(&(vision, facts)) = self.stated.get(usize::from(kind)) else {
                    continue;
                };
                match demands.unmet_by(vision, facts) {
                    None => meet |= bit,
                    failed => unmet = unmet.max(failed),
                }
            }
            if meet & bit != 0 {
                kept.push(place);
            }
        }
        unmet
    }

    /// As [`Self::meeting`] over the whole list. A sole matching kind lends its slice without
    /// allocation, copies or writes. For several matches the caller owns a buffer sized for
    /// the list. If no kind matches, the places are `None`.
    pub(super) fn held_to(
        &self,
        demands: Demands,
    ) -> (Option<UnmetDemand>, Option<HeldPlaces<'_>>) {
        let (meet, unmet) = self.judged(demands);
        if meet == 0 {
            return (unmet, None);
        }
        if meet.is_power_of_two() {
            let alone = self.places_of(meet.trailing_zeros() as usize);
            debug_assert!(!alone.is_empty(), "each kind holds a row");
            return (unmet, Some(HeldPlaces::Lent(alone)));
        }
        let mut kept = Vec::with_capacity(self.of_row.len());
        self.keep_several(meet, &mut kept);
        (unmet, Some(HeldPlaces::Own(kept)))
    }

    /// The bit for each matching kind and the failure from [`Self::meeting`] over all kinds.
    #[inline(always)]
    fn judged(&self, demands: Demands) -> (u64, Option<UnmetDemand>) {
        let mut meet = 0u64;
        let mut unmet = None;
        for (kind, &(vision, facts)) in self.stated.iter().enumerate() {
            match demands.unmet_by(vision, facts) {
                None => meet |= 1 << kind,
                failed => unmet = unmet.max(failed),
            }
        }
        (meet, unmet)
    }

    #[inline(always)]
    fn keep_several(&self, meet: u64, kept: &mut Vec<u32>) {
        let rows = (0u32..).zip(&self.of_row);
        let met = rows.filter(|&(_, &kind)| (meet >> kind) & 1 != 0);
        kept.extend(met.map(|(place, _)| place));
    }

    /// Return the cached rotation key only for all rows of exactly one kind in list order.
    /// A slice lent by [`Self::held_to`] needs no element comparison. Other slices must match
    /// in full, even when their lengths agree. Look up the key at rotation time to keep it
    /// out of demand checks that do not need it.
    #[inline]
    pub(super) fn key_at(&self, places: &[u32]) -> Option<u64> {
        let kind = usize::from(*self.of_row.get(*places.first()? as usize)?);
        let own = self.places_of(kind);
        if !std::ptr::eq(own, places) && own != places {
            return None;
        }
        self.keys.get(kind).copied()
    }

    /// An unknown kind yields an empty slice.
    fn places_of(&self, kind: usize) -> &[u32] {
        let before = kind.checked_sub(1).and_then(|before| self.ends.get(before));
        let start = before.copied().unwrap_or(0) as usize;
        let end = self.ends.get(kind).copied().unwrap_or(0) as usize;
        self.places.get(start..end).unwrap_or_default()
    }

    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.stated.len()
    }
}
