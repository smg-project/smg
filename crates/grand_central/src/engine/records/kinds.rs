use std::cmp::Reverse;

use super::HeldPlaces;
use crate::engine::demands::{DemandFacts, Demands, UnmetDemand};

/// One bit per kind. Lists with more kinds fall back to judging individual rows.
const MOST: usize = u64::BITS as usize;

pub(super) type Stated = (bool, DemandFacts);
type Suffix = (u64, u32, u32, u64);

#[derive(Debug)]
pub(super) struct Kinds {
    stated: Box<[Stated]>,
    of_row: Box<[u8]>,
    places: Box<[u32]>,
    ends: Box<[u32]>,
    keys: Box<[u64]>,
    suffixes: Box<[Suffix]>,
    suffix_places: Box<[u32]>,
}

impl Kinds {
    /// `key_of` must match the rotation key a pass computes over those rows in the supplied order.
    /// Empty, single-kind and over-`MOST`-kind lists return `None`.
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
            suffixes: Box::default(),
            suffix_places: Box::default(),
        };
        let keys = (0..kinds.stated.len()).map(|kind| key_of(kinds.places_of(kind)));
        let keys: Box<[u64]> = keys.collect();
        kinds.keys = keys;
        if kinds.stated.len() > 2 && kinds.stated.iter().any(|&(_, f)| f.window != 0) {
            (kinds.suffixes, kinds.suffix_places) = kinds.window_suffixes(rows, &key_of);
        }
        Some(kinds)
    }

    /// Order and failure must agree with the row walk in
    /// [`PoolRecords::meeting`](super::PoolRecords::meeting); returns the last in [`UnmetDemand`]
    /// order among first failures.
    pub(super) fn meeting(
        &self,
        demands: Demands,
        among: Option<&[u32]>,
        kept: &mut Vec<u32>,
    ) -> Option<UnmetDemand> {
        let Some(among) = among else {
            let (meet, unmet) = self.judged(demands);
            if unmet.is_none() {
                kept.extend(0..self.of_row.len() as u32);
            } else if meet.is_power_of_two() {
                kept.extend_from_slice(self.places_of(meet.trailing_zeros() as usize));
            } else if meet != 0 {
                match self.suffix_of(meet) {
                    Some(p) => kept.extend_from_slice(p),
                    None => self.keep_several(meet, kept),
                }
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
        if let Some(lent) = unmet.and_then(|_| self.suffix_of(meet)) {
            return (unmet, Some(HeldPlaces::Lent(lent)));
        }
        let mut kept = Vec::with_capacity(self.of_row.len());
        self.keep_several(meet, &mut kept);
        (unmet, Some(HeldPlaces::Own(kept)))
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(super) fn lent(&self, demands: Demands) -> Option<(Option<UnmetDemand>, Option<&[u32]>)> {
        let (meet, unmet) = self.judged(demands);
        match (unmet, meet) {
            (None, _) => Some((None, None)),
            (Some(_), 0) => Some((unmet, None)),
            (_, m) if m.is_power_of_two() => {
                Some((unmet, Some(self.places_of(m.trailing_zeros() as usize))))
            }
            (_, m) => self.suffix_of(m).map(|p| (unmet, Some(p))),
        }
    }

    fn window_suffixes(
        &self,
        rows: usize,
        key_of: &impl Fn(&[u32]) -> u64,
    ) -> (Box<[Suffix]>, Box<[u32]>) {
        let (len, all, cap) = (
            self.stated.len(),
            u64::MAX >> (MOST - self.stated.len()),
            rows.saturating_mul(4),
        );
        let (mut out, mut places, mut cur) = (Vec::<Suffix>::new(), Vec::new(), Vec::new());
        let win = |k: usize| match self.stated[k].1.window {
            0 => u32::MAX,
            w => w,
        };
        let same = |a: Stated, b: Stated, by_rt: bool| {
            if by_rt {
                a.1.runtime == b.1.runtime
            } else {
                a.0 == b.0 && DemandFacts { window: 0, ..a.1 } == DemandFacts { window: 0, ..b.1 }
            }
        };
        for by_rt in [true, false] {
            let mut seen = 0u64;
            for i in 0..len {
                if (seen >> i) & 1 != 0 {
                    continue;
                }
                let mut grp: Vec<usize> = (i..len)
                    .filter(|&j| same(self.stated[i], self.stated[j], by_rt))
                    .collect();
                grp.iter().for_each(|&j| seen |= 1u64 << j);
                if grp.len() < 2 {
                    continue;
                }
                grp.sort_unstable_by_key(|&k| Reverse(win(k)));
                let (mut mask, mut at) = (0u64, 0);
                while at < grp.len() {
                    let w = win(grp[at]);
                    while at < grp.len() && win(grp[at]) == w {
                        mask |= 1u64 << grp[at];
                        at += 1;
                    }
                    if mask == all {
                        break;
                    }
                    if mask.is_power_of_two() || out.iter().any(|&(m, ..)| m == mask) {
                        continue;
                    }
                    cur.clear();
                    self.keep_rows(mask, &mut cur);
                    if places.len() + cur.len() > cap {
                        break;
                    }
                    let s = places.len() as u32;
                    places.extend_from_slice(&cur);
                    out.push((mask, s, places.len() as u32, key_of(&cur)));
                }
            }
        }
        (out.into(), places.into())
    }

    #[inline]
    fn suffix_of(&self, meet: u64) -> Option<&[u32]> {
        let &(_, s, e, _) = self.suffixes.iter().find(|&&(m, ..)| m == meet)?;
        self.suffix_places.get(s as usize..e as usize)
    }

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
    fn keep_rows(&self, meet: u64, kept: &mut Vec<u32>) {
        let rows = (0u32..).zip(&self.of_row);
        let met = rows.filter(|&(_, &kind)| (meet >> kind) & 1 != 0);
        kept.extend(met.map(|(place, _)| place));
    }

    #[inline(always)]
    fn keep_several(&self, meet: u64, kept: &mut Vec<u32>) {
        #[cfg(test)]
        KEEP_SEVERAL_ROW_VISITS.with(|n| n.set(n.get() + self.of_row.len()));
        self.keep_rows(meet, kept);
    }

    /// Returns the key only for all rows of exactly one kind in list order, or a lent multi-kind
    /// slice; other slices must match in full even when their lengths agree.
    #[inline]
    pub(super) fn key_at(&self, places: &[u32]) -> Option<u64> {
        let kind = usize::from(*self.of_row.get(*places.first()? as usize)?);
        let own = self.places_of(kind);
        if !std::ptr::eq(own, places) && own != places {
            let hit = |&&(_, s, e, _): &&Suffix| {
                self.suffix_places
                    .get(s as usize..e as usize)
                    .is_some_and(|p| std::ptr::eq(p, places))
            };
            return self.suffixes.iter().find(hit).map(|&(_, _, _, k)| k);
        }
        self.keys.get(kind).copied()
    }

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

#[cfg(test)]
thread_local! {
    static KEEP_SEVERAL_ROW_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_row_visits() -> usize {
    KEEP_SEVERAL_ROW_VISITS.with(|n| n.replace(0))
}
