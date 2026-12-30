use std::sync::Arc;

use arc_swap::ArcSwapOption;
use parking_lot::Mutex;

use super::HeldPlaces;
use crate::engine::{
    demands::{DemandFacts, Demands, UnmetDemand},
    view::{EngineIndex, MaskDigest, ProjectedEngines},
};

/// One bit per kind. Lists with more kinds fall back to judging individual rows.
const MOST: usize = u64::BITS as usize;

const MAX_MULTI_CUTS: usize = 64;

pub(super) type Stated = (bool, DemandFacts);

#[derive(Debug)]
struct MultiCut {
    meet: u64,
    places: Arc<[u32]>,
    digest: MaskDigest,
}

#[derive(Debug)]
pub(super) struct Kinds {
    stated: Box<[Stated]>,
    of_row: Box<[u8]>,
    places: Box<[u32]>,
    ends: Box<[u32]>,
    keys: Box<[u64]>,
    digests: Box<[MaskDigest]>,
    engines: Box<[ProjectedEngines]>,
    multi: ArcSwapOption<Vec<MultiCut>>,
    multi_lock: Mutex<()>,
}

pub(super) type CachedKindCut<'a> = (HeldPlaces<'a>, MaskDigest, Option<EngineIndex<'a>>);

impl Kinds {
    /// `key_of` must match the rotation key a pass computes over those rows in the supplied order.
    /// Empty, single-kind and over-`MOST`-kind lists return `None`.
    pub(super) fn of(
        rows: usize,
        stated_at: impl Fn(usize) -> Stated,
        key_of: impl Fn(&[u32]) -> u64,
        digest_of: impl Fn(&[u32]) -> MaskDigest,
        engines_of: impl Fn(&[u32]) -> Option<ProjectedEngines>,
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
            digests: Box::default(),
            engines: Box::default(),
            multi: ArcSwapOption::empty(),
            multi_lock: Mutex::new(()),
        };
        let keys: Box<[u64]> = (0..kinds.stated.len())
            .map(|kind| key_of(kinds.places_of(kind)))
            .collect();
        let digests: Box<[MaskDigest]> = (0..kinds.stated.len())
            .map(|kind| digest_of(kinds.places_of(kind)))
            .collect();
        kinds.keys = keys;
        kinds.digests = digests;
        let built: Option<Vec<ProjectedEngines>> = (0..kinds.stated.len())
            .map(|kind| engines_of(kinds.places_of(kind)))
            .collect();
        if let Some(engines) = built {
            kinds.engines = engines.into();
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

    #[inline]
    fn digest_for_mask(&self, mut meet: u64) -> MaskDigest {
        let mut total = MaskDigest::EMPTY;
        while meet != 0 {
            let kind = meet.trailing_zeros() as usize;
            meet &= meet - 1;
            if let Some(&digest) = self.digests.get(kind) {
                total.add_digest(digest);
            }
        }
        total
    }

    #[inline]
    fn engines_for_mask(&self, meet: u64) -> Option<EngineIndex<'_>> {
        if self.engines.is_empty() || meet == 0 {
            return None;
        }
        if meet.is_power_of_two() {
            self.engines
                .get(meet.trailing_zeros() as usize)
                .map(EngineIndex::Single)
        } else {
            Some(EngineIndex::KindMask {
                engines: &self.engines,
                meet,
            })
        }
    }

    /// Like [`Self::held_to`], caching multi-kind cuts and composing published per-kind digests
    /// and engine views without scanning workers under `multi_lock`.
    #[cold]
    #[inline(never)]
    pub(super) fn held_to_cached(
        &self,
        demands: Demands,
    ) -> (Option<UnmetDemand>, Option<CachedKindCut<'_>>) {
        let (meet, unmet) = self.judged(demands);
        if meet == 0 || unmet.is_none() {
            return (unmet, None);
        }
        if meet.is_power_of_two() {
            let kind = meet.trailing_zeros() as usize;
            let alone = self.places_of(kind);
            debug_assert!(!alone.is_empty(), "each kind holds a row");
            let digest = self.digests.get(kind).copied().unwrap_or(MaskDigest::EMPTY);
            let engines = self.engines.get(kind).map(EngineIndex::Single);
            return (unmet, Some((HeldPlaces::Lent(alone), digest, engines)));
        }
        let engines = self.engines_for_mask(meet);
        if let Some(cached) = self.multi.load().as_deref() {
            if let Some(cut) = cached.iter().find(|cut| cut.meet == meet) {
                return (
                    unmet,
                    Some((
                        HeldPlaces::Shared(Arc::clone(&cut.places)),
                        cut.digest,
                        engines,
                    )),
                );
            }
            if cached.len() >= MAX_MULTI_CUTS {
                let mut kept = Vec::with_capacity(self.of_row.len());
                self.keep_several(meet, &mut kept);
                return (
                    unmet,
                    Some((HeldPlaces::Own(kept), self.digest_for_mask(meet), engines)),
                );
            }
        }
        let digest = self.digest_for_mask(meet);
        let mut kept = Vec::with_capacity(self.of_row.len());
        self.keep_several(meet, &mut kept);
        (
            unmet,
            Some((self.cache_multi(meet, kept, digest), digest, engines)),
        )
    }

    #[cold]
    #[inline(never)]
    fn cache_multi(&self, meet: u64, kept: Vec<u32>, digest: MaskDigest) -> HeldPlaces<'_> {
        let _guard = self.multi_lock.lock();
        let existing = self.multi.load();
        if let Some(cached) = existing.as_deref() {
            if let Some(cut) = cached.iter().find(|cut| cut.meet == meet) {
                return HeldPlaces::Shared(Arc::clone(&cut.places));
            }
            if cached.len() >= MAX_MULTI_CUTS {
                return HeldPlaces::Own(kept);
            }
        }
        let places: Arc<[u32]> = Arc::from(kept);
        let mut next = existing
            .as_deref()
            .map(|cuts| {
                cuts.iter()
                    .map(|cut| MultiCut {
                        meet: cut.meet,
                        places: Arc::clone(&cut.places),
                        digest: cut.digest,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        next.push(MultiCut {
            meet,
            places: Arc::clone(&places),
            digest,
        });
        self.multi.store(Some(Arc::new(next)));
        HeldPlaces::Shared(places)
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
    fn keep_several(&self, meet: u64, kept: &mut Vec<u32>) {
        let rows = (0u32..).zip(&self.of_row);
        let met = rows.filter(|&(_, &kind)| (meet >> kind) & 1 != 0);
        kept.extend(met.map(|(place, _)| place));
    }

    /// Returns the key only for all rows of exactly one kind in list order; other slices must match
    /// in full even when their lengths agree.
    #[inline]
    pub(super) fn key_at(&self, places: &[u32]) -> Option<u64> {
        let kind = usize::from(*self.of_row.get(*places.first()? as usize)?);
        let own = self.places_of(kind);
        if !std::ptr::eq(own, places) && own != places {
            return None;
        }
        self.keys.get(kind).copied()
    }

    /// Returns the published worker-name digest for one kind's full cut or a cached multi-kind cut.
    #[inline]
    pub(super) fn hard_digest_at(&self, places: &[u32]) -> Option<MaskDigest> {
        let kind = usize::from(*self.of_row.get(*places.first()? as usize)?);
        let own = self.places_of(kind);
        if std::ptr::eq(own, places) {
            return self.digests.get(kind).copied();
        }
        if let Some(multi) = self.multi.load().as_deref() {
            if let Some(cut) = multi.iter().find(|cut| {
                std::ptr::eq(cut.places.as_ptr(), places.as_ptr())
                    && cut.places.len() == places.len()
            }) {
                return Some(cut.digest);
            }
        }
        if own == places {
            return self.digests.get(kind).copied();
        }
        None
    }

    /// Returns the composable engine view for one kind's full cut or a cached multi-kind cut.
    #[inline]
    pub(super) fn hard_engines_at(&self, places: &[u32]) -> Option<EngineIndex<'_>> {
        if self.engines.is_empty() {
            return None;
        }
        let kind = usize::from(*self.of_row.get(*places.first()? as usize)?);
        let own = self.places_of(kind);
        if std::ptr::eq(own, places) {
            return self.engines.get(kind).map(EngineIndex::Single);
        }
        if let Some(multi) = self.multi.load().as_deref() {
            if let Some(cut) = multi.iter().find(|cut| {
                std::ptr::eq(cut.places.as_ptr(), places.as_ptr())
                    && cut.places.len() == places.len()
            }) {
                return self.engines_for_mask(cut.meet);
            }
        }
        if own == places {
            return self.engines.get(kind).map(EngineIndex::Single);
        }
        None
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
