//! Build-time filter partition and scorer weight shares for one [`Profile`].

use std::{ops::Deref, slice::Iter};

use super::{Engine, Filter, Profile};

/// Per-profile stage metadata: `(hard_count, interleaved_indices, non_unit_shares)`.
#[derive(Debug)]
pub(super) struct StagePlan(usize, Option<Box<[u32]>>, Option<Box<[f32]>>);

static EMPTY: StagePlan = StagePlan(0, None, None);

impl StagePlan {
    pub(super) fn of(profile: &Profile) -> Self {
        let (mut hard, mut split, mut soft) = (profile.filters.len(), Vec::new(), Vec::new());
        for (at, f) in profile.filters.iter().enumerate() {
            let i = at as u32;
            match (f.soft(), split.is_empty()) {
                (true, true) => hard = hard.min(at),
                (true, false) => soft.push(i),
                (false, false) => split.push(i),
                (false, true) if hard < at => {
                    split.extend((0..hard as u32).chain([i]));
                    soft.extend(hard as u32..i);
                }
                (false, true) => {}
            }
        }
        let split = (!split.is_empty()).then(|| {
            hard = split.len();
            split.extend_from_slice(&soft);
            split.into_boxed_slice()
        });
        let s = profile.scorers.as_slice();
        let sole = matches!(s, [w] if w.weight > 0.0 && w.sole_share() == 1.0);
        let shares = (!s.is_empty() && !sole).then(|| {
            let t: f32 = s.iter().map(|w| w.weight).sum();
            let n = if t > 0.0 { 1.0 / t } else { 1.0 };
            s.iter().map(|w| w.weight * n).collect()
        });
        Self(hard, split, shares)
    }

    #[cfg(feature = "in-process")]
    pub(super) fn same_as(&self, o: &Self) -> bool {
        let a = self.2.as_deref().unwrap_or(&[]);
        let b = o.2.as_deref().unwrap_or(&[]);
        let eq = |(&x, &y): (&f32, &f32)| x.to_bits() == y.to_bits();
        (self.0, &self.1, self.2.is_some(), a.len()) == (o.0, &o.1, o.2.is_some(), b.len())
            && a.iter().zip(b).all(eq)
    }
}

/// A [`Profile`] paired with its precomputed [`StagePlan`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Planned<'a>(&'a Profile, &'a StagePlan);

impl Deref for Planned<'_> {
    type Target = Profile;
    fn deref(&self) -> &Profile {
        self.0
    }
}

type FilterSlices<'a> = (&'a [Box<dyn Filter>], &'a [Box<dyn Filter>]);

impl<'a> Planned<'a> {
    pub(super) const fn new(profile: &'a Profile, plan: &'a StagePlan) -> Self {
        Self(profile, plan)
    }
    #[inline(always)]
    pub(super) fn shares(self) -> &'a [f32] {
        let unit = &[1.0][..usize::from(!self.0.scorers.is_empty())];
        self.1 .2.as_deref().unwrap_or(unit)
    }
    pub(super) const fn sole_unit(self) -> bool {
        self.1 .2.is_none()
    }
    #[inline(always)]
    pub(super) fn filter_parts(self) -> Result<FilterSlices<'a>, (&'a [u32], &'a [u32])> {
        match &self.1 .1 {
            None => Ok(self.0.filters.split_at(self.1 .0)),
            Some(o) => Err(o.split_at(self.1 .0)),
        }
    }
    #[inline(always)]
    pub(super) fn hard_filters(self) -> HardFilters<'a> {
        match &self.1 .1 {
            None => HardFilters::Slice(self.0.filters[..self.1 .0].iter()),
            Some(o) => HardFilters::Indexed(&self.0.filters, o[..self.1 .0].iter()),
        }
    }
}

/// Hard-filter iterator over a profile's filters in spec order.
#[derive(Clone)]
pub(super) enum HardFilters<'a> {
    Slice(Iter<'a, Box<dyn Filter>>),
    Indexed(&'a [Box<dyn Filter>], Iter<'a, u32>),
}

impl<'a> Iterator for HardFilters<'a> {
    type Item = &'a dyn Filter;
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Slice(iter) => iter.next().map(Box::as_ref),
            Self::Indexed(filters, indices) => indices.next().map(|&i| &*filters[i as usize]),
        }
    }
}

impl Engine {
    pub(super) fn planned(&self, i: u16) -> Option<Planned<'_>> {
        let at = usize::from(i);
        Some(Planned::new(self.profiles.get(at)?, self.plans.get(at)?))
    }
    #[inline(always)]
    pub(super) fn planned_at(&self, i: u16) -> Planned<'_> {
        let at = usize::from(i);
        Planned::new(&self.profiles[at], self.plans.get(at).unwrap_or(&EMPTY))
    }
}
