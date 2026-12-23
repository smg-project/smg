use std::{ops::Deref, slice::Iter, time::Instant};

use super::{Arc, Candidate, Engine, Filter, Profile, RowTests, WorkerId};
use crate::stages::retired_workers::{Fence, FenceFlag};

/// Per-profile stage metadata: `(hard_count, filter_count, interleaved_indices, non_unit_shares, fence)`.
#[derive(Debug)]
pub(super) struct StagePlan(
    u32,
    u32,
    Option<Box<[u32]>>,
    Option<Box<[f32]>>,
    pub(super) Option<FenceFlag>,
);

impl StagePlan {
    pub(super) fn engine_fences(plans: &[Self]) -> (Option<FenceFlag>, Box<[Option<FenceFlag>]>) {
        let mut fs = plans.iter().filter_map(|p| p.4.as_ref());
        match (fs.next(), fs.next()) {
            (None, _) => (None, Box::default()),
            (Some(one), None) => (Some(Arc::clone(one)), Box::default()),
            (Some(_), Some(_)) => (None, plans.iter().map(|p| p.4.clone()).collect()),
        }
    }

    pub(super) fn of(profile: &Profile) -> Self {
        let len = profile.filters.len();
        assert!(len <= u32::MAX as usize);
        let (mut hard, mut split, mut soft) = (len, Vec::new(), Vec::new());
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
        let mut fs = s.iter().filter_map(|w| w.scorer.fence());
        let f = match (fs.next(), fs.next()) {
            (None, _) => None,
            (Some(one), None) => Some(Arc::clone(one)),
            (Some(_), Some(_)) => Some(Arc::new(Fence::new(""))),
        };
        Self(hard as u32, len as u32, split, shares, f)
    }

    #[inline(always)]
    pub(super) fn fenced(&self) -> bool {
        self.4.as_deref().is_some_and(Fence::is_flagged)
    }

    #[cfg(feature = "in-process")]
    pub(super) fn same_as(&self, o: &Self) -> bool {
        let a = self.3.as_deref().unwrap_or(&[]);
        let b = o.3.as_deref().unwrap_or(&[]);
        (self.0, self.1, &self.2, self.3.is_some(), self.4.is_some())
            == (o.0, o.1, &o.2, o.3.is_some(), o.4.is_some())
            && a.len() == b.len()
            && a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
    }
}

type Prune<'a> = (&'a [Candidate], &'a mut Vec<u32>);

pub(super) enum FilterParts<'a> {
    InOrder(&'a [Box<dyn Filter>], &'a [Box<dyn Filter>]),
    Reordered(&'a [u32], &'a [u32]),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Planned<'a>(&'a Profile, &'a StagePlan);

impl Deref for Planned<'_> {
    type Target = Profile;
    fn deref(&self) -> &Profile {
        self.0
    }
}

impl<'a> Planned<'a> {
    pub(super) const fn new(profile: &'a Profile, plan: &'a StagePlan) -> Self {
        debug_assert!(plan.1 as usize == profile.filters.len(), "stale StagePlan");
        Self(profile, plan)
    }
    #[inline(always)]
    pub(super) fn shares(self) -> &'a [f32] {
        let unit = &[1.0][..usize::from(!self.0.scorers.is_empty())];
        self.1 .3.as_deref().unwrap_or(unit)
    }
    /// True when no scorer exists or a sole scorer has unit share (`combine` handles empty first).
    pub(super) const fn sole_unit(self) -> bool {
        self.1 .3.is_none()
    }
    #[inline(always)]
    fn run(self, check: Option<WorkerId>, prune: Option<Prune<'_>>) -> Option<&'static str> {
        let f = self.1 .4.as_deref().filter(|f| f.is_flagged())?;
        run_fence(self.0, f, check, prune)
    }
    #[inline(always)]
    pub(super) fn fenced(self) -> bool {
        self.1.fenced()
    }
    #[inline(always)]
    pub(super) fn has_retired(self) -> bool {
        self.run(None, None).is_some()
    }
    #[inline(always)]
    pub(super) fn blocks(self, id: WorkerId) -> bool {
        self.run(Some(id), None).is_some()
    }
    #[inline(always)]
    pub(super) fn prune(self, rows: &[Candidate], kept: &mut Vec<u32>) -> Option<&'static str> {
        self.run(None, Some((rows, kept)))
    }
    #[inline(always)]
    pub(super) fn filter_parts(self) -> FilterParts<'a> {
        let hard = self.1 .0 as usize;
        if let Some(o) = &self.1 .2 {
            let (h, s) = o.split_at(hard);
            return FilterParts::Reordered(h, s);
        }
        let (h, s) = self.0.filters.split_at(hard);
        FilterParts::InOrder(h, s)
    }
    #[inline(always)]
    pub(super) fn hard_filters(self) -> HardFilters<'a> {
        let hard = self.1 .0 as usize;
        match &self.1 .2 {
            None => HardFilters::Slice(self.0.filters[..hard].iter()),
            Some(o) => HardFilters::Indexed(&self.0.filters, o[..hard].iter()),
        }
    }
}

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

#[cold]
#[inline(never)]
fn plan_at(plans: &[StagePlan], at: usize) -> &StagePlan {
    &plans[at]
}

#[cold]
#[inline(never)]
fn run_fence(
    p: &Profile,
    flag: &Fence,
    check: Option<WorkerId>,
    mut prune: Option<Prune<'_>>,
) -> Option<&'static str> {
    let now = Instant::now();
    let step = |f: &Fence, p: &mut Option<Prune<'_>>| {
        let g = f.load_live(now)?;
        let a = g.as_deref()?;
        let hit = match (check, p.as_mut()) {
            (Some(id), _) => a.blocks(id, now),
            (_, Some((r, k))) => {
                k.retain(|&i| !a.blocks(r[i as usize].id, now));
                k.is_empty()
            }
            _ => true,
        };
        hit.then_some(f.name())
    };
    if !flag.name().is_empty() {
        return step(flag, &mut prune);
    }
    p.scorers
        .iter()
        .find_map(|w| step(w.scorer.fence()?, &mut prune))
}

impl Engine {
    pub(super) fn planned(&self, i: u16) -> Option<Planned<'_>> {
        let at = usize::from(i);
        Some(Planned::new(self.profiles.get(at)?, self.plans.get(at)?))
    }
    #[inline(always)]
    pub(super) fn planned_at(&self, i: u16) -> Planned<'_> {
        let at = usize::from(i);
        let plan = self
            .plans
            .get(at)
            .unwrap_or_else(|| plan_at(&self.plans, at));
        Planned::new(&self.profiles[at], plan)
    }
    #[inline(always)]
    pub(crate) fn has_retired(&self, i: u16) -> bool {
        if let Some(f) = self.fence.as_deref() {
            return f.is_flagged() && self.has_retired_at(i);
        }
        self.fences
            .get(usize::from(i))
            .and_then(Option::as_deref)
            .is_some_and(|f| f.is_flagged() && self.has_retired_at(i))
    }
    #[cold]
    #[inline(never)]
    fn has_retired_at(&self, i: u16) -> bool {
        self.planned(i).is_some_and(Planned::has_retired)
    }
    #[inline(always)]
    pub(super) fn fold_at(&self, at: usize) -> Option<RowTests> {
        self.row_tests[at].filter(|_| !self.has_retired(at as u16))
    }
}
