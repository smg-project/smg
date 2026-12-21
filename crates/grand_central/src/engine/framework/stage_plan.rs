use std::{ops::Deref, slice::Iter};

use super::{Arc, Buffers, Candidate, Engine, Filter, Profile, RowTests, WorkerId};
use crate::stages::retired_workers::{LiveFence, RetiredFence};

type Fences = Box<[(&'static str, Arc<RetiredFence>)]>;

pub(super) struct ActiveFences(pub(super) Option<LiveFence>, Vec<LiveFence>);

impl ActiveFences {
    pub(super) fn of_sides<const N: usize>(plans: [Option<Planned<'_>>; N]) -> [Self; N] {
        if plans.iter().flatten().all(|p| !p.1.has_retired()) {
            return std::array::from_fn(|_| Self(None, Vec::new()));
        }
        let mut seen: Vec<(&Arc<RetiredFence>, Option<LiveFence>)> = Vec::new();
        plans.map(|plan| {
            let mut it = plan.iter().flat_map(|p| &p.1 .4).filter_map(|(_, f)| {
                if let Some((_, l)) = seen.iter().find(|(o, _)| Arc::ptr_eq(o, f)) {
                    return l.clone();
                }
                let l = f.live();
                seen.push((f, l.clone()));
                l
            });
            Self(it.next(), it.collect())
        })
    }
    #[inline(always)]
    pub(super) fn contains(&self, id: WorkerId) -> bool {
        let Some(l) = &self.0 else { return false };
        l.contains(id) || self.1.iter().any(|l| l.contains(id))
    }
}

/// Per-profile stage metadata: `(hard_count, filter_count, interleaved_indices, non_unit_shares, fences)`.
#[derive(Debug)]
pub(super) struct StagePlan(u32, u32, Option<Box<[u32]>>, Option<Box<[f32]>>, Fences);

impl StagePlan {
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
        let mut fences = Vec::new();
        for w in s {
            if let Some(f) = w.scorer.retirement_fence() {
                if !fences.iter().any(|(_, o)| Arc::ptr_eq(o, &f)) {
                    fences.push((w.scorer.name(), f));
                }
            }
        }
        Self(hard as u32, len as u32, split, shares, fences.into())
    }

    #[cfg(feature = "in-process")]
    pub(super) fn same_as(&self, o: &Self) -> bool {
        let a = self.3.as_deref().unwrap_or(&[]);
        let b = o.3.as_deref().unwrap_or(&[]);
        (self.0, self.1, &self.2, self.3.is_some()) == (o.0, o.1, &o.2, o.3.is_some())
            && self.4.len() == o.4.len()
            && a.len() == b.len()
            && a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
    }

    #[cfg(feature = "in-process")]
    pub(super) fn share_fences(&mut self, other: &Self) {
        self.4.clone_from(&other.4);
    }
    #[inline(always)]
    pub(super) fn has_retired(&self) -> bool {
        self.4.iter().any(|(_, f)| f.is_active())
    }
    pub(super) fn active_fences(&self) -> ActiveFences {
        let mut it = self.4.iter().filter_map(|(_, f)| f.live());
        ActiveFences(it.next(), it.collect())
    }
}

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
    pub(super) fn active_fences(self) -> ActiveFences {
        self.1.active_fences()
    }
    pub(super) fn prune(self, rows: &[Candidate], buf: &mut Buffers) -> Option<&'static str> {
        self.1 .4.iter().find_map(|&(stage, ref f)| {
            let live = f.live()?;
            buf.retain(|row| !live.contains(rows[row as usize].id));
            buf.is_empty().then_some(stage)
        })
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
    pub(super) fn fold_at(&self, at: usize) -> Option<RowTests> {
        let rows = self.row_tests[at]?;
        (!self.plans[at].has_retired()).then_some(rows)
    }
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn is_retired_at(&self, index: u16, id: impl FnOnce() -> WorkerId) -> bool {
        let plan = &self.plans[usize::from(index)];
        plan.has_retired() && plan.active_fences().contains(id())
    }
}
