#[cfg(any(test, feature = "in-process"))]
use std::time::Instant;
use std::{ops::Deref, slice::Iter};

use super::{Arc, Buffers, Candidate, Engine, Filter, Profile, WorkerId};
use crate::stages::retired_workers::{
    BitsMask, CapturedMask, LiveFence, PoolPlaces, ResolveOutcome, RetiredFence, INDEX_CAP,
};

type Fences = Box<[(&'static str, Arc<RetiredFence>)]>;

#[derive(Clone, Default)]
pub(super) struct ActiveFences(
    pub(super) Option<(&'static str, LiveFence)>,
    Vec<(&'static str, LiveFence)>,
);

impl ActiveFences {
    pub(super) fn of_sides<const N: usize>(plans: [Option<Planned<'_>>; N]) -> [Self; N] {
        if plans.iter().flatten().all(|p| !p.1.has_retired()) {
            return std::array::from_fn(|_| Self::default());
        }
        let mut inline: [Option<(&Arc<RetiredFence>, Option<LiveFence>)>; N] =
            std::array::from_fn(|_| None);
        let mut inline_len = 0usize;
        let mut rest: Vec<(&Arc<RetiredFence>, Option<LiveFence>)> = Vec::new();
        plans.map(|plan| {
            let (mut one, mut more) = (None, Vec::new());
            for &(stage, ref f) in plan.iter().flat_map(|p| &p.1 .4) {
                let live = match inline[..inline_len]
                    .iter()
                    .flatten()
                    .chain(rest.iter())
                    .find(|(o, _)| Arc::ptr_eq(o, f))
                {
                    Some((_, l)) => l.clone(),
                    None => {
                        let l = f.live();
                        if inline_len < N {
                            inline[inline_len] = Some((f, l.clone()));
                            inline_len += 1;
                        } else {
                            rest.push((f, l.clone()));
                        }
                        l
                    }
                };
                if let Some(l) = live {
                    if one.is_none() {
                        one = Some((stage, l));
                    } else {
                        more.push((stage, l));
                    }
                }
            }
            Self(one, more)
        })
    }

    #[inline(always)]
    pub(super) fn contains(&self, id: WorkerId) -> bool {
        let Some((_, l)) = &self.0 else { return false };
        l.contains(id) || self.1.iter().any(|(_, l)| l.contains(id))
    }

    pub(super) fn resolve<'a>(
        &'a self,
        places: Option<&PoolPlaces>,
        rows: &[Candidate],
    ) -> RetiredRows<'a> {
        let Some((stage, first)) = &self.0 else {
            return RetiredRows::None;
        };
        if rows.is_empty() {
            return RetiredRows::None;
        }
        let Some(map) = places.filter(|m| m.len() == rows.len()) else {
            return RetiredRows::Scan(self);
        };
        if self.1.iter().any(|(s, _)| s != stage) {
            return RetiredRows::Scan(self);
        }
        let mut hits = [0u32; INDEX_CAP];
        let mut count = 0usize;
        let mut bits: Option<BitsMask<'a>> = None;
        let all = std::iter::once(first).chain(self.1.iter().map(|(_, l)| l));
        for live in all {
            match live.resolve_into(map, rows, &mut hits, &mut count) {
                ResolveOutcome::Hits => {
                    if count > 0 && bits.is_some() {
                        return RetiredRows::Scan(self);
                    }
                }
                ResolveOutcome::Bits(mask) => {
                    if bits.is_some() || count > 0 {
                        return RetiredRows::Scan(self);
                    }
                    bits = Some(mask);
                }
                ResolveOutcome::Scan => return RetiredRows::Scan(self),
            }
        }
        if let Some(mask) = bits {
            return RetiredRows::Bits(stage, mask);
        }
        match count {
            0 => RetiredRows::None,
            1 => RetiredRows::One(stage, hits[0]),
            n => {
                hits[..n].sort_unstable();
                RetiredRows::Few(stage, hits, n as u8)
            }
        }
    }

    fn prune_scan(&self, rows: &[Candidate], buf: &mut Buffers) -> Option<&'static str> {
        let (stage, first) = self.0.as_ref()?;
        buf.retain(|row| !first.contains(rows[row as usize].id));
        if buf.is_empty() {
            return Some(stage);
        }
        for (stage, live) in &self.1 {
            buf.retain(|row| !live.contains(rows[row as usize].id));
            if buf.is_empty() {
                return Some(stage);
            }
        }
        None
    }
}

pub(super) enum CapturedRetired<'a> {
    None,
    One(u32),
    Few([u32; INDEX_CAP], u8),
    Bits(CapturedMask<'a>),
    Scan(&'a ActiveFences),
}

impl CapturedRetired<'_> {
    #[inline(always)]
    pub(super) fn contains_at(&self, at: u32, id: WorkerId) -> bool {
        match self {
            Self::None => false,
            Self::One(pos) => at == *pos,
            Self::Few(pos, len) => pos[..usize::from(*len)].contains(&at),
            Self::Bits(mask) => mask.as_test().contains(at),
            Self::Scan(fences) => fences.contains(id),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum RetiredRows<'a> {
    None,
    One(&'static str, u32),
    Few(&'static str, [u32; INDEX_CAP], u8),
    Bits(&'static str, BitsMask<'a>),
    Scan(&'a ActiveFences),
}

impl<'a> RetiredRows<'a> {
    #[inline]
    pub(super) fn capture(self) -> CapturedRetired<'a> {
        match self {
            Self::None => CapturedRetired::None,
            Self::One(_, pos) => CapturedRetired::One(pos),
            Self::Few(_, pos, len) => CapturedRetired::Few(pos, len),
            Self::Bits(_, mask) => CapturedRetired::Bits(mask.capture()),
            Self::Scan(fences) => CapturedRetired::Scan(fences),
        }
    }

    #[inline(always)]
    pub(super) const fn is_empty(self) -> bool {
        matches!(self, Self::None)
    }

    #[inline(always)]
    pub(super) const fn seeds_omitted(self) -> bool {
        matches!(self, Self::One(..) | Self::Few(..) | Self::Bits(..))
    }

    #[inline(always)]
    pub(super) fn contains_row(self, row: &Candidate) -> bool {
        match self {
            Self::None => false,
            Self::One(_, pos) => row.position == pos,
            Self::Few(_, pos, len) => pos[..usize::from(len)].contains(&row.position),
            Self::Bits(_, mask) => mask.contains(row.position),
            Self::Scan(fences) => fences.contains(row.id),
        }
    }

    #[inline(always)]
    pub(super) fn contains_at(self, at: u32, id: WorkerId) -> bool {
        match self {
            Self::None => false,
            Self::One(_, pos) => at == pos,
            Self::Few(_, pos, len) => pos[..usize::from(len)].contains(&at),
            Self::Bits(_, mask) => mask.contains(at),
            Self::Scan(fences) => fences.contains(id),
        }
    }

    pub(super) fn seed_plain(self, len: u32, buf: &mut Buffers) -> Option<&'static str> {
        match self {
            Self::One(stage, pos) => {
                buf.keep_rows((0..pos).chain(pos + 1..len));
                buf.is_empty().then_some(stage)
            }
            Self::Few(stage, hits, count) => {
                let mut from = 0u32;
                for &hit in &hits[..usize::from(count)] {
                    buf.keep_rows(from..hit);
                    from = hit + 1;
                }
                buf.keep_rows(from..len);
                buf.is_empty().then_some(stage)
            }
            Self::Bits(stage, mask) => {
                if mask.is_all_retired() {
                    return buf.is_empty().then_some(stage);
                }
                mask.extend_eligible(len, &mut buf.kept);
                buf.is_empty().then_some(stage)
            }
            Self::None | Self::Scan(_) => None,
        }
    }

    pub(super) fn prune(self, rows: &[Candidate], buf: &mut Buffers) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::One(stage, pos) => {
                buf.drop_sorted_row(pos);
                buf.is_empty().then_some(stage)
            }
            Self::Few(stage, hits, count) => {
                let slice = &hits[..usize::from(count)];
                let mut at = 0usize;
                buf.retain(|row| {
                    while at < slice.len() && slice[at] < row {
                        at += 1;
                    }
                    at >= slice.len() || slice[at] != row
                });
                buf.is_empty().then_some(stage)
            }
            Self::Bits(stage, mask) => {
                if mask.is_all_retired() {
                    buf.keep_none();
                    return Some(stage);
                }
                mask.with_test(|test| {
                    buf.retain(|row| !test.contains(row));
                });
                buf.is_empty().then_some(stage)
            }
            Self::Scan(fences) => fences.prune_scan(rows, buf),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum SetFence<'a> {
    Unloaded(Option<&'a PoolPlaces>),
    Resolved(RetiredRows<'a>),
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
    #[cfg(any(test, feature = "in-process"))]
    pub(super) fn fences(&self) -> &[(&'static str, Arc<RetiredFence>)] {
        &self.4
    }
    #[inline(always)]
    pub(super) fn has_retired(&self) -> bool {
        self.4.iter().any(|(_, f)| f.is_active())
    }
    pub(super) fn active_fences(&self) -> ActiveFences {
        let (mut one, mut more) = (None, Vec::new());
        for &(stage, ref f) in &self.4 {
            if let Some(l) = f.live() {
                if one.is_none() {
                    one = Some((stage, l));
                } else {
                    more.push((stage, l));
                }
            }
        }
        ActiveFences(one, more)
    }
    #[inline(always)]
    pub(super) fn resolve_fence<'a>(
        &self,
        fence: SetFence<'a>,
        rows: &[Candidate],
        fallback: Option<&PoolPlaces>,
        slot: &'a mut Option<ActiveFences>,
    ) -> RetiredRows<'a> {
        match fence {
            SetFence::Resolved(r) => r,
            SetFence::Unloaded(places) => {
                if !self.has_retired() {
                    return RetiredRows::None;
                }
                let f = slot.insert(self.active_fences());
                f.resolve(places.or(fallback), rows)
            }
        }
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
    #[inline(always)]
    pub(super) fn resolve_fence<'r>(
        self,
        fence: SetFence<'r>,
        rows: &[Candidate],
        fallback: Option<&PoolPlaces>,
        slot: &'r mut Option<ActiveFences>,
    ) -> RetiredRows<'r> {
        self.1.resolve_fence(fence, rows, fallback, slot)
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
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn register_pool(&self, pool: &PoolPlaces) {
        for plan in &self.plans {
            for (_, fence) in plan.fences() {
                fence.register_pool(pool);
            }
        }
    }
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn sweep_retired(&self, now: Instant) {
        let mut first = 0usize;
        let mut rest = Vec::new();
        for plan in &self.plans {
            for (_, fence) in plan.fences() {
                if !fence.is_active() {
                    continue;
                }
                let ptr = Arc::as_ptr(fence) as usize;
                if ptr == first || rest.contains(&ptr) {
                    continue;
                }
                if first == 0 {
                    first = ptr;
                } else {
                    rest.push(ptr);
                }
                fence.sweep(now);
            }
        }
    }
    #[cfg(feature = "in-process")]
    pub(crate) fn next_retired_expiry(&self, now: Instant) -> Option<Instant> {
        let mut earliest: Option<Instant> = None;
        for plan in &self.plans {
            for (_, fence) in plan.fences() {
                if let Some(at) = fence.next_expiry(now) {
                    earliest = Some(earliest.map_or(at, |e| e.min(at)));
                }
            }
        }
        earliest
    }
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn is_retired_at(&self, index: u16, id: impl FnOnce() -> WorkerId) -> bool {
        let plan = &self.plans[usize::from(index)];
        plan.has_retired() && plan.active_fences().contains(id())
    }
}
