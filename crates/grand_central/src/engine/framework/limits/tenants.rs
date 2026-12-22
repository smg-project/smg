use std::{
    collections::hash_map::Entry,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

// `Charged` is named only by doc links of this module, and so is `Limit` without `controller`.
#[cfg(doc)]
use super::Charged;
#[cfg(any(doc, feature = "controller"))]
use super::Limit;
use super::{
    tell, Answer, Ask, Budget, Counter, End, Judged, LimitAmount, Marks, Passed, Size, TakingAlone,
    Told, Wait, EVERY, TENANTS,
};
#[cfg(feature = "controller")]
use super::{DIRTY, TIME};

pub(super) const SHARDS: usize = 16;

#[cfg(feature = "controller")]
pub(super) enum Drained<const N: usize> {
    Fallback,
    Unchanged,
    Rows(Vec<(u64, Option<Counter<N>>)>, u32),
}
#[cfg(feature = "controller")]
type Dirty = Option<Box<Vec<u64>>>;
#[cfg(not(feature = "controller"))]
type Dirty = ();

#[cfg(feature = "controller")]
#[inline(always)]
fn mark<const N: usize>(tenant: u64, counter: &mut Counter<N>, dirty: &mut Dirty) {
    if let Some(list) = dirty.as_mut().filter(|_| counter.refilled_at & DIRTY == 0) {
        counter.refilled_at |= DIRTY;
        if list.len() < TENANTS {
            list.push(tenant);
        } else {
            *dirty = None;
        }
    }
}
#[cfg(not(feature = "controller"))]
fn mark<const N: usize>(_: u64, _: &mut Counter<N>, _: &mut Dirty) {}

#[derive(Debug, Default)]
#[repr(align(128))]
pub(super) struct Shard<const N: usize>(Mutex<Counted<N>>);

#[derive(Debug)]
struct Counted<const N: usize> {
    counters: FxHashMap<u64, Counter<N>>,
    judged: Judged<N>,
    past_bound: u64,
    inherited: bool,
    dirty: Dirty,
    told: Told,
}

impl<const N: usize> Default for Counted<N> {
    fn default() -> Self {
        Self {
            counters: FxHashMap::default(),
            judged: Judged::default(),
            past_bound: 0,
            inherited: false,
            dirty: Dirty::default(),
            told: Told::default(),
        }
    }
}

/// The count is exact: a new tenant takes its place by compare and swap before its counter enters a
/// map, and a dropped counter gives its place back after the drop.
#[derive(Debug, Default)]
pub(super) struct Tenants<const N: usize> {
    shards: [Shard<N>; SHARDS],
    held: AtomicUsize,
}

impl<const N: usize> Tenants<N> {
    /// The same high bits name a shard in a replicated refund mask.
    fn index(tenant: u64) -> usize {
        (tenant >> 32) as usize & (SHARDS - 1)
    }

    fn shard(&self, tenant: u64) -> &Shard<N> {
        &self.shards[Self::index(tenant)]
    }

    /// The amount the request lacked stands beside [`Answer::WouldRefuse`] alone; the caller tells
    /// it with the lock free again.
    pub(super) fn charge(
        &self,
        tenant: u64,
        budget: &Budget,
        tokens: impl Size,
        now: u64,
    ) -> (Answer, Option<LimitAmount>) {
        let mut shard = self.shard(tenant).0.lock();
        let Counted {
            counters,
            judged,
            past_bound,
            dirty,
            ..
        } = &mut *shard;
        let counter = match counters.entry(tenant) {
            Entry::Occupied(held) => held.into_mut(),
            Entry::Vacant(free) => {
                if !self.takes_place() {
                    *past_bound += 1;
                    return (Answer::PastBound, None);
                }
                free.insert(Counter::default())
            }
        };
        let room = counter.charge(budget, tokens, now);
        if room {
            mark(tenant, counter, dirty);
        }
        match judged.count(room, || counter.lacks(budget, tokens)) {
            None => (Answer::Passed, None),
            lacked => (Answer::WouldRefuse, lacked),
        }
    }

    fn takes_place(&self) -> bool {
        let place = |held: usize| (held < TENANTS).then_some(held + 1);
        self.held.try_update(Relaxed, Relaxed, place).is_ok()
    }

    /// Judges for [`Limit::enforce`]: a new tenant takes its place only where charged, so a refused
    /// request leaves no counter; a full table passes it uncounted.
    pub(super) fn enforce<W: Marks, S: Size>(
        &self,
        budget: &Budget,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: impl FnOnce(&mut Wait) -> Passed<W>,
    ) -> (Passed<W>, bool) {
        let mut shard = self.shard(ask.tenant).0.lock();
        let Counted {
            counters,
            judged,
            past_bound,
            dirty,
            ..
        } = &mut *shard;
        match counters.entry(ask.tenant) {
            Entry::Occupied(held) => {
                let counter = held.into_mut();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = rest(longest);
                let passed = judged.settle(counter, budget, ask.tokens, wait, passed);
                if passed.is_ok() {
                    mark(ask.tenant, counter, dirty);
                }
                (passed, false)
            }
            Entry::Vacant(_) if self.held.load(Relaxed) >= TENANTS => {
                let passed = rest(longest);
                *past_bound += u64::from(passed.is_ok());
                (passed, passed.is_ok())
            }
            Entry::Vacant(free) => {
                let mut counter = Counter::default();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = rest(longest);
                if passed.is_ok() && !self.takes_place() {
                    *past_bound += 1;
                    return (passed, true);
                }
                let passed = judged.settle(&mut counter, budget, ask.tokens, wait, passed);
                if passed.is_ok() {
                    mark(ask.tenant, &mut counter, dirty);
                    free.insert(counter);
                }
                (passed, false)
            }
        }
    }

    /// A word made again ([`Charged::again`]) cannot say whether its request was counted, so a
    /// shard that passed a tenant uncounted (here or on the preceding leader) refunds it nothing.
    pub(super) fn true_up(
        &self,
        tenant: u64,
        budget: &Budget,
        end: impl End,
        now: u64,
        again: bool,
    ) {
        let mut shard = self.shard(tenant).0.lock();
        let Counted {
            counters,
            past_bound,
            inherited,
            dirty,
            told,
            ..
        } = &mut *shard;
        if N == EVERY {
            tell(told, end);
        }
        if again && (*past_bound != 0 || *inherited) {
            self.settle_taking(counters, tenant, budget, end, now);
        } else {
            self.settle_end(counters, tenant, budget, end, now);
        }
        if let Some(counter) = counters.get_mut(&tenant) {
            mark(tenant, counter, dirty);
        }
    }

    #[cold]
    #[inline(never)]
    fn settle_taking(
        &self,
        counters: &mut FxHashMap<u64, Counter<N>>,
        tenant: u64,
        budget: &Budget,
        end: impl End,
        now: u64,
    ) {
        let taking = TakingAlone(end);
        if Counter::<N>::taken_from_by(taking) {
            self.settle_end(counters, tenant, budget, taking, now);
        }
    }

    fn settle_end(
        &self,
        counters: &mut FxHashMap<u64, Counter<N>>,
        tenant: u64,
        budget: &Budget,
        end: impl End,
        now: u64,
    ) {
        let counter = match counters.entry(tenant) {
            Entry::Occupied(held) => held.into_mut(),
            Entry::Vacant(_) if !Counter::<N>::taken_from_by(end) => return,
            Entry::Vacant(free) => {
                if !self.takes_place() {
                    return;
                }
                free.insert(Counter::default())
            }
        };
        counter.true_up(budget, end, now);
    }

    /// A new tenant takes no slot and has its whole budget. A full table passes it uncounted.
    pub(super) fn inspect<R>(
        &self,
        budget: &Budget,
        ask: Ask<impl Size>,
        read: impl FnOnce(&Counter<N>, &mut Judged<N>) -> R,
    ) -> Option<R> {
        let mut shard = self.shard(ask.tenant).0.lock();
        let Counted {
            counters, judged, ..
        } = &mut *shard;
        match counters.get_mut(&ask.tenant) {
            Some(counter) => {
                counter.refill(budget, ask.now);
                Some(read(counter, judged))
            }
            None if self.held.load(Relaxed) >= TENANTS => None,
            None => Some(read(&Counter::default(), judged)),
        }
    }

    /// Return places under the shard's lock so a concurrent install cannot replace `held` before
    /// the debit.
    pub(super) fn sweep<'a>(&self, budget: impl Fn(u64) -> &'a Budget, now: u64) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let s = &mut *shard;
            let (counters, dirty) = (&mut s.counters, &mut s.dirty);
            let held = counters.len();
            counters.retain(|&t, c| {
                !c.filled(budget(t), now) || {
                    mark(t, c, dirty);
                    false
                }
            });
            let dropped = held - counters.len();
            if dropped != 0 && counters.len().saturating_mul(4) <= counters.capacity() {
                counters.shrink_to_fit();
            }
            if dropped != 0 {
                self.held.fetch_sub(dropped, Relaxed);
            }
        }
    }

    pub(super) fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        let _held = self.shards.each_ref().map(|shard| shard.0.lock());
        turn()
    }

    pub(super) fn totals(&self) -> (Judged<N>, u64, usize, Told) {
        let (mut judged, mut past_bound) = (Judged::default(), 0);
        let mut told = Told::default();
        for shard in &self.shards {
            let shard = shard.0.lock();
            judged.add(&shard.judged);
            past_bound += shard.past_bound;
            for (sum, part) in told.iter_mut().zip(shard.told) {
                *sum += part;
            }
        }
        (judged, past_bound, self.held.load(Relaxed), told)
    }

    #[cfg(feature = "controller")]
    pub(super) fn rows(&self, track: bool) -> Option<(Vec<(u64, Counter<N>)>, u32)> {
        let mut rows = Vec::with_capacity(self.held.load(Relaxed));
        let mut blocked = 0;
        for (index, shard) in self.shards.iter().enumerate() {
            let mut shard = shard.0.lock();
            if shard.past_bound != 0 || shard.inherited {
                blocked |= 1 << index;
            }
            if rows.len() + shard.counters.len() > TENANTS {
                return None;
            }
            if track {
                shard.dirty.get_or_insert_with(Box::default).clear();
                for c in shard.counters.values_mut() {
                    c.refilled_at &= TIME;
                }
            }
            rows.extend(shard.counters.iter().map(|(&key, &counter)| (key, counter)));
        }
        rows.sort_unstable_by_key(|&(key, _)| key);
        Some((rows, blocked))
    }

    #[cfg(feature = "controller")]
    pub(super) fn fill(
        &mut self,
        rows: impl ExactSizeIterator<Item = (u64, Counter<N>)>,
        refund_mask: u32,
    ) -> bool {
        let held = rows.len();
        for (key, counter) in rows {
            let shard = self.shards[Self::index(key)].0.get_mut();
            if shard.counters.insert(key, counter).is_some() {
                return false;
            }
        }
        for (index, shard) in self.shards.iter_mut().enumerate() {
            shard.0.get_mut().inherited = refund_mask & (1 << index) != 0;
        }
        *self.held.get_mut() = held;
        true
    }

    #[cfg(feature = "controller")]
    pub(super) fn take_over(&self, next: &mut Self) {
        let mut locked = self.shards.each_ref().map(|shard| shard.0.lock());
        for (held, next) in locked.iter_mut().zip(&mut next.shards) {
            let next = next.0.get_mut();
            std::mem::swap(&mut held.counters, &mut next.counters);
            held.inherited = next.inherited;
            held.dirty = None;
        }
        self.held.store(*next.held.get_mut(), Relaxed);
    }

    #[cfg(feature = "controller")]
    pub(super) fn drain_dirty(&self, last_mask: u32) -> Drained<N> {
        let (mut rows, mut blocked, mut total) = (Vec::new(), 0, 0);
        for (index, shard) in self.shards.iter().enumerate() {
            let s = &mut *shard.0.lock();
            blocked |= u32::from(s.past_bound != 0 || s.inherited) << index;
            total += s.counters.len();
            let Some(list) = s.dirty.as_mut() else {
                return Drained::Fallback;
            };
            if total > TENANTS || rows.len() + list.len() > TENANTS {
                s.dirty = None;
                return Drained::Fallback;
            }
            for k in list.drain(..) {
                let c = s.counters.get_mut(&k).map(|c| {
                    c.refilled_at &= TIME;
                    *c
                });
                rows.push((k, c));
            }
            list.shrink_to(256);
        }
        if rows.is_empty() && blocked == last_mask {
            return Drained::Unchanged;
        }
        rows.sort_unstable_by_key(|&(key, _)| key);
        rows.dedup_by_key(|(key, _)| *key);
        Drained::Rows(rows, blocked)
    }

    #[cfg(feature = "controller")]
    pub(super) fn reset_dirty(&self) {
        self.shards[0].0.lock().dirty = None;
    }

    #[cfg(feature = "controller")]
    pub(super) fn apply_delta(&self, next: &mut Self, limit: &Limit, now: u64) -> bool {
        let mut locked = self.shards.each_ref().map(|shard| shard.0.lock());
        let mut net = 0isize;
        for (held, patch) in locked.iter().zip(&mut next.shards) {
            for (&k, c) in &mut patch.0.get_mut().counters {
                net += isize::from(!c.filled(limit.budget_of(k), now))
                    - isize::from(held.counters.contains_key(&k));
            }
        }
        let held = self.held.load(Relaxed);
        let Some(next_held) = held.checked_add_signed(net).filter(|&n| n <= TENANTS) else {
            return false;
        };
        for (held, patch) in locked.iter_mut().zip(&mut next.shards) {
            let patch = patch.0.get_mut();
            held.inherited = patch.inherited;
            let c = &mut held.counters;
            let before = c.len();
            for (k, row) in patch.counters.drain() {
                if row.spent.iter().all(|&s| s <= 0.0) {
                    c.remove(&k);
                } else {
                    c.insert(k, row);
                }
            }
            if c.len() < before && c.len().saturating_mul(4) <= c.capacity() {
                c.shrink_to_fit();
            }
        }
        self.held.store(next_held, Relaxed);
        true
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/limits/tenants/tests.rs"]
mod tests;
