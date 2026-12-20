use std::{
    collections::hash_map::Entry,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::{
    tell, Answer, Ask, Budget, Counter, End, Judged, LimitAmount, Marks, Passed, Size, TakingAlone,
    Told, Wait, EVERY, TENANTS,
};
// `Charged` and `Limit` are named only by doc links of this module.
#[cfg(doc)]
use super::{Charged, Limit};

pub(super) const SHARDS: usize = 16;

#[derive(Debug, Default)]
#[repr(align(128))]
pub(super) struct Shard<const N: usize>(Mutex<Counted<N>>);

#[derive(Debug)]
struct Counted<const N: usize> {
    counters: FxHashMap<u64, Counter<N>>,
    judged: Judged<N>,
    past_bound: u64,
    inherited: bool,
    told: Told,
}

impl<const N: usize> Default for Counted<N> {
    fn default() -> Self {
        Self {
            counters: FxHashMap::default(),
            judged: Judged::default(),
            past_bound: 0,
            inherited: false,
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
        match judged.count(room, || counter.lacks(budget, tokens)) {
            None => (Answer::Passed, None),
            lacked => (Answer::WouldRefuse, lacked),
        }
    }

    fn takes_place(&self) -> bool {
        let place = |held: usize| (held < TENANTS).then_some(held + 1);
        self.held.try_update(Relaxed, Relaxed, place).is_ok()
    }

    /// A tenant takes its place only where charged, so a refused request leaves no counter; a full
    /// table passes it uncounted.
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
                    free.insert(counter);
                }
                (passed, false)
            }
        }
    }

    /// A word made again cannot say whether its request was counted, so a shard that passed a
    /// tenant uncounted (here or on the preceding leader) gives it nothing back.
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

    /// Drop refilled counters one shard at a time. Return places under its
    /// lock so a concurrent install cannot replace `held` before the debit.
    /// A shard down to a quarter of its slots releases spare capacity so
    /// the table shrinks as tenants leave.
    pub(super) fn sweep(&self, budget: &Budget, now: u64) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let counters = &mut shard.counters;
            let held = counters.len();
            counters.retain(|_, counter| !counter.filled(budget, now));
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
    pub(super) fn rows(&self) -> Option<(Vec<(u64, Counter<N>)>, u32)> {
        let mut rows = Vec::with_capacity(self.held.load(Relaxed));
        let mut blocked = 0;
        for (index, shard) in self.shards.iter().enumerate() {
            let shard = shard.0.lock();
            if shard.past_bound != 0 || shard.inherited {
                blocked |= 1 << index;
            }
            if rows.len() + shard.counters.len() > TENANTS {
                return None;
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
        }
        self.held.store(*next.held.get_mut(), Relaxed);
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/limits/tenants/tests.rs"]
mod tests;
