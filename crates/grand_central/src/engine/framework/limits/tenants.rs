use std::{
    collections::hash_map::Entry,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::{
    tell, Answer, Ask, Budget, Counter, End, Judged, LimitAmount, Passed, Size, TakingAlone, Told,
    Wait, Whole, EVERY, TENANTS,
};
// `Charged` and `Limit` are named only by doc links of this module.
#[cfg(doc)]
use super::{Charged, Limit};

pub(super) const SHARDS: usize = 16;

#[cfg(feature = "controller")]
type Row<const N: usize> = (u64, Counter<N>);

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
    // Lock order across whole-table calls: `shards`, then `fallbacks`.
    fallbacks: [Mutex<Whole<N>>; 2],
}

impl<const N: usize> Tenants<N> {
    /// The same high bits name a shard in a replicated refund mask.
    fn index(tenant: u64) -> usize {
        (tenant >> 32) as usize & (SHARDS - 1)
    }

    fn shard(&self, tenant: u64) -> &Shard<N> {
        &self.shards[Self::index(tenant)]
    }

    #[cold]
    #[inline(never)]
    fn charge_fallback(
        &self,
        (slot, budget): (usize, &Budget),
        (tokens, now): (impl Size, u64),
    ) -> (Answer, Option<LimitAmount>, u8) {
        let mut held = self.fallbacks[slot].lock();
        let (counter, judged, _) = &mut *held;
        let room = counter.charge(budget, tokens, now);
        match judged.count(room, || counter.lacks(budget, tokens)) {
            None => ([Answer::NoTenant, Answer::PastBound][slot], None, 1 << slot),
            lacked => (Answer::WouldRefuse, lacked, 1 << slot),
        }
    }

    /// The amount the request lacked stands beside [`Answer::WouldRefuse`] alone; the caller tells
    /// it with the lock free again.
    pub(super) fn charge(
        &self,
        tenant: u64,
        (budget, default): (&Budget, &Budget),
        tokens: impl Size,
        now: u64,
    ) -> (Answer, Option<LimitAmount>, u8) {
        if tenant == 0 {
            return self.charge_fallback((0, default), (tokens, now));
        }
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
                    *past_bound = 1;
                    drop(shard);
                    return self.charge_fallback((1, default), (tokens, now));
                }
                free.insert(Counter::default())
            }
        };
        let room = counter.charge(budget, tokens, now);
        match judged.count(room, || counter.lacks(budget, tokens)) {
            None => (Answer::Passed, None, 0),
            lacked => (Answer::WouldRefuse, lacked, 0),
        }
    }

    fn takes_place(&self) -> bool {
        let place = |held: usize| (held < TENANTS).then_some(held + 1);
        self.held.try_update(Relaxed, Relaxed, place).is_ok()
    }

    #[cold]
    #[inline(never)]
    fn enforce_fallback<W: Copy, S: Size>(
        &self,
        (slot, budget): (usize, &Budget),
        ask: Ask<S>,
        longest: &mut Wait,
        rest: impl FnOnce(&mut Wait) -> Passed<W>,
    ) -> (Passed<W>, u8) {
        let mut held = self.fallbacks[slot].lock();
        let (counter, judged, _) = &mut *held;
        counter.refill(budget, ask.now);
        let wait = counter.wait(budget, ask.tokens);
        *longest = (*longest).max(wait);
        let passed = judged.settle(counter, budget, ask.tokens, wait, rest(longest));
        let cause = u8::from(passed.is_ok() || wait != Wait::None) << slot;
        (passed, cause)
    }

    /// Reserves a slot before recursing so refusals leave no counter and overflows use fallback.
    pub(super) fn enforce<W: Copy, S: Size>(
        &self,
        (budget, default): (&Budget, &Budget),
        ask: Ask<S>,
        longest: &mut Wait,
        rest: impl FnOnce(&mut Wait) -> Passed<W>,
    ) -> (Passed<W>, u8) {
        if ask.tenant == 0 {
            return self.enforce_fallback((0, default), ask, longest, rest);
        }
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
                (passed, 0)
            }
            Entry::Vacant(free) => {
                if !self.takes_place() {
                    *past_bound = 1;
                    drop(shard);
                    return self.enforce_fallback((1, default), ask, longest, rest);
                }
                let mut counter = Counter::default();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = rest(longest);
                let passed = judged.settle(&mut counter, budget, ask.tokens, wait, passed);
                if passed.is_ok() {
                    free.insert(counter);
                } else {
                    self.held.fetch_sub(1, Relaxed);
                }
                (passed, 0)
            }
        }
    }

    #[cold]
    pub(super) fn true_up_fallback(&self, slot: usize, budget: &Budget, end: impl End, now: u64) {
        let mut held = self.fallbacks[slot].lock();
        if N == EVERY {
            tell(&mut held.2, end);
        }
        held.0.true_up(budget, end, now);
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

    /// Reads the tenant's counter, or the matching fallback bucket under the default budget.
    pub(super) fn inspect<R, F: FnOnce(&Budget, &Counter<N>, &mut Judged<N>) -> R>(
        &self,
        (budget, default): (&Budget, &Budget),
        ask: Ask<impl Size>,
        read: F,
    ) -> R {
        let fallback = |slot: usize, read: F| {
            let mut held = self.fallbacks[slot].lock();
            let (counter, judged, _) = &mut *held;
            counter.refill(default, ask.now);
            read(default, counter, judged)
        };
        if ask.tenant == 0 {
            return fallback(0, read);
        }
        let mut shard = self.shard(ask.tenant).0.lock();
        let Counted {
            counters, judged, ..
        } = &mut *shard;
        match counters.get_mut(&ask.tenant) {
            Some(counter) => {
                counter.refill(budget, ask.now);
                read(budget, counter, judged)
            }
            None if self.held.load(Relaxed) >= TENANTS => {
                drop(shard);
                fallback(1, read)
            }
            None => read(budget, &Counter::default(), judged),
        }
    }

    /// Return places under the shard's lock so a concurrent install cannot replace `held` before
    /// the debit.
    pub(super) fn sweep<'a>(&self, budget: impl Fn(u64) -> &'a Budget, now: u64) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let counters = &mut shard.counters;
            let held = counters.len();
            counters.retain(|tenant, counter| !counter.filled(budget(*tenant), now));
            let dropped = held - counters.len();
            if dropped != 0 && counters.len().saturating_mul(4) <= counters.capacity() {
                counters.shrink_to_fit();
            }
            if dropped != 0 {
                self.held.fetch_sub(dropped, Relaxed);
            }
        }
        let default = budget(0);
        for slot in &self.fallbacks {
            slot.lock().0.refill(default, now);
        }
    }

    pub(super) fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        let _held = self.shards.each_ref().map(|shard| shard.0.lock());
        let _fallbacks = self.fallbacks.each_ref().map(Mutex::lock);
        turn()
    }

    pub(super) fn totals(&self) -> (Judged<N>, u64, u64, usize, Told) {
        let mut judged = Judged::default();
        let mut told = Told::default();
        for shard in &self.shards {
            let shard = shard.0.lock();
            judged.add(&shard.judged);
            for (sum, part) in told.iter_mut().zip(shard.told) {
                *sum += part;
            }
        }
        let [no_tenant, past_bound] = self.fallbacks.each_ref().map(|slot| {
            let held = slot.lock();
            judged.add_refusals(&held.1);
            told.iter_mut().zip(held.2).for_each(|(s, p)| *s += p);
            held.1.passed
        });
        (judged, no_tenant, past_bound, self.held.load(Relaxed), told)
    }

    #[cfg(feature = "controller")]
    pub(super) fn rows(&self) -> Option<(Vec<Row<N>>, u32, [Counter<N>; 2])> {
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
        let fallbacks = self.fallbacks.each_ref().map(|slot| slot.lock().0);
        rows.sort_unstable_by_key(|&(key, _)| key);
        Some((rows, blocked, fallbacks))
    }

    #[cfg(feature = "controller")]
    pub(super) fn fill(
        &mut self,
        rows: impl ExactSizeIterator<Item = (u64, Counter<N>)>,
        fallbacks: [Counter<N>; 2],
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
        for (slot, counter) in self.fallbacks.iter_mut().zip(fallbacks) {
            slot.get_mut().0 = counter;
        }
        *self.held.get_mut() = held;
        true
    }

    #[cfg(feature = "controller")]
    pub(super) fn take_over(&self, next: &mut Self) {
        let mut locked = self.shards.each_ref().map(|shard| shard.0.lock());
        let mut fallbacks = self.fallbacks.each_ref().map(Mutex::lock);
        for (held, next) in locked.iter_mut().zip(&mut next.shards) {
            let next = next.0.get_mut();
            std::mem::swap(&mut held.counters, &mut next.counters);
            held.inherited = next.inherited;
        }
        for (held, next) in fallbacks.iter_mut().zip(&mut next.fallbacks) {
            held.0 = next.get_mut().0;
        }
        self.held.store(*next.held.get_mut(), Relaxed);
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/limits/tenants/tests.rs"]
mod tests;
