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
    is_superseded, tell, Answer, Ask, Budget, Counter, End, Judged, LimitAmount, Marks, Passed,
    Size, Superseded, TakingAlone, Told, Wait, Whole, EVERY, TENANTS,
};
#[cfg(feature = "controller")]
use super::{DIRTY, TIME};

pub(super) const SHARDS: usize = 16;

#[cfg(feature = "controller")]
type Row<const N: usize> = (u64, Counter<N>);
#[cfg(feature = "controller")]
type DeltaRow<const N: usize> = (u64, Option<Counter<N>>);

#[cfg(feature = "controller")]
pub(super) enum Drained<const N: usize> {
    Fallback,
    Unchanged([Counter<N>; 2]),
    Rows(Vec<DeltaRow<N>>, u32, [Counter<N>; 2]),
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

#[cfg(feature = "controller")]
#[inline(always)]
fn mark_fallback<const N: usize>(counter: &mut Counter<N>) {
    counter.refilled_at |= DIRTY;
}
#[cfg(not(feature = "controller"))]
fn mark_fallback<const N: usize>(_: &mut Counter<N>) {}

#[cfg(feature = "controller")]
#[inline(always)]
fn clear_dirty(dirty: &mut Dirty) {
    *dirty = None;
}
#[cfg(not(feature = "controller"))]
fn clear_dirty(_: &mut Dirty) {}

#[derive(Debug, Default)]
#[repr(align(128))]
pub(super) struct Shard<const N: usize>(Mutex<Counted<N>>);

#[derive(Debug)]
struct Counted<const N: usize> {
    counters: FxHashMap<u64, Counter<N>>,
    judged: Judged<N>,
    past_bound: bool,
    inherited: bool,
    dirty: Dirty,
    told: Told,
}

impl<const N: usize> Default for Counted<N> {
    fn default() -> Self {
        Self {
            counters: FxHashMap::default(),
            judged: Judged::default(),
            past_bound: false,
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
        superseded: &Superseded,
    ) -> (Answer, Option<LimitAmount>, u8) {
        let (c, j, _) = &mut *self.fallbacks[slot].lock();
        let before = c.refilled_at;
        let room = c.charge(budget, tokens, now);
        if room || (c.refilled_at != before && is_superseded(superseded)) {
            mark_fallback(c);
        }
        match j.count(room, || c.lacks(budget, tokens)) {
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
        superseded: &Superseded,
    ) -> (Answer, Option<LimitAmount>, u8) {
        if tenant == 0 {
            return self.charge_fallback((0, default), (tokens, now), superseded);
        }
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
                    let out = self.charge_fallback((1, default), (tokens, now), superseded);
                    *past_bound |= out.0 == Answer::PastBound;
                    return out;
                }
                free.insert(Counter::default())
            }
        };
        let before = counter.refilled_at;
        let room = counter.charge(budget, tokens, now);
        if room || (counter.refilled_at != before && is_superseded(superseded)) {
            mark(tenant, counter, dirty);
        }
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
        (ask, longest): (Ask<S>, &mut Wait),
        superseded: &Superseded,
        rest: impl FnOnce(&mut Wait) -> Passed<W>,
    ) -> (Passed<W>, u8) {
        let (c, j, _) = &mut *self.fallbacks[slot].lock();
        let refilled = c.refill(budget, ask.now);
        let wait = c.wait(budget, ask.tokens);
        *longest = (*longest).max(wait);
        let passed = j.settle(c, budget, ask.tokens, wait, rest(longest));
        if passed.is_ok() || (refilled && is_superseded(superseded)) {
            mark_fallback(c);
        }
        let cause = u8::from(passed.is_ok() || wait != Wait::None) << slot;
        (passed, cause)
    }

    /// Reserves a slot before recursing so refusals leave no counter and overflows use fallback.
    pub(super) fn enforce<W: Marks, S: Size>(
        &self,
        (budget, default): (&Budget, &Budget),
        ask: Ask<S>,
        longest: &mut Wait,
        superseded: &Superseded,
        rest: impl FnOnce(&mut Wait) -> Passed<W>,
    ) -> (Passed<W>, u8) {
        if ask.tenant == 0 {
            return self.enforce_fallback((0, default), (ask, longest), superseded, rest);
        }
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
                let refilled = counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = rest(longest);
                let passed = judged.settle(counter, budget, ask.tokens, wait, passed);
                if passed.is_ok() || (refilled && is_superseded(superseded)) {
                    mark(ask.tenant, counter, dirty);
                }
                (passed, 0)
            }
            Entry::Vacant(free) => {
                if !self.takes_place() {
                    let out = self.enforce_fallback((1, default), (ask, longest), superseded, rest);
                    *past_bound |= out.0.is_ok();
                    return out;
                }
                let mut counter = Counter::default();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = rest(longest);
                let passed = judged.settle(&mut counter, budget, ask.tokens, wait, passed);
                if passed.is_ok() {
                    mark(ask.tenant, &mut counter, dirty);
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
        let (c, _, told) = &mut *self.fallbacks[slot].lock();
        if N == EVERY {
            tell(told, end);
        }
        c.true_up(budget, end, now);
        mark_fallback(c);
    }

    /// A word made again ([`Charged::again`]) cannot say whether the tenant's own slot saw the
    /// charge, so a shard that routed one to the overflow bucket (here or before) refunds nothing.
    pub(super) fn true_up(
        &self,
        tenant: u64,
        budgets: (&Budget, &Budget),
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
        if again && (*past_bound || *inherited) {
            self.settle_taking(counters, tenant, budgets, end, now);
        } else {
            self.settle_end(counters, tenant, budgets, end, now);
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
        budgets: (&Budget, &Budget),
        end: impl End,
        now: u64,
    ) {
        let taking = TakingAlone(end);
        if Counter::<N>::taken_from_by(taking) {
            self.settle_end(counters, tenant, budgets, taking, now);
        }
    }

    fn settle_end(
        &self,
        counters: &mut FxHashMap<u64, Counter<N>>,
        tenant: u64,
        (budget, default): (&Budget, &Budget),
        end: impl End,
        now: u64,
    ) {
        let counter = match counters.entry(tenant) {
            Entry::Occupied(held) => held.into_mut(),
            Entry::Vacant(_) if !Counter::<N>::taken_from_by(end) => return,
            Entry::Vacant(free) => {
                if !self.takes_place() {
                    let c = &mut self.fallbacks[1].lock().0;
                    c.true_up(default, TakingAlone(end), now);
                    mark_fallback(c);
                    return;
                }
                free.insert(Counter::default())
            }
        };
        counter.true_up(budget, end, now);
    }

    /// Reads the tenant's counter, or the matching fallback bucket under the default budget.
    pub(super) fn inspect<R, F: FnOnce(&Budget, &Counter<N>, &mut Judged<N>, u8) -> R>(
        &self,
        (budget, default): (&Budget, &Budget),
        ask: Ask<impl Size>,
        superseded: &Superseded,
        read: F,
    ) -> R {
        let fallback = |slot: usize, read: F| {
            let (counter, judged, _) = &mut *self.fallbacks[slot].lock();
            if counter.refill(default, ask.now) && is_superseded(superseded) {
                mark_fallback(counter);
            }
            read(default, counter, judged, 1 << slot)
        };
        if ask.tenant == 0 {
            return fallback(0, read);
        }
        let mut shard = self.shard(ask.tenant).0.lock();
        let Counted {
            counters,
            judged,
            dirty,
            ..
        } = &mut *shard;
        match counters.get_mut(&ask.tenant) {
            Some(counter) => {
                if counter.refill(budget, ask.now) && is_superseded(superseded) {
                    mark(ask.tenant, counter, dirty);
                }
                read(budget, counter, judged, 0)
            }
            None if self.held.load(Relaxed) >= TENANTS => {
                drop(shard);
                fallback(1, read)
            }
            None => read(budget, &Counter::default(), judged, 0),
        }
    }

    /// Return places under the shard's lock so a concurrent install cannot replace `held` before
    /// the debit.
    pub(super) fn sweep<'a>(
        &self,
        budget: impl Fn(u64) -> &'a Budget,
        now: u64,
        superseded: &Superseded,
    ) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let s = &mut *shard;
            let (counters, dirty) = (&mut s.counters, &mut s.dirty);
            let held = counters.len();
            let mark_refill = is_superseded(superseded);
            counters.retain(|&t, c| {
                let before = c.refilled_at;
                if c.filled(budget(t), now) {
                    mark(t, c, dirty);
                    false
                } else {
                    if mark_refill && c.refilled_at != before {
                        clear_dirty(dirty);
                    }
                    true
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
        for slot in &self.fallbacks {
            let c = &mut slot.lock().0;
            if c.refill(budget(0), now) && is_superseded(superseded) {
                mark_fallback(c);
            }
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
    pub(super) fn rows(&self, track: bool) -> Option<(Vec<Row<N>>, u32, [Counter<N>; 2])> {
        let mut rows = Vec::with_capacity(self.held.load(Relaxed));
        let mut blocked = 0;
        for (index, shard) in self.shards.iter().enumerate() {
            let mut shard = shard.0.lock();
            if shard.past_bound || shard.inherited {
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
        let fallbacks = self.fallbacks.each_ref().map(|s| {
            let c = &mut s.lock().0;
            if track {
                c.refilled_at &= TIME;
            }
            *c
        });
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
            held.past_bound = next.past_bound;
            held.inherited = next.inherited;
            held.dirty = None;
        }
        for (held, next) in fallbacks.iter_mut().zip(&mut next.fallbacks) {
            held.0 = next.get_mut().0;
        }
        self.held.store(*next.held.get_mut(), Relaxed);
    }

    #[cfg(feature = "controller")]
    pub(super) fn drain_dirty(&self, last_mask: u32) -> Drained<N> {
        let (mut rows, mut blocked, mut total) = (Vec::new(), 0, 0);
        for (index, shard) in self.shards.iter().enumerate() {
            let s = &mut *shard.0.lock();
            blocked |= u32::from(s.past_bound || s.inherited) << index;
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
        let mut fb_dirty = false;
        let fallbacks = self.fallbacks.each_ref().map(|s| {
            let c = &mut s.lock().0;
            fb_dirty |= c.refilled_at & DIRTY != 0;
            c.refilled_at &= TIME;
            *c
        });
        if rows.is_empty() && blocked == last_mask && !fb_dirty {
            return Drained::Unchanged(fallbacks);
        }
        rows.sort_unstable_by_key(|&(key, _)| key);
        rows.dedup_by_key(|(key, _)| *key);
        Drained::Rows(rows, blocked, fallbacks)
    }

    #[cfg(feature = "controller")]
    pub(super) fn reset_dirty(&self) {
        self.shards[0].0.lock().dirty = None;
    }

    #[cfg(feature = "controller")]
    pub(super) fn apply_delta(&self, next: &mut Self, limit: &Limit, now: u64) -> bool {
        let mut locked = self.shards.each_ref().map(|shard| shard.0.lock());
        let mut fallbacks = self.fallbacks.each_ref().map(Mutex::lock);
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
            held.dirty = None;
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
        for (held, patch) in fallbacks.iter_mut().zip(&mut next.fallbacks) {
            let mut row = patch.get_mut().0;
            row.refill(&limit.budget, now);
            held.0 = row;
        }
        self.held.store(next_held, Relaxed);
        true
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/limits/tenants/tests.rs"]
mod tests;
