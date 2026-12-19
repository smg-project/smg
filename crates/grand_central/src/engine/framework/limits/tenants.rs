//! The table of a limit by tenant: its shards, and the counters they hold.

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

/// The shards of one limit's table: requests of different tenants seldom
/// meet on one lock, and the upkeep's pass holds one shard's lock at a
/// time.
pub(super) const SHARDS: usize = 16;

/// One shard of a limit's table, on cache lines of its own: a request
/// whose tenant falls in the next shard writes neither this shard's lock
/// nor its map's header.
#[derive(Debug, Default)]
#[repr(align(128))]
pub(super) struct Shard<const N: usize>(Mutex<Counted<N>>);

/// A shard inherits the refund restriction separately from its local count.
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

/// The counters of one limit by tenant: [`SHARDS`] maps by a tenant's
/// fingerprint, and how many counters they hold together.
///
/// The count is exact. A new tenant takes its place by one compare and
/// swap before its counter enters a map, so the maps never hold more than
/// [`TENANTS`] together. A counter the upkeep's pass drops gives its place
/// back behind the drop: between the two a new tenant may pass uncounted
/// where a place was about to be free, and none is counted past the bound.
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

    /// Judges one request of `tenant` with `tokens` tokens at `now` under
    /// its shard's lock, and counts the answer there. A tenant the table
    /// does not hold takes a place first, and passes uncounted where the
    /// table is full. Beside [`Answer::WouldRefuse`] stands the amount that
    /// the request lacked ([`Judged::count`]), and beside each other answer
    /// none: the caller tells it with the lock free again.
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

    /// Takes a place for a new tenant's counter. `false` where the table
    /// holds [`TENANTS`] already.
    fn takes_place(&self) -> bool {
        let place = |held: usize| (held < TENANTS).then_some(held + 1);
        self.held.try_update(Relaxed, Relaxed, place).is_ok()
    }

    /// Looks at the request `ask` states under its tenant's shard's lock,
    /// as a limit that enforces does ([`Limit::enforce`]), holds the lock
    /// while the limits behind it answer (`rest`), and settles the request
    /// there.
    /// Returns what those limits answer with this limit's part in it
    /// ([`Passed`]), and whether the request passed this limit uncounted
    /// past the table's bound.
    ///
    /// A tenant the table does not hold has its whole budget. It takes
    /// its place only where it is charged, so a request that is refused
    /// leaves no counter behind. Where the table is full it is not judged:
    /// it passes uncounted, as under a limit that does not enforce.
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

    /// Trues `tenant`'s counter up at `now` by what `end` states, under
    /// its shard's lock ([`Counter::true_up`]), and counts the end's
    /// tokens there by kind ([`tell`]). A tenant the table does not hold
    /// has its whole budget: nothing is given back to it, and a debt takes
    /// a place for its counter first. Where the table is full the debt is
    /// dropped, as a new tenant's charge is there.
    ///
    /// `again` says a word made again ([`Charged::again`]), which cannot
    /// say whether the table counted its request. So a shard that has
    /// passed a tenant uncounted gives such a word nothing back: the
    /// tenant's counter there may be another request's, made since. The
    /// rule also covers passes on the preceding leader. A debt is taken
    /// as ever ([`TakingAlone`]).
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
        // As a limit by admission does: the plain slot writes no kind.
        if N == EVERY {
            tell(told, end);
        }
        if again && (*past_bound != 0 || *inherited) {
            self.settle_taking(counters, tenant, budget, end, now);
        } else {
            self.settle_end(counters, tenant, budget, end, now);
        }
    }

    /// Settles what `end` takes, and nothing that it would give back
    /// ([`TakingAlone`]), in the counter of `tenant` among `counters`: the
    /// end of a word made again, in a shard that has passed a tenant
    /// uncounted ([`Self::true_up`]). Out of line: such a shard is rare, and
    /// every other end runs no instruction of the parts held to zero.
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

    /// Settles `end` in the counter of `tenant` among `counters`, a
    /// shard's own under its lock ([`Self::true_up`]).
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
    }

    /// Runs `turn` with every shard's lock held.
    pub(super) fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        let _held = self.shards.each_ref().map(|shard| shard.0.lock());
        turn()
    }

    /// What the shards counted together: the requests judged, those passed
    /// uncounted past the bound, the counters held and the tokens told.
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

    /// Every counter with its tenant, in the tenants' order, and the mask
    /// of the shards that give a word made again nothing back
    /// ([`Self::true_up`]). `None` where the shards hold more than
    /// [`TENANTS`] together.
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

    /// Fills a table no request reaches yet with `rows`, and marks the
    /// shards of `refund_mask` as ones that give a word made again nothing
    /// back. `false` where a tenant comes twice.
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

    /// Takes over the counters, the refund marks and the places of `next`,
    /// a table no request reaches, under every shard's lock.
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
