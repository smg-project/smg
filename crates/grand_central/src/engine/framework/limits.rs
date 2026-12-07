//! The counters of an admission's limits: what each budget has spent, and
//! for whom.
//!
//! A limit gives a tenant, or every request of an admission's bindings, a
//! budget of requests and of tokens for a minute. This module keeps what
//! each has spent of it ([`Limit`]). A counter is a bucket: it starts
//! full, a charge takes from it, and it fills again evenly, the whole
//! budget in a minute and never past it. A request is charged once, as one
//! request and the tokens that its host states of its body.
//!
//! **Count-only.** A limit judges a request and counts its answer
//! ([`Answer`]). A request the limit has room for is charged. One it has
//! no room for takes nothing, and is counted as one the limit would
//! refuse.
//!
//! **In `enforce`.** A limit that enforces refuses the request it has no
//! room for ([`judge`]). The limits of one admission that enforce answer
//! a request together: each looks under its lock, and the locks are held
//! until the last has answered. A request that one of them refuses
//! charges no limit, and one that none refuses is charged in each. A
//! refusal says how long the request is kept out ([`Wait`]).
//!
//! **By tenant.** A limit by tenant keeps one counter for each tenant's
//! fingerprint, [`TENANTS`] at the most ([`Tenants`]). Past that bound a
//! new tenant passes uncounted, until a counter is dropped. The upkeep's
//! pass drops a counter that has filled again ([`Limit::sweep`]): a tenant
//! with no counter has its whole budget, so the table holds the tenants
//! whose budget is not full again and no others, each a minute behind its
//! last charge at the most, and longer only where a lease's end left it
//! in debt ([`true_up`]). A request that states no tenant passes such a
//! limit uncounted too. The log says each of the two causes once a
//! document, from the upkeep's pass and never from a request
//! ([`Limit::say`]).
//!
//! **Across a pushed document.** A limit's counters and its counts are
//! one value, which the limit at the same place of the next document
//! takes over where it counts by the same key ([`Limit::succeed`]). The
//! amounts are the next document's at once: a counter holds what was
//! spent, never what is left. The engine settles the counters at the
//! push ([`Limit::settle`]): the standing document's amounts pay each
//! counter the time it idled ahead of the push, and the next document's
//! pay the time behind it.
//!
//! **At a lease's end.** A limit of tokens trues up a request that it
//! charged ([`true_up`]). At a good end that states its counts, the
//! counter takes the output's tokens and the prompt's true count, less the
//! charge. That can give back, to nothing spent at the most, or leave the
//! counter in debt, which the refill pays. What a request was charged is
//! one word ([`Charged`]), kept from its decision to its lease's end.
//!
//! **By kind.** A limit may state a budget for a kind of token too: the
//! answer's tokens, the prompt's uncached tokens and its cached ones. Such
//! a limit keeps five numbers a counter, the order of [`AMOUNTS`], and a
//! limit that states no kind keeps the two it kept ([`Slot`]). Each runs
//! bodies of its own, so a limit with no kind pays one test for the
//! other's slot. Where the engine estimates a cached part of the body, a
//! decision charges that part to the cached budget and the rest to the
//! uncached one ([`Parted`]). With no estimate the whole body is uncached.
//! It charges nothing to the output, and a budget that is asked nothing
//! has room where it is not in debt ([`Size::asks`]). A good end corrects
//! each kind's budget by the counts it states, less what the decision
//! charged that budget ([`Ended`]), and the limit counts those tokens by
//! kind ([`KINDS`]).
//!
//! **Ahead of an estimate.** An estimate costs a naming of the request's
//! prompt. So the engine first asks the limits that enforce whether an
//! amount that needs no estimate keeps the request out ([`lacks_ahead`]).
//! Nothing is charged or counted there, and a request that one of them
//! keeps out is judged as with no estimate.

use std::{
    array,
    collections::hash_map::Entry,
    sync::{
        atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed},
        Arc, OnceLock,
    },
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tracing::warn;

use super::limit_hint::{Lack, Wait};
use crate::{
    document::spec::{RateLimitBy, MAX_ADMISSIONS, MAX_ADMISSION_LIMITS},
    engine::decision::LimitAmount,
};

/// The most tenants one limit counts. A new tenant past it passes the
/// limit uncounted ([`Answer::PastBound`]) until the upkeep's pass drops a
/// counter ([`Limit::sweep`]).
pub(crate) const TENANTS: usize = 65_536;

/// The shards of one limit's table: requests of different tenants seldom
/// meet on one lock, and the upkeep's pass holds one shard's lock at a
/// time.
const SHARDS: usize = 16;

/// A minute on the engine's clock, in microseconds: the time in which a
/// whole budget fills again.
const MINUTE_MICROS: f64 = 60_000_000.0;

/// The results a limit counts, as its series names them, in the order of
/// the counts a limit reads out ([`Limit::read`]). A limit that does not
/// enforce refuses no request, so its `refused` stands at zero.
pub(crate) const RESULTS: [&str; 5] = [
    "passed",
    "refused",
    "would-refuse",
    "no-tenant",
    "past-bound",
];

/// The amounts that a limit can state, in the order a refusal names them
/// ([`LimitAmount`]): a counter keeps what was spent of each in this
/// order. A limit counts the requests it refused, and those it would
/// refuse, by the first of them with no room ([`Counts`]).
pub(crate) const AMOUNTS: [LimitAmount; 5] = [
    LimitAmount::Requests,
    LimitAmount::Tokens,
    LimitAmount::OutputTokens,
    LimitAmount::UncachedTokens,
    LimitAmount::CachedTokens,
];

/// The amounts a limit that states no kind counts: the requests and the
/// tokens, the first two of [`AMOUNTS`].
const PLAIN: usize = 2;

/// The amounts a limit that states a kind counts: each of [`AMOUNTS`].
const EVERY: usize = AMOUNTS.len();

/// The kinds a limit tells its ends' tokens by, as its series names them,
/// in the order of the counts a limit reads out ([`Counts::told`]).
pub(crate) const KINDS: [&str; 3] = ["uncached", "cached", "output"];

/// What a request states of its size to the limits that judge it: its
/// tokens of every kind together, and what the engine knows of their kinds
/// at its decision. A judge's bodies are compiled once for each form, so a
/// request with no estimate runs the bodies it ran.
trait Size: Copy {
    /// What a request of this size asks of each amount at its decision, in
    /// the order of [`AMOUNTS`]: one request, and its tokens of every kind
    /// together. Of the output it asks nothing: nobody knows an answer's
    /// length.
    ///
    /// An amount that is asked nothing has room where it is not in debt:
    /// an end may take a counter past its budget, and the refill pays that
    /// back.
    ///
    /// A counter is handed the first `N` alone, the amounts it keeps: one
    /// of two numbers runs its loops over two, as it did.
    fn asks<const N: usize>(self) -> [f64; N];
}

/// A body of so many tokens with no estimate of a cached part: the whole
/// of it is asked of the uncached input, and nothing of the cached input.
impl Size for f64 {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let every = [1.0, self, 0.0, self, 0.0];
        array::from_fn(|at| every[at])
    }
}

/// A body of `tokens` tokens of which the engine estimates `cached` as
/// held in a cache ([`Held`]): that part is asked of the cached input, and
/// the rest of the body of the uncached input.
#[derive(Clone, Copy, Debug)]
struct Parted {
    tokens: f64,
    cached: f64,
}

impl Size for Parted {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let uncached = self.tokens - self.cached;
        let every = [1.0, self.tokens, 0.0, uncached, self.cached];
        array::from_fn(|at| every[at])
    }
}

/// A body of so many tokens ahead of its estimate ([`lacks_ahead`]): the
/// amounts that need none are asked as ever, and each input kind is asked
/// nothing, so it keeps the request out where it is in debt and nowhere
/// else.
#[derive(Clone, Copy, Debug)]
struct Ahead(f64);

impl Size for Ahead {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let every = [1.0, self.0, 0.0, 0.0, 0.0];
        array::from_fn(|at| every[at])
    }
}

/// The cause a limit latches where it passes a request that states no
/// tenant uncounted.
const NO_TENANT: u8 = 1;

/// The cause a limit latches where it passes a new tenant uncounted past
/// its bound.
const PAST_BOUND: u8 = 2;

/// What a limit answered one request, at the place of its word among
/// [`RESULTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The limit had room, and the request is charged.
    Passed = 0,
    /// The limit enforces and had no room: the request is refused, and
    /// takes nothing of any limit ([`judge`]).
    Refused = 1,
    /// The limit had no room, and does not enforce. The request takes
    /// nothing of it and goes on.
    WouldRefuse = 2,
    /// The request states no tenant: it passes a limit by tenant uncounted.
    NoTenant = 3,
    /// The limit counts [`TENANTS`] already: a new tenant passes uncounted.
    PastBound = 4,
}

/// One amount of a limit for a minute, and what it fills again in a
/// microsecond. An amount the limit does not state is infinite: a request
/// always has room in it, and a refill gives back whatever was taken of
/// it.
#[derive(Clone, Copy, Debug)]
struct Amount {
    whole: f64,
    a_micro: f64,
}

/// A limit's amounts, in the order of [`AMOUNTS`]. A counter reads as many
/// of them as it keeps numbers, from the first.
#[derive(Clone, Copy, Debug)]
struct Budget([Amount; AMOUNTS.len()]);

impl Budget {
    /// The budget of a limit that states `amounts` for a minute, in the
    /// order of [`AMOUNTS`], in a host that holds `share` of them.
    fn of(amounts: [Option<u32>; AMOUNTS.len()], share: f64) -> Self {
        Self(amounts.map(|stated| {
            let whole = stated.map_or(f64::INFINITY, |stated| f64::from(stated) * share);
            Amount {
                whole,
                a_micro: whole / MINUTE_MICROS,
            }
        }))
    }

    /// Which amounts the limit states, in the order of [`AMOUNTS`].
    fn states(&self) -> [bool; AMOUNTS.len()] {
        self.0.map(|amount| amount.whole.is_finite())
    }
}

/// One counter: what its key has spent of a limit's amounts, the first `N`
/// of [`AMOUNTS`], and the engine's clock at its last refill, in
/// microseconds. A limit that states no kind keeps two numbers:
/// twenty-four bytes, and with its key a table's slot of thirty-two. A
/// limit that states a kind keeps the five: forty-eight bytes, and a slot
/// of fifty-six.
///
/// It holds what was spent and not what is left. So a counter that was
/// never charged and one that has filled again are one value, the default,
/// and a changed amount moves no word of a counter.
#[derive(Clone, Copy, Debug)]
struct Counter<const N: usize> {
    spent: [f64; N],
    refilled_at: u64,
}

impl<const N: usize> Default for Counter<N> {
    fn default() -> Self {
        Self {
            spent: [0.0; N],
            refilled_at: 0,
        }
    }
}

impl<const N: usize> Counter<N> {
    /// Gives back what `budget` fills again between the last refill and
    /// `now`, to nothing spent at the most.
    ///
    /// A `now` at or behind the last refill gives nothing back and leaves
    /// the stamp where it is: moving it back would pay the same stretch of
    /// time out twice at the next refill.
    fn refill(&mut self, budget: &Budget, now: u64) {
        let since = now.saturating_sub(self.refilled_at);
        if since == 0 {
            return;
        }
        let since = since as f64;
        for (spent, amount) in self.spent.iter_mut().zip(&budget.0) {
            *spent = (*spent - since * amount.a_micro).max(0.0);
        }
        self.refilled_at = now;
    }

    /// Charges one request of `tokens` tokens at `now`, where each amount
    /// of `budget` has room for what the request asks of it
    /// ([`Size::asks`]). Returns whether they had: with no room in one,
    /// the counter takes nothing.
    fn charge(&mut self, budget: &Budget, tokens: impl Size, now: u64) -> bool {
        self.refill(budget, now);
        let mut stands = self.spent.iter().zip(tokens.asks::<N>()).zip(&budget.0);
        let room = stands.all(|((spent, ask), amount)| spent + ask <= amount.whole);
        if room {
            self.take(tokens);
        }
        room
    }

    /// How long what the counter has spent of `budget` keeps one request
    /// of `tokens` tokens out: the longest wait of its amounts, and no
    /// wait where each has room. The counter is read as it stands: its
    /// caller filled it again first ([`Self::refill`]).
    ///
    /// It says no wait exactly where [`Self::charge`] finds room.
    fn wait(&self, budget: &Budget, tokens: impl Size) -> Wait {
        let stands = self.spent.iter().zip(tokens.asks::<N>()).zip(&budget.0);
        let waits = stands.map(|((spent, asked), amount)| {
            let lack = Lack {
                asked,
                spent: *spent,
                budget: amount.whole,
            };
            lack.wait()
        });
        waits.reduce(Wait::max).unwrap_or(Wait::None)
    }

    /// The first amount of `budget` that has no room for one request of
    /// `tokens` tokens, in the order a refusal names them. Asked of a
    /// counter that keeps the request out ([`Self::wait`],
    /// [`Self::charge`]): one of its amounts lacks then, and where the
    /// ones ahead of the counter's last have room, it is the last. The
    /// counter is read as it stands.
    fn lacks(&self, budget: &Budget, tokens: impl Size) -> LimitAmount {
        let stands = AMOUNTS.into_iter().zip(self.spent).zip(tokens.asks::<N>());
        let mut named = LimitAmount::Requests;
        for (((amount, spent), ask), of) in stands.zip(&budget.0) {
            named = amount;
            if spent + ask > of.whole {
                break;
            }
        }
        named
    }

    /// The amount that keeps one request of `tokens` tokens out
    /// ([`Self::lacks`]), and `None` where each amount has room for it
    /// ([`Self::wait`]).
    fn kept_out_by(&self, budget: &Budget, tokens: impl Size) -> Option<LimitAmount> {
        (self.wait(budget, tokens) != Wait::None).then(|| self.lacks(budget, tokens))
    }

    /// Takes one request of `tokens` tokens with no question of room: its
    /// caller looked first ([`Self::wait`]).
    fn take(&mut self, tokens: impl Size) {
        for (spent, ask) in self.spent.iter_mut().zip(tokens.asks::<N>()) {
            *spent += ask;
        }
    }

    /// Whether the counter has filled again by `now`: nothing of `budget`
    /// is spent.
    fn filled(&mut self, budget: &Budget, now: u64) -> bool {
        self.refill(budget, now);
        self.spent.iter().all(|spent| *spent <= 0.0)
    }

    /// Trues the counter up at `now` by what a request's good end states,
    /// less what the request was charged ([`End::deltas`]): each amount of
    /// tokens the counter keeps takes its part. The counter fills again
    /// first. A part below zero gives back, to nothing spent at the most:
    /// a budget is never more than full. A part above what is left leaves
    /// the counter in debt, which the refill pays.
    ///
    /// A give-back is exact while that much stayed spent, from the
    /// request's charge on. Where less stayed spent and the counter was
    /// charged again, it gives back what the refill had already paid: the
    /// request's overcharge at the most.
    fn true_up(&mut self, budget: &Budget, end: impl End, now: u64) {
        self.refill(budget, now);
        // The requests stand first, and an end moves none of them.
        for (spent, delta) in self.spent.iter_mut().skip(1).zip(end.deltas()) {
            *spent = (*spent + delta).max(0.0);
        }
    }

    /// Whether `end` takes from this counter where it holds nothing spent:
    /// a part of one of its amounts is above zero. A part at or below zero
    /// gives back, and a full budget takes nothing back.
    fn taken_from_by(end: impl End) -> bool {
        let parts = end.deltas();
        let kept = N.saturating_sub(1);
        parts.iter().take(kept).any(|part| *part > 0.0)
    }
}

/// What a good end hands the counters of the limits that charged its
/// request ([`true_up`]): the whole of its counts ([`Ended`]), or the one
/// number that a limit with no kind reads, where no limit of the list
/// states a kind.
trait End: Copy {
    /// What the end adds to each amount of tokens, in the order of
    /// [`AMOUNTS`] behind the requests. A counter of two numbers reads
    /// the first alone.
    fn deltas(self) -> [f64; EVERY - 1];

    /// The end's tokens by kind, in the order of [`KINDS`].
    fn kinds(self) -> [u64; KINDS.len()];
}

/// The end of a request that no limit by kind charged: what it adds to the
/// tokens of every kind together, its answer's tokens and its prompt's
/// true count, less the tokens charged. It tells no tokens by kind.
impl End for f64 {
    #[inline(always)]
    fn deltas(self) -> [f64; EVERY - 1] {
        [self, 0.0, 0.0, 0.0]
    }

    #[inline(always)]
    fn kinds(self) -> [u64; KINDS.len()] {
        [0; KINDS.len()]
    }
}

/// An end as a table settles a word made again in a shard that has passed
/// a tenant uncounted ([`Tenants::true_up`]): what the end takes of each
/// amount, and nothing that it would give back. Its tokens are counted by
/// kind as the end's own.
#[derive(Clone, Copy, Debug)]
struct TakingAlone<E>(E);

impl<E: End> End for TakingAlone<E> {
    #[inline]
    fn deltas(self) -> [f64; EVERY - 1] {
        self.0.deltas().map(|part| part.max(0.0))
    }

    #[inline]
    fn kinds(self) -> [u64; KINDS.len()] {
        self.0.kinds()
    }
}

/// The parts of one good end, as a list of limits with a limit by kind
/// reads them ([`true_up_by_kind`]): made once an end, and read by each
/// limit of its word.
#[derive(Clone, Copy, Debug)]
struct Ended {
    /// What the end adds to each amount of tokens ([`End::deltas`]).
    deltas: [f64; EVERY - 1],
    /// The end's tokens by kind ([`End::kinds`]).
    kinds: [u64; KINDS.len()],
}

impl End for &Ended {
    #[inline]
    fn deltas(self) -> [f64; EVERY - 1] {
        self.deltas
    }

    #[inline]
    fn kinds(self) -> [u64; KINDS.len()] {
        self.kinds
    }
}

/// What the requests judged under one lock were answered: how many the
/// limit charged, how many it refused, and how many it had no room for
/// and let go on. The last two are counted by the first amount that had
/// no room, the first `N` of [`AMOUNTS`]: the ones a counter of that lock
/// keeps. Counted under that lock, so a judged request writes no word of
/// its own for its count.
///
/// Its counts lie in their written order, the pass count first: the one
/// that every charged request writes then lies on the cache line of the
/// lock it is counted under, in a shard and in the state of a limit that
/// states no kind ([`Shard`], [`State`]).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Judged<const N: usize> {
    passed: u64,
    refused: [u64; N],
    would_refuse: [u64; N],
}

impl<const N: usize> Default for Judged<N> {
    fn default() -> Self {
        Self {
            passed: 0,
            refused: [0; N],
            would_refuse: [0; N],
        }
    }
}

/// Counts one request in `counts` under `amount`, at that amount's place
/// among [`AMOUNTS`]. An amount that the lock's counters do not keep
/// counts nowhere.
fn count_by<const N: usize>(counts: &mut [u64; N], amount: LimitAmount) {
    if let Some(count) = counts.get_mut(amount as usize) {
        *count += 1;
    }
}

impl<const N: usize> Judged<N> {
    /// Adds the counts of `other`: what another lock of the same limit
    /// counted.
    fn add(&mut self, other: &Self) {
        self.passed += other.passed;
        for (sum, count) in self.refused.iter_mut().zip(other.refused) {
            *sum += count;
        }
        for (sum, count) in self.would_refuse.iter_mut().zip(other.would_refuse) {
            *sum += count;
        }
    }

    /// Counts one request by whether the limit had `room` for it, and
    /// names the answer. A request the limit had no room for is counted
    /// under the amount that `lacks` names, which is asked for it alone.
    fn count(&mut self, room: bool, lacks: impl FnOnce() -> LimitAmount) -> Answer {
        if room {
            self.passed += 1;
            Answer::Passed
        } else {
            count_by(&mut self.would_refuse, lacks());
            Answer::WouldRefuse
        }
    }

    /// Settles one request that a limit that enforces looked at, where
    /// every such limit of its admission has answered: `passed` is their
    /// answer so far ([`Passed`]), and what this returns is their answer
    /// with this limit's part in it. A request that goes on is charged in
    /// `counter` and counted as passed. One that this limit keeps out, by
    /// `wait`, is counted as refused under the first amount of `budget`
    /// with no room for it, and its answer names that amount where it
    /// stands ahead of the one named so far. One that another limit alone
    /// refuses takes nothing and counts nothing here.
    fn settle<W>(
        &mut self,
        counter: &mut Counter<N>,
        budget: &Budget,
        tokens: impl Size,
        wait: Wait,
        passed: Passed<W>,
    ) -> Passed<W> {
        match passed {
            Ok(word) => {
                counter.take(tokens);
                self.passed += 1;
                Ok(word)
            }
            Err(first) if wait != Wait::None => {
                let amount = counter.lacks(budget, tokens);
                count_by(&mut self.refused, amount);
                Err(Some(first.map_or(amount, |first| first.min(amount))))
            }
            Err(first) => Err(first),
        }
    }
}

/// One shard of a limit's table, on cache lines of its own: a request
/// whose tenant falls in the next shard writes neither this shard's lock
/// nor its map's header.
#[derive(Debug, Default)]
#[repr(align(128))]
struct Shard<const N: usize>(Mutex<Counted<N>>);

/// What one shard holds under its lock: its tenants' counters, the answers
/// of the requests judged there, the new tenants that passed there
/// uncounted past the table's bound, and the tokens that its tenants' ends
/// told, by kind ([`Told`]).
#[derive(Debug)]
struct Counted<const N: usize> {
    counters: FxHashMap<u64, Counter<N>>,
    judged: Judged<N>,
    past_bound: u64,
    told: Told,
}

impl<const N: usize> Default for Counted<N> {
    fn default() -> Self {
        Self {
            counters: FxHashMap::default(),
            judged: Judged::default(),
            past_bound: 0,
            told: Told::default(),
        }
    }
}

/// The tokens that the ends of a lock's requests told, by kind, in the
/// order of [`KINDS`]. A limit that states no kind writes none of them,
/// beside a limit by kind too: three words a lock, which a shard holds
/// inside its own line.
type Told = [u64; KINDS.len()];

/// Adds the tokens of `end` to `told`, kind by kind. The end of a list
/// with no limit by kind tells none, and nothing is written for it.
#[inline]
fn tell(told: &mut Told, end: impl End) {
    for (sum, part) in told.iter_mut().zip(end.kinds()) {
        *sum += part;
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
struct Tenants<const N: usize> {
    shards: [Shard<N>; SHARDS],
    held: AtomicUsize,
}

impl<const N: usize> Tenants<N> {
    /// The shard of `tenant`, by the bits of its fingerprint above its low
    /// word: a fingerprint is mixed over all its bits, and the shard's own
    /// map buckets a key by other bits than these.
    fn shard(&self, tenant: u64) -> &Shard<N> {
        // A power of two of shards, so the mask names one of them.
        &self.shards[(tenant >> 32) as usize & (SHARDS - 1)]
    }

    /// Judges one request of `tenant` with `tokens` tokens at `now` under
    /// its shard's lock, and counts the answer there. A tenant the table
    /// does not hold takes a place first, and passes uncounted where the
    /// table is full.
    fn charge(&self, tenant: u64, budget: &Budget, tokens: impl Size, now: u64) -> Answer {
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
                    return Answer::PastBound;
                }
                free.insert(Counter::default())
            }
        };
        let room = counter.charge(budget, tokens, now);
        judged.count(room, || counter.lacks(budget, tokens))
    }

    /// Takes a place for a new tenant's counter. `false` where the table
    /// holds [`TENANTS`] already.
    fn takes_place(&self) -> bool {
        let place = |held: usize| (held < TENANTS).then_some(held + 1);
        self.held.try_update(Relaxed, Relaxed, place).is_ok()
    }

    /// Looks at the request `ask` states under its tenant's shard's lock,
    /// as a limit that enforces does ([`Limit::enforce`]), holds the lock
    /// while the limits of `rest` answer, and settles the request there.
    /// Returns what those limits answer with this limit's part in it
    /// ([`Passed`]), and whether the request passed this limit uncounted
    /// past the table's bound.
    ///
    /// A tenant the table does not hold has its whole budget. It takes
    /// its place only where it is charged, so a request that is refused
    /// leaves no counter behind. Where the table is full it is not judged:
    /// it passes uncounted, as under a limit that does not enforce.
    fn enforce<W: Marks, S: Size>(
        &self,
        budget: &Budget,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: &[Limit],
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
                let passed = enforced(rest, ask, longest);
                let passed = judged.settle(counter, budget, ask.tokens, wait, passed);
                (passed, false)
            }
            Entry::Vacant(_) if self.held.load(Relaxed) >= TENANTS => {
                let passed = enforced(rest, ask, longest);
                *past_bound += u64::from(passed.is_ok());
                (passed, passed.is_ok())
            }
            Entry::Vacant(free) => {
                let mut counter = Counter::default();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = enforced(rest, ask, longest);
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
    /// shard's count of those passes never falls, so the rule stands there
    /// for as long as the limit keeps its counters. A debt is taken as
    /// ever ([`TakingAlone`]), and a shard that has counted every tenant
    /// settles both ways.
    fn true_up(&self, tenant: u64, budget: &Budget, end: impl End, now: u64, again: bool) {
        let mut shard = self.shard(tenant).0.lock();
        let Counted {
            counters,
            past_bound,
            told,
            ..
        } = &mut *shard;
        // As a limit by admission does: the plain slot writes no kind.
        if N == EVERY {
            tell(told, end);
        }
        if again && *past_bound != 0 {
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

    /// Looks at the request `ask` states, which a limit of its admission
    /// refused, as a limit that does not enforce does ([`Limit::look`]):
    /// it is counted as one the limit would refuse where its tenant's
    /// counter has no room for it, under the first amount with none.
    /// Nothing is taken. A tenant the table does not hold takes no place:
    /// it has its whole budget, and is not judged where the table is full.
    fn look<S: Size>(&self, budget: &Budget, ask: Ask<S>) {
        let mut shard = self.shard(ask.tenant).0.lock();
        let lacks = match shard.counters.get_mut(&ask.tenant) {
            Some(counter) => {
                counter.refill(budget, ask.now);
                counter.kept_out_by(budget, ask.tokens)
            }
            None if self.held.load(Relaxed) >= TENANTS => None,
            None => Counter::<N>::default().kept_out_by(budget, ask.tokens),
        };
        if let Some(amount) = lacks {
            count_by(&mut shard.judged.would_refuse, amount);
        }
    }

    /// Whether the counter of the tenant of `ask` has no room for the
    /// request `ask` states, ahead of its estimate ([`Limit::keeps_out`]):
    /// read under the shard's lock, with nothing counted and nothing
    /// taken. A tenant the table does not hold has its whole budget and
    /// takes no place. Where the table is full it is not judged, as a
    /// limit that enforces passes it uncounted.
    fn keeps_out(&self, budget: &Budget, ask: Ask<Ahead>) -> bool {
        let mut shard = self.shard(ask.tenant).0.lock();
        let wait = match shard.counters.get_mut(&ask.tenant) {
            Some(counter) => {
                counter.refill(budget, ask.now);
                counter.wait(budget, ask.tokens)
            }
            None if self.held.load(Relaxed) >= TENANTS => Wait::None,
            None => Counter::<N>::default().wait(budget, ask.tokens),
        };
        wait != Wait::None
    }

    /// The upkeep's pass at `now`: drops every counter that has filled
    /// again under `budget`, one shard's lock at a time, and gives the
    /// places back. A shard that falls to a quarter of its slots gives the
    /// rest of them back too, so a limit's table follows the tenants it
    /// counts down as well as up.
    fn sweep(&self, budget: &Budget, now: u64) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let counters = &mut shard.counters;
            let held = counters.len();
            counters.retain(|_, counter| !counter.filled(budget, now));
            let dropped = held - counters.len();
            if dropped != 0 && counters.len().saturating_mul(4) <= counters.capacity() {
                counters.shrink_to_fit();
            }
            drop(shard);
            if dropped != 0 {
                self.held.fetch_sub(dropped, Relaxed);
            }
        }
    }
}

/// What a limit by admission holds under its one lock: its counter, the
/// answers of the requests judged there, and the tokens that their ends
/// told, by kind ([`Told`]).
type Whole<const N: usize> = (Counter<N>, Judged<N>, Told);

/// A limit's counters by its key, each of `N` amounts.
#[derive(Debug)]
enum Counters<const N: usize> {
    /// One counter for every request of the admission's bindings.
    Admission(Mutex<Whole<N>>),
    /// One counter a tenant.
    Tenants(Box<Tenants<N>>),
}

impl<const N: usize> Counters<N> {
    /// The counters of a limit by `by` that has counted nothing.
    fn new(by: RateLimitBy) -> Self {
        match by {
            RateLimitBy::Tenant => Self::Tenants(Box::default()),
            RateLimitBy::Admission => Self::Admission(Mutex::default()),
        }
    }
}

/// A limit's counters, in the slot that its limit asks for. Each slot's
/// bodies are compiled apart ([`Counters`]), so a limit runs its own
/// slot's alone, behind the one test of which it holds.
#[derive(Debug)]
enum Slot {
    /// Of a limit that states no kind: the requests and the tokens, a slot
    /// of thirty-two bytes.
    Plain(Counters<PLAIN>),
    /// Of a limit that states a kind: each amount, a slot of fifty-six
    /// bytes.
    ByKind(Counters<EVERY>),
}

/// What a limit keeps across the documents that hold it at one place by
/// one key and in one slot: its counters, and the requests it passed for
/// want of a tenant.
///
/// On cache lines of its own, as a [`Shard`] is: every request of an
/// admission's bindings takes the one lock of a limit by admission, and no
/// write beside the state lands on that lock's lines. A request that such
/// a limit charges writes the first of them alone where the limit states
/// no kind: the lock's byte, the counter and the pass count ([`Judged`]).
/// With the longer counter of a limit that states a kind it writes two at
/// the most.
#[derive(Debug)]
#[repr(align(128))]
struct State {
    counters: Slot,
    no_tenant: AtomicU64,
}

impl State {
    /// The state of a limit by `by` that has counted nothing, in the slot
    /// of a limit that states a kind where `by_kind` says so.
    fn new(by: RateLimitBy, by_kind: bool) -> Self {
        let counters = if by_kind {
            Slot::ByKind(Counters::new(by))
        } else {
            Slot::Plain(Counters::new(by))
        };
        Self {
            counters,
            no_tenant: AtomicU64::new(0),
        }
    }
}

/// One limit of an admission: its key, its budget and its mode under the
/// document in force, the state it keeps across documents
/// ([`Limit::succeed`]), and what it has said under this one
/// ([`Limit::say`]).
#[derive(Debug)]
pub(crate) struct Limit {
    by: RateLimitBy,
    budget: Budget,
    /// Whether the limit states an amount of tokens: of every kind
    /// together, or of one kind ([`Self::counts_tokens`]).
    counts_tokens: bool,
    /// Whether the limit states a kind's budget: its counters then keep
    /// each amount ([`Slot::ByKind`]).
    by_kind: bool,
    /// Whether the limit refuses the request it has no room for: the
    /// document's `enforce`. One that does not counts it and lets it go on.
    enforces: bool,
    /// Made at the limit's first request, where the limit took over none.
    state: OnceLock<Arc<State>>,
    /// The causes for which the limit passed a request uncounted under
    /// this document ([`NO_TENANT`], [`PAST_BOUND`]).
    latched: AtomicU8,
    /// Those of them the log has said.
    said: AtomicU8,
}

impl Limit {
    /// A limit by `by` that states `requests` or `tokens` for a minute, or
    /// both, in a host that holds `share` of them. Its counters start
    /// full, and it refuses no request ([`Self::enforcing`]).
    pub(crate) fn new(
        by: RateLimitBy,
        requests: Option<u32>,
        tokens: Option<u32>,
        share: f64,
    ) -> Self {
        Self {
            by,
            budget: Budget::of([requests, tokens, None, None, None], share),
            counts_tokens: tokens.is_some(),
            by_kind: false,
            enforces: false,
            state: OnceLock::new(),
            latched: AtomicU8::new(0),
            said: AtomicU8::new(0),
        }
    }

    /// The limit with the budgets of `kinds` for a minute, where it states
    /// one: the output's tokens, the uncached input's and the cached
    /// input's, the order of [`AMOUNTS`] behind the first two, in a host
    /// that holds `share` of them. A limit that states a kind counts
    /// tokens, and its counters keep each amount ([`Slot::ByKind`]). With
    /// no kind stated the limit is as it was.
    ///
    /// Called where the limit is made, ahead of its first request: a
    /// limit that was charged keeps the counters it made.
    #[must_use]
    pub(crate) fn with_kinds(mut self, kinds: [Option<u32>; EVERY - PLAIN], share: f64) -> Self {
        let [output, uncached, cached] = kinds;
        let stated = Budget::of([None, None, output, uncached, cached], share);
        for (amount, kind) in self.budget.0.iter_mut().zip(stated.0).skip(PLAIN) {
            *amount = kind;
        }
        self.by_kind = kinds.iter().any(Option::is_some);
        self.counts_tokens |= self.by_kind;
        self
    }

    /// The limit in the mode its document writes: one that `enforces`
    /// refuses the request it has no room for ([`judge`]). The word is the
    /// document's in force: a limit that takes over a standing one's
    /// counters ([`Self::succeed`]) judges by its own.
    #[must_use]
    pub(crate) fn enforcing(mut self, enforces: bool) -> Self {
        self.enforces = enforces;
        self
    }

    /// Whether the limit refuses the request it has no room for
    /// ([`Self::enforcing`]).
    pub(crate) const fn enforces(&self) -> bool {
        self.enforces
    }

    /// Whose budget the limit is.
    pub(crate) const fn by(&self) -> RateLimitBy {
        self.by
    }

    /// Whether the limit states an amount of tokens, of every kind
    /// together or of one kind: it then charges each request's size, which
    /// its host counts for it, and reads each request's end.
    pub(crate) const fn counts_tokens(&self) -> bool {
        self.counts_tokens
    }

    /// Whether the limit states a kind's budget ([`Self::with_kinds`]).
    pub(crate) const fn counts_by_kind(&self) -> bool {
        self.by_kind
    }

    /// Whether the limit states the budget of an input kind, the uncached
    /// input's or the cached input's: a decision that estimates the cached
    /// part of its request's body charges such a limit by the estimate
    /// ([`judge_estimated`]). A limit that states the output's budget alone
    /// reads no part of a body, and takes none.
    pub(crate) fn takes_estimate(&self) -> bool {
        let [.., uncached, cached] = self.budget.states();
        uncached || cached
    }

    /// The limit's state: its own, made here, where it took over none.
    fn state(&self) -> &Arc<State> {
        self.state
            .get_or_init(|| Arc::new(State::new(self.by, self.by_kind)))
    }

    /// Takes over what `standing` has counted, the limit at this one's
    /// place under the document before, where both count by the same key
    /// and in the same slot: its counters and its counts. The two then
    /// share that state, so a request decided under either document is
    /// charged in one counter. A limit of another key keeps its own
    /// state, and starts full. So does a limit that states its first
    /// kind, and one that states its last no more: its counters keep
    /// other numbers than the standing one's ([`Slot`]).
    ///
    /// Called ahead of this limit's first charge: a limit that has been
    /// charged keeps the state it made.
    ///
    /// A counter is refilled where it is charged, by the amounts of the
    /// limit that charges it. So the engine settles `standing` at the
    /// push ([`Self::settle`]): the time a counter idled ahead of it is
    /// paid by the amounts of `standing`, and this limit's amounts pay
    /// the time behind it alone.
    pub(crate) fn succeed(&self, standing: &Self) {
        if self.by == standing.by && self.by_kind == standing.by_kind {
            // A limit that was charged already keeps its own: nothing to do.
            let _ = self.state.set(Arc::clone(standing.state()));
        }
    }

    /// Judges one request at `now`, the engine's clock in microseconds,
    /// and counts the answer: the request of the tenant whose fingerprint
    /// is `tenant`, zero where it states none, with `tokens` tokens of
    /// its body as its host states them. A request the limit has room for
    /// is charged; one it has no room for takes nothing.
    ///
    /// In line at each judge ([`judge`], [`judge_marking`]): it stood in
    /// line while one judge called it, and the judge that marks is a second
    /// caller, which would put it out of line for both.
    #[inline(always)]
    pub(crate) fn charge(&self, tenant: u64, tokens: u32, now: u64) -> Answer {
        self.charge_sized(tenant, f64::from(tokens), now)
    }

    /// [`Self::charge`] by the size its request states in one of the forms
    /// a judge hands ([`Size`]): the body alone, or the body with the part
    /// of it that the engine estimates as cached. In line at each judge,
    /// as [`Self::charge`] is.
    #[inline(always)]
    fn charge_sized(&self, tenant: u64, tokens: impl Size, now: u64) -> Answer {
        let state = self.state();
        match &state.counters {
            Slot::Plain(counters) => self.charge_in(counters, state, tenant, tokens, now),
            Slot::ByKind(counters) => self.charge_in(counters, state, tenant, tokens, now),
        }
    }

    /// [`Self::charge`] in `counters`, the limit's own, of `N` amounts.
    #[inline(always)]
    fn charge_in<const N: usize>(
        &self,
        counters: &Counters<N>,
        state: &State,
        tenant: u64,
        tokens: impl Size,
        now: u64,
    ) -> Answer {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged, _) = &mut *held;
                let room = counter.charge(&self.budget, tokens, now);
                judged.count(room, || counter.lacks(&self.budget, tokens))
            }
            Counters::Tenants(tenants) => {
                if tenant == 0 {
                    state.no_tenant.fetch_add(1, Relaxed);
                    self.latch(NO_TENANT);
                    return Answer::NoTenant;
                }
                let answer = tenants.charge(tenant, &self.budget, tokens, now);
                if answer == Answer::PastBound {
                    self.latch(PAST_BOUND);
                }
                answer
            }
        }
    }

    /// Looks at the request `ask` states under the limit's lock, holds the
    /// lock while the limits of `rest` answer ([`enforced`]), and settles
    /// the request then ([`Judged::settle`]): one that goes on is charged
    /// and counted as passed, and one this limit keeps out is counted as
    /// refused, under the first amount with no room. `longest` takes this
    /// limit's wait where it is the longest so far. Returns the answer of
    /// this limit and those of `rest` ([`Passed`]): for a request that goes
    /// on the word of the limits that charged it, and for one that does not
    /// the first amount with no room among them.
    ///
    /// A request that states no tenant passes a limit by tenant uncounted,
    /// and so does a new tenant past the table's bound. Each is counted so
    /// where the request goes on: a limit passes no request that another
    /// refuses. Such a limit charged nothing, and the word says so.
    fn enforce<W: Marks, S: Size>(
        &self,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        let state = self.state();
        match &state.counters {
            Slot::Plain(counters) => self.enforce_in(counters, state, ask, longest, rest),
            Slot::ByKind(counters) => self.enforce_kinds(counters, state, ask, longest, rest),
        }
    }

    /// [`Self::enforce`] in the counters of a limit that states a kind, out
    /// of line, as its true-up is ([`Self::true_up_kinds`]): the judge of a
    /// limit that states none keeps the size it had.
    #[inline(never)]
    fn enforce_kinds<W: Marks, S: Size>(
        &self,
        counters: &Counters<EVERY>,
        state: &State,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        self.enforce_in(counters, state, ask, longest, rest)
    }

    /// [`Self::enforce`] in `counters`, the limit's own, of `N` amounts.
    fn enforce_in<W: Marks, S: Size, const N: usize>(
        &self,
        counters: &Counters<N>,
        state: &State,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged, _) = &mut *held;
                counter.refill(&self.budget, ask.now);
                let wait = counter.wait(&self.budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = enforced::<W, S>(rest, ask, longest);
                let passed = judged.settle(counter, &self.budget, ask.tokens, wait, passed);
                passed.map(|rest| rest.behind(true))
            }
            Counters::Tenants(_) if ask.tenant == 0 => {
                let passed = enforced::<W, S>(rest, ask, longest);
                if passed.is_ok() {
                    state.no_tenant.fetch_add(1, Relaxed);
                    self.latch(NO_TENANT);
                }
                passed.map(|rest| rest.behind(false))
            }
            Counters::Tenants(tenants) => {
                let (passed, past_bound) =
                    tenants.enforce::<W, S>(&self.budget, ask, longest, rest);
                if past_bound {
                    self.latch(PAST_BOUND);
                }
                passed.map(|rest| rest.behind(!past_bound))
            }
        }
    }

    /// Trues up the counter of a request that the limit charged, at `now`
    /// and by what `end` states ([`Counter::true_up`]): the one counter of
    /// a limit by admission, and under a limit by tenant the counter of
    /// `tenant`. A limit that states a kind counts the end's tokens by
    /// kind there too ([`tell`]). It moves no count of the limit's
    /// answers: a request is counted once, at its first decision.
    ///
    /// `again` says a word made again. A limit by admission holds one
    /// counter, which no request passes uncounted: it settles such a word
    /// both ways. A table by tenant gives it nothing back in a shard that
    /// has passed a tenant uncounted ([`Tenants::true_up`]).
    fn true_up(&self, tenant: u64, end: impl End, now: u64, again: bool) {
        match &self.state().counters {
            Slot::Plain(counters) => self.true_up_in(counters, tenant, end, now, again),
            Slot::ByKind(counters) => self.true_up_kinds(counters, tenant, end, now, again),
        }
    }

    /// [`Self::true_up`] in the counters of a limit that states a kind, out
    /// of line: a limit that states none runs its own slot's body alone,
    /// behind the one test of which it holds.
    #[inline(never)]
    fn true_up_kinds(
        &self,
        counters: &Counters<EVERY>,
        tenant: u64,
        end: impl End,
        now: u64,
        again: bool,
    ) {
        self.true_up_in(counters, tenant, end, now, again);
    }

    /// [`Self::true_up`] in `counters`, the limit's own, of `N` amounts.
    fn true_up_in<const N: usize>(
        &self,
        counters: &Counters<N>,
        tenant: u64,
        end: impl End,
        now: u64,
        again: bool,
    ) {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, _, told) = &mut *held;
                // The slot of a limit that states no kind keeps no tokens
                // by kind: the end of a list that holds a limit by kind
                // hands it the kinds too, and it writes none.
                if N == EVERY {
                    tell(told, end);
                }
                counter.true_up(&self.budget, end, now);
            }
            Counters::Tenants(tenants) if tenant != 0 => {
                tenants.true_up(tenant, &self.budget, end, now, again);
            }
            Counters::Tenants(_) => {}
        }
    }

    /// Looks at the request `ask` states, which a limit of its admission
    /// refused, in a limit that does not enforce: it is counted as one
    /// the limit would refuse where the limit has no room for it, under
    /// the first amount with none, and as nothing where it has. The
    /// request takes nothing. One that states no tenant is nothing to a
    /// limit by tenant here: no limit passed it.
    ///
    /// In line at each judge, as [`Self::charge`] is.
    #[inline(always)]
    fn look<S: Size>(&self, ask: Ask<S>) {
        match &self.state().counters {
            Slot::Plain(counters) => self.look_in(counters, ask),
            Slot::ByKind(counters) => self.look_in(counters, ask),
        }
    }

    /// [`Self::look`] in `counters`, the limit's own, of `N` amounts.
    #[inline(always)]
    fn look_in<S: Size, const N: usize>(&self, counters: &Counters<N>, ask: Ask<S>) {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged, _) = &mut *held;
                counter.refill(&self.budget, ask.now);
                if let Some(amount) = counter.kept_out_by(&self.budget, ask.tokens) {
                    count_by(&mut judged.would_refuse, amount);
                }
            }
            Counters::Tenants(tenants) if ask.tenant != 0 => tenants.look(&self.budget, ask),
            Counters::Tenants(_) => {}
        }
    }

    /// Whether the limit has no room for the request `ask` states, ahead
    /// of its estimate ([`lacks_ahead`]): an amount that needs no estimate
    /// lacks, or a kind's budget is in debt. The limit's lock is taken for
    /// the read alone. Nothing is counted and nothing is taken: the judge
    /// that follows counts the request, and charges it where it goes on.
    ///
    /// A request that states no tenant passes a limit by tenant, and so
    /// does a new tenant past the table's bound, as under its judge
    /// ([`Self::enforce`]).
    fn keeps_out(&self, ask: Ask<Ahead>) -> bool {
        match &self.state().counters {
            Slot::Plain(counters) => self.keeps_out_in(counters, ask),
            Slot::ByKind(counters) => self.keeps_out_in(counters, ask),
        }
    }

    /// [`Self::keeps_out`] in `counters`, the limit's own, of `N` amounts.
    fn keeps_out_in<const N: usize>(&self, counters: &Counters<N>, ask: Ask<Ahead>) -> bool {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, ..) = &mut *held;
                counter.refill(&self.budget, ask.now);
                counter.wait(&self.budget, ask.tokens) != Wait::None
            }
            Counters::Tenants(tenants) => ask.tenant != 0 && tenants.keeps_out(&self.budget, ask),
        }
    }

    /// Latches `cause`, by a read alone where it is latched already: a
    /// limit that passes many requests uncounted writes the word once.
    fn latch(&self, cause: u8) {
        if self.latched.load(Relaxed) & cause == 0 {
            self.latched.fetch_or(cause, Relaxed);
        }
    }

    /// The upkeep's pass at `now`: a limit by tenant drops every counter
    /// that has filled again ([`Tenants::sweep`]). A limit by admission
    /// holds its one counter always, and a limit that was never charged
    /// has nothing to drop.
    pub(crate) fn sweep(&self, now: u64) {
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(Counters::Tenants(tenants))) => tenants.sweep(&self.budget, now),
            Some(Slot::ByKind(Counters::Tenants(tenants))) => tenants.sweep(&self.budget, now),
            Some(Slot::Plain(Counters::Admission(_)) | Slot::ByKind(Counters::Admission(_)))
            | None => {}
        }
    }

    /// Settles the limit's counters at `now`, the engine's clock in
    /// microseconds: each is paid the time since its last refill by this
    /// limit's own amounts. A limit by tenant drops the counters that
    /// have filled again, as its upkeep's pass does ([`Self::sweep`]). A
    /// limit that was never charged has nothing to settle.
    ///
    /// The engine calls it on a standing document's limit where the next
    /// document is applied, ahead of the swap ([`Self::succeed`]). A
    /// request still charged under this limit behind the call is paid by
    /// these amounts as ever. A counter that nobody charges between the
    /// call and the swap is paid that stretch by the next amounts: the
    /// length of the engine's own pass over its limits, at the most.
    pub(crate) fn settle(&self, now: u64) {
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(counters)) => Self::settle_in(counters, &self.budget, now),
            Some(Slot::ByKind(counters)) => Self::settle_in(counters, &self.budget, now),
            None => {}
        }
    }

    /// Hands `each` every cause for which the limit has passed a request
    /// uncounted under this document and has handed nothing yet
    /// ([`Answer::NoTenant`], [`Answer::PastBound`]), once a cause.
    fn unsaid(&self, mut each: impl FnMut(Answer)) {
        let latched = self.latched.load(Relaxed);
        if latched == self.said.load(Relaxed) {
            return;
        }
        let unsaid = latched & !self.said.fetch_or(latched, Relaxed);
        for (cause, answer) in [
            (NO_TENANT, Answer::NoTenant),
            (PAST_BOUND, Answer::PastBound),
        ] {
            if unsaid & cause != 0 {
                each(answer);
            }
        }
    }

    /// Writes one warning for each cause for which the limit has passed a
    /// request uncounted under this document and has said nothing yet
    /// ([`Self::unsaid`]). Each names the admission and the limit's place
    /// in its list, `rate_limit`. The upkeep's pass says it, within the second,
    /// and no request does.
    pub(crate) fn say(&self, admission: &str, limit: usize) {
        self.unsaid(|cause| match cause {
            Answer::NoTenant => warn!(
                %admission,
                rate_limit = limit,
                "an admission's rate limit by tenant passes a request that states no tenant uncounted"
            ),
            Answer::PastBound => warn!(
                %admission,
                rate_limit = limit,
                tenants = TENANTS,
                "an admission's rate limit counts its most tenants: a new tenant passes it uncounted"
            ),
            Answer::Passed | Answer::Refused | Answer::WouldRefuse => {}
        });
    }

    /// Settles `counters`, the limit's own, at `now` under `budget`
    /// ([`Self::settle`]).
    fn settle_in<const N: usize>(counters: &Counters<N>, budget: &Budget, now: u64) {
        match counters {
            Counters::Admission(counter) => counter.lock().0.refill(budget, now),
            Counters::Tenants(tenants) => tenants.sweep(budget, now),
        }
    }

    /// What the limit has counted, and the counters it holds now
    /// ([`Counts`]): a limit by admission holds one. A limit that states a
    /// kind reads the tokens its ends told too. A read makes no state: a
    /// limit that was never charged reads its zeros.
    pub(crate) fn read(&self) -> Counts {
        let mut counts = Counts {
            states: self.budget.states(),
            counters: usize::from(self.by == RateLimitBy::Admission),
            told: self.by_kind.then_some([0; KINDS.len()]),
            ..Counts::default()
        };
        let Some(state) = self.state.get() else {
            return counts;
        };
        match &state.counters {
            Slot::Plain(counters) => Self::read_in(counters, &mut counts),
            Slot::ByKind(counters) => Self::read_in(counters, &mut counts),
        }
        counts.results[Answer::NoTenant as usize] = state.no_tenant.load(Relaxed);
        counts
    }

    /// Reads what the locks of `counters` counted into `counts`
    /// ([`Self::read`]): the requests by the limit's answer, a refusal's
    /// two by amount, the counters held now, and the tokens told by kind
    /// where `counts` keeps them.
    fn read_in<const N: usize>(counters: &Counters<N>, counts: &mut Counts) {
        let (judged, past_bound, held, told) = match counters {
            Counters::Admission(counter) => {
                let held = counter.lock();
                (held.1, 0, 1, held.2)
            }
            Counters::Tenants(tenants) => {
                let (mut judged, mut past_bound) = (Judged::default(), 0);
                let mut told = Told::default();
                for shard in &tenants.shards {
                    let shard = shard.0.lock();
                    judged.add(&shard.judged);
                    past_bound += shard.past_bound;
                    for (sum, part) in told.iter_mut().zip(shard.told) {
                        *sum += part;
                    }
                }
                (judged, past_bound, tenants.held.load(Relaxed), told)
            }
        };
        counts.results[Answer::Passed as usize] = judged.passed;
        counts.results[Answer::Refused as usize] = judged.refused.iter().sum();
        counts.results[Answer::WouldRefuse as usize] = judged.would_refuse.iter().sum();
        counts.results[Answer::PastBound as usize] = past_bound;
        for (count, judged) in counts.refused.iter_mut().zip(judged.refused) {
            *count = judged;
        }
        for (count, judged) in counts.would_refuse.iter_mut().zip(judged.would_refuse) {
            *count = judged;
        }
        counts.counters = held;
        if let Some(kinds) = &mut counts.told {
            for (count, told) in kinds.iter_mut().zip(told) {
                *count = told;
            }
        }
    }
}

/// What a limit has counted, as its series show it ([`Limit::read`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// The requests by the limit's answer, in the order of [`RESULTS`].
    pub(crate) results: [u64; RESULTS.len()],
    /// The requests the limit refused, by the first amount that had no
    /// room for them, in the order of [`AMOUNTS`]: together, its
    /// `refused`.
    pub(crate) refused: [u64; AMOUNTS.len()],
    /// The requests the limit would refuse, in the same order: together,
    /// its `would-refuse`.
    pub(crate) would_refuse: [u64; AMOUNTS.len()],
    /// Which of those amounts the limit states: a series shows a row for
    /// each of them, and for one that holds a count ([`Self::by_amount`]).
    pub(crate) states: [bool; AMOUNTS.len()],
    /// The counters the limit holds now.
    pub(crate) counters: usize,
    /// The tokens of the requests the limit charged, as their good ends
    /// told them, in the order of [`KINDS`]: under a limit that states a
    /// kind. `None` under one that states none: it counts no token by
    /// kind, and its series show no such row.
    pub(crate) told: Option<[u64; KINDS.len()]>,
}

impl Counts {
    /// The requests of the result at `place` of [`RESULTS`] by the first
    /// amount that had no room, in the order of [`AMOUNTS`]: what a
    /// refusal's two results are told by. `None` for a result that names
    /// no amount.
    ///
    /// An amount is told where the limit states it, and where a count
    /// stands under it. A limit takes over the counts of the one at its
    /// place under the document before ([`Limit::succeed`]), which may
    /// have stated another amount: a count that a scrape has read stays
    /// in the series.
    pub(crate) fn by_amount(
        &self,
        place: usize,
    ) -> Option<impl Iterator<Item = (LimitAmount, u64)>> {
        let counts = if place == Answer::Refused as usize {
            self.refused
        } else if place == Answer::WouldRefuse as usize {
            self.would_refuse
        } else {
            return None;
        };
        let rows = AMOUNTS.into_iter().zip(counts).zip(self.states);
        Some(rows.filter_map(|(row, states)| (states || row.1 > 0).then_some(row)))
    }
}

/// A refusal of the limits that enforce, as the shed that answers it says
/// it: the retry hint ([`Wait::hint`]), and the first amount that had no
/// room for the request, in the order a refusal names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoRoom {
    pub(crate) retry_after_secs: u16,
    pub(crate) amount: Option<LimitAmount>,
}

/// What the limits that enforce answer one request: for a request that
/// goes on the word of those that charged it ([`Marks`]), and for one that
/// a limit keeps out the first amount with no room, in the order a
/// refusal names them, among the limits that have settled it so far. The
/// amount rides the answer back up the limits, so a request that goes on
/// writes no word for it.
type Passed<W> = Result<W, Option<LimitAmount>>;

/// What one request asks of the limits of its admission: its tenant's
/// fingerprint, zero where it states none, its tokens in the form its
/// judge states them ([`Size`]), and the engine's clock in microseconds.
#[derive(Clone, Copy, Debug)]
struct Ask<S = f64> {
    tenant: u64,
    tokens: S,
    now: u64,
}

/// Judges one request in every limit of its admission, `limits`, at
/// `now`, the engine's clock in microseconds: the request of the tenant
/// whose fingerprint is `tenant`, zero where it states none, with
/// `tokens` prompt tokens. Returns its refusal where a limit that
/// enforces has no room for it ([`NoRoom`]): the retry hint and the first
/// amount with no room. `None` for a request that goes on.
///
/// The limits that enforce answer first, and together ([`enforced`]). A
/// request that one of them refuses charges no limit. Each of them that
/// keeps it out counts it as refused, and a limit that does not enforce
/// counts it as one it would refuse where it has no room for it either.
/// A request that none refuses is charged in each of them, and then in
/// each other limit that has room for it ([`Limit::charge`]): those judge
/// alone, each under its own lock.
///
/// `enforces` is the list's word: whether a limit of it enforces
/// ([`Limit::enforces`]), as the engine keeps it beside the list. Where
/// the word says that none does, no limit can refuse: the walk of the
/// limits that enforce is skipped, and the request is charged limit by
/// limit.
///
/// It keeps no word of the limits that charged the request: the judge of
/// a document that states no limit of tokens, and of an admission that
/// states none under a document that states one ([`judge_marking`] is the
/// other's).
///
/// Always in line: with its two callers a build left it out of line, and
/// each charge under a document that states no limit of tokens paid 26
/// instructions for the call, counted with Callgrind.
#[inline(always)]
pub(crate) fn judge(
    limits: &[Limit],
    enforces: bool,
    tenant: u64,
    tokens: u32,
    now: u64,
) -> Option<NoRoom> {
    let ask = Ask {
        tenant,
        tokens: f64::from(tokens),
        now,
    };
    let mut longest = Wait::None;
    debug_assert_eq!(
        enforces,
        limits.iter().any(Limit::enforces),
        "the list's word"
    );
    let answer = if enforces {
        enforced::<(), f64>(limits, ask, &mut longest)
    } else {
        Ok(())
    };
    let passed = answer.is_ok();
    for limit in limits.iter().filter(|limit| !limit.enforces) {
        if passed {
            limit.charge(tenant, tokens, now);
        } else {
            limit.look(ask);
        }
    }
    answer.err().map(|amount| NoRoom {
        retry_after_secs: longest.hint(),
        amount,
    })
}

/// [`judge`] under a document that states a limit of tokens, in a body of
/// its own: the other judge runs as it did before a limit trued up. For a
/// request that goes on it returns the limits that charged it, a bit a
/// limit by its place in the list: what the word of its charge is made of
/// ([`Charged::first`]).
///
/// Always in line: with the estimate's step as a second caller a build
/// left it out of line, and each charge under a limit that states no
/// input kind paid 11 to 29 instructions for the call, counted with
/// Callgrind.
///
/// # Errors
///
/// The refusal of a request that a limit in `enforce` refuses: its retry
/// hint and the first amount with no room ([`NoRoom`]).
#[inline(always)]
pub(crate) fn judge_marking(
    limits: &[Limit],
    tenant: u64,
    tokens: u32,
    now: u64,
) -> Result<u8, NoRoom> {
    marking(limits, tenant, f64::from(tokens), now)
}

/// [`judge_marking`] for a request of whose body the engine estimates a
/// cached part: `held` is the body and that part, as the word of the
/// charge keeps it ([`Held`]). Each limit is asked the part of its cached
/// budget and the rest of the body of its uncached one ([`Parted`]), and
/// every other amount as ever. It is the request's one charge: the limits
/// that enforce answer together, and a request that one of them refuses
/// charges none.
///
/// # Errors
///
/// The refusal of a request that a limit in `enforce` refuses: its retry
/// hint and the first amount with no room ([`NoRoom`]).
pub(crate) fn judge_estimated(
    limits: &[Limit],
    tenant: u64,
    held: Held,
    now: u64,
) -> Result<u8, NoRoom> {
    marking(limits, tenant, held.parted(), now)
}

/// The one body of the judges that mark ([`judge_marking`],
/// [`judge_estimated`]), compiled once for each form of a request's size
/// ([`Size`]) and in line at each: a request with no estimate runs the
/// body it ran.
#[inline(always)]
fn marking<S: Size>(limits: &[Limit], tenant: u64, tokens: S, now: u64) -> Result<u8, NoRoom> {
    let ask = Ask {
        tenant,
        tokens,
        now,
    };
    let mut longest = Wait::None;
    let mut passed = enforced::<u8, S>(limits, ask, &mut longest);
    let counted = limits.iter().enumerate();
    for (place, limit) in counted.filter(|(_, limit)| !limit.enforces) {
        match &mut passed {
            Ok(charged) => {
                if limit.charge_sized(tenant, tokens, now) == Answer::Passed {
                    *charged = charged.with(place);
                }
            }
            Err(_) => limit.look(ask),
        }
    }
    passed.map_err(|amount| NoRoom {
        retry_after_secs: longest.hint(),
        amount,
    })
}

/// Whether a limit of `limits` that enforces has no room at `now` for one
/// request of `tenant` with `tokens` tokens, ahead of an estimate of its
/// cached part: an amount that needs no estimate lacks, the requests or
/// the tokens of every kind together, or a kind's budget is in debt
/// ([`Ahead`]). Such a request is refused whatever its estimate says. So
/// its caller takes none, and judges the request as with no estimate
/// ([`judge_marking`]).
///
/// Each limit is read under its own lock, one at a time, with nothing
/// counted and nothing taken. The judge that follows is the request's one
/// charge, and its test is the one that counts: a request that passes here
/// may still be refused there, where another request took the room between
/// the two. A limit that does not enforce refuses nothing, and is not
/// asked.
pub(crate) fn lacks_ahead(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> bool {
    let ask = Ask {
        tenant,
        tokens: Ahead(f64::from(tokens)),
        now,
    };
    let mut enforcing = limits.iter().filter(|limit| limit.enforces);
    enforcing.any(|limit| limit.keeps_out(ask))
}

/// Asks each limit of `limits` that enforces, in the list's order,
/// whether it has room for the request `ask` states. Returns their answer
/// ([`Passed`]): for a request that goes on the word of those limits that
/// charged it, and for one that a limit keeps out the first amount with no
/// room. `longest` is the longest wait of the limits that answered so far.
///
/// Each limit looks under its lock and holds it while the limits behind
/// it answer ([`Limit::enforce`]). So one request's locks are taken in
/// the list's order and held together, its answer is one, and each limit
/// settles it under the lock it looked under. A list holds four limits at
/// the most, so four calls stand on one another at the deepest.
fn enforced<W: Marks, S: Size>(limits: &[Limit], ask: Ask<S>, longest: &mut Wait) -> Passed<W> {
    match limits.split_first() {
        // Behind the last limit: no limit that keeps the request out has
        // settled it yet, so no amount is named here.
        None if *longest == Wait::None => Ok(W::NONE),
        None => Err(None),
        Some((limit, rest)) if limit.enforces => limit.enforce(ask, longest, rest),
        Some((_, rest)) => enforced::<W, S>(rest, ask, longest).map(|rest| rest.behind(false)),
    }
}

/// What a judge keeps of the limits that charged a request it passes: a
/// word of them, a bit a limit by its place in its admission's list, or
/// nothing. The limits that enforce answer in a body compiled once for
/// each ([`enforced`]). Under a document that states no limit of tokens
/// the judge keeps nothing, and holds no instruction of a word: it runs
/// as it did before a limit trued up.
trait Marks: Copy {
    /// The word of no limit.
    const NONE: Self;

    /// This word of a list's later limits, behind the limit in front of
    /// them: that limit's bit stands under theirs, set where it `charged`
    /// the request.
    #[must_use]
    fn behind(self, charged: bool) -> Self;

    /// This word with the bit of the limit at `place` set.
    #[must_use]
    fn with(self, place: usize) -> Self;
}

impl Marks for () {
    const NONE: Self = ();

    #[inline(always)]
    fn behind(self, _: bool) {}

    #[inline(always)]
    fn with(self, _: usize) {}
}

impl Marks for u8 {
    const NONE: Self = 0;

    #[inline(always)]
    fn behind(self, charged: bool) -> Self {
        (self << 1) | Self::from(charged)
    }

    #[inline(always)]
    fn with(self, place: usize) -> Self {
        self | bit(place)
    }
}

/// How many limits a word of a charge names ([`Charged`]): a bit each, the
/// first of the word's last byte.
const LIMIT_BITS: usize = 4;

/// Those bits of a word's last byte ([`LIMIT_BITS`]).
const LIMITS: u8 = (1 << LIMIT_BITS) - 1;

// A word names a list's limits in those bits and its admission's place in
// one byte. A document's bounds fit both, and a bound that is raised past
// either fails to build here.
const _: () = assert!(MAX_ADMISSION_LIMITS <= LIMIT_BITS);
const _: () = assert!(MAX_ADMISSIONS <= 1 << u8::BITS);

/// The bit of the limit at `place` of an admission's list, in a word of
/// its limits ([`Charged`]): none past the word's four, which a list never
/// reaches.
const fn bit(place: usize) -> u8 {
    if place < LIMIT_BITS {
        1 << place
    } else {
        0
    }
}

/// Whether a word of a charge was made again ([`Charged::again`]), with
/// what size, and whether its end gives back: what its request's good end
/// settles ([`true_up`]). A bit each in the word's last byte, above the
/// bits of its limits ([`LIMITS`]): each test of how a word was made is
/// one test of that byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Again {
    /// The word of the decision that charged the request. It names the
    /// limits that took the request's part, so its end settles both ways:
    /// it gives back, and it takes.
    No = 0,
    /// Made again, with the size that its request states now, for a
    /// request that the limits in force charged at its first decision: a
    /// later decision of its call, and a ticket's turn under the document
    /// that issued the ticket. It names every limit of tokens that can
    /// read the request, so it cannot say what the request took of a table
    /// that has passed a tenant uncounted: such a table gives nothing back
    /// to its end ([`Tenants::true_up`]). Every other counter settles both
    /// ways.
    Sized = 1 << LIMIT_BITS,
    /// Made again, with the size that its request states now, for a
    /// request whose first decision the engine cannot place under the
    /// limits in force: a retry and an ask that its host states as made
    /// again, which hand no word of that decision, and a ticket's turn
    /// behind a pushed document. A limit that began to count tokens since
    /// then never charged the request. So the word's end gives nothing
    /// back, in any counter, and takes what the request used beyond its
    /// size.
    Taking = 1 << (LIMIT_BITS + 1),
    /// Made again for a request that states no size. The word holds no
    /// prompt part, and its good end settles the output alone.
    Unsized = 1 << (LIMIT_BITS + 2),
}

/// A body's tokens, and the part of them that a decision charged as cached
/// in the sixteen bits that the word of a charge keeps for it
/// ([`Charged`]).
///
/// The part is exact where the body states under 65,536 tokens. A longer
/// body's part is rounded down to a multiple of two to the power of the
/// body's bits over sixteen ([`shift`]): at most one part in 32,768 of the
/// body. A decision charges the rounded part to the cached budget and the
/// remainder to the uncached one, the dearer of the two. So an end
/// corrects each input budget by exactly what its decision charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    tokens: u32,
    units: u16,
}

impl Held {
    /// The part `cached` of a body of `tokens` tokens: never more than the
    /// body.
    pub(crate) fn of(tokens: u32, cached: u32) -> Self {
        let units = cached.min(tokens) >> shift(tokens);
        // A body's part in its own units fits sixteen bits: the body does.
        let units = u16::try_from(units).unwrap_or(u16::MAX);
        Self { tokens, units }
    }

    /// The tokens of the part: what the cached budget is charged.
    pub(crate) const fn cached(self) -> u32 {
        // Sixteen bits widened: no bit is lost.
        (self.units as u32) << shift(self.tokens)
    }

    /// The body as a judge asks it of each amount ([`Parted`]).
    fn parted(self) -> Parted {
        Parted {
            tokens: f64::from(self.tokens),
            cached: f64::from(self.cached()),
        }
    }
}

/// The bits by which a body of `tokens` tokens runs past sixteen: none
/// under 65,536 tokens. A part of the body counted in units of two to this
/// power fits sixteen bits ([`Held`]).
const fn shift(tokens: u32) -> u32 {
    (u32::BITS - tokens.leading_zeros()).saturating_sub(u16::BITS)
}

/// What the limits of one admission charged a request, kept from its
/// decision to its lease's end, where the limits true it up ([`true_up`]).
/// Sixteen bytes.
///
/// A request that was charged before takes the word made again
/// ([`Self::again`]): a later decision of its call, a retry and a ticket's
/// turn charge nothing, and the decision that charged hands them no word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Charged {
    /// The fingerprint of the request's tenant, zero where it states none:
    /// the key of its counter under a limit by tenant.
    tenant: u64,
    /// The tokens charged: the size of its body that the request's host
    /// stated at its first decision, zero where it stated none.
    tokens: u32,
    /// The part of those tokens that the decision charged as cached, in
    /// the units of a body of that size ([`Held`]): nothing where the
    /// decision took no estimate.
    cached: u16,
    /// The admission's place among those of its document that state a
    /// limit.
    admission: u8,
    /// The limits of tokens that took the request's part, a bit a limit by
    /// its place in the admission's list ([`LIMITS`]), and above them
    /// whether the word was made again, and with what size ([`Again`]).
    marks: u8,
}

impl Charged {
    /// The word of a request that no limit of tokens charged. It is kept
    /// nowhere, and no limit reads its request's end.
    pub(crate) const NONE: Self = Self {
        tenant: 0,
        tokens: 0,
        cached: 0,
        admission: 0,
        marks: 0,
    };

    /// The word of a request that the limits `limits` passed at its first
    /// decision: `charged` are those that charged it ([`judge_marking`]),
    /// `admission` their admission's place, and `tokens` the size the
    /// request stated. The word keeps the limits of tokens among them.
    pub(crate) fn first(
        limits: &[Limit],
        admission: usize,
        charged: u8,
        tenant: u64,
        tokens: u32,
    ) -> Self {
        Self::of(
            admission,
            charged & of_tokens(limits, tenant),
            tenant,
            tokens,
        )
    }

    /// The word made again, for a request that was charged before and is
    /// charged nothing now. It names every limit of tokens of `limits`
    /// that can read a request of `tenant`, and the size the request
    /// states now, `tokens`. A request that states none takes a word with
    /// no prompt part: its prompt was charged at its first decision, or
    /// never where no decision of it stated one.
    ///
    /// The word says that it was made again ([`Again`]). It may name a
    /// limit that took nothing of the request at its first decision: one
    /// that does not enforce and had no room, and a table that passed the
    /// request's tenant uncounted. Such a table gives nothing back to the
    /// word's end, so the counter that another request of the tenant made
    /// since keeps what that request took ([`Tenants::true_up`]).
    ///
    /// `gives` says that the limits in force charged the request at its
    /// first decision: its caller knows that the decision stood under
    /// them. Where it cannot know, a limit of `limits` may have begun to
    /// count tokens since, behind a pushed document. The word's end then
    /// gives nothing back and takes alone ([`Again::Taking`]).
    pub(crate) fn again(
        limits: &[Limit],
        admission: usize,
        tenant: u64,
        tokens: u32,
        gives: bool,
    ) -> Self {
        let word = Self::of(admission, of_tokens(limits, tenant), tenant, tokens);
        let again = match tokens {
            _ if !word.any() => Again::No,
            0 => Again::Unsized,
            _ if gives => Again::Sized,
            _ => Again::Taking,
        };
        Self {
            marks: word.marks | again as u8,
            ..word
        }
    }

    /// The word with the part of its tokens that the request's decision
    /// charged as cached, `cached` tokens of them ([`Held`]): of the
    /// decision that took an estimate ([`judge_estimated`]), and of a word
    /// made again whose caller kept that part, as a ticket does for its
    /// turn. The request's end then corrects each input budget by what it
    /// was charged ([`true_up`]). The part is held to the word's tokens,
    /// so a word of no limit and a word with no prompt part keep none.
    #[must_use]
    pub(crate) fn holding(self, cached: u32) -> Self {
        Self {
            cached: Held::of(self.tokens, cached).units,
            ..self
        }
    }

    /// A word of `limits`, and the word of none where it names no limit,
    /// or where the admission's place is past what a word names.
    fn of(admission: usize, limits: u8, tenant: u64, tokens: u32) -> Self {
        let Ok(admission) = u8::try_from(admission) else {
            return Self::NONE;
        };
        if limits == 0 {
            return Self::NONE;
        }
        Self {
            tenant,
            tokens,
            cached: 0,
            admission,
            marks: limits,
        }
    }

    /// Whether a limit of tokens took the request's part: a word of none
    /// is kept nowhere. A word that names no limit bears no other mark.
    pub(crate) const fn any(&self) -> bool {
        self.marks != 0
    }

    /// The admission's place among those of its document that state a
    /// limit.
    pub(crate) const fn admission(&self) -> usize {
        self.admission as usize
    }

    /// The tokens that the request's decision charged as cached
    /// ([`Self::holding`]): what a ticket keeps for its request's turn.
    pub(crate) const fn cached(&self) -> u32 {
        let held = Held {
            tokens: self.tokens,
            units: self.cached,
        };
        held.cached()
    }

    /// Whether the word was made as `again` says: one test of its last
    /// byte. Asked of the three words made again, and of none else.
    const fn is(&self, again: Again) -> bool {
        self.marks & again as u8 != 0
    }
}

/// The limits of `limits` that true a request of `tenant` up, a bit a
/// limit by its place: each that states an amount of tokens, less a limit
/// by tenant for a request that states no tenant, which it never counts.
fn of_tokens(limits: &[Limit], tenant: u64) -> u8 {
    let trues =
        |limit: &Limit| limit.counts_tokens() && (tenant != 0 || limit.by != RateLimitBy::Tenant);
    let places = limits.iter().enumerate().filter(|(_, limit)| trues(limit));
    places.fold(0, |word, (place, _)| word | bit(place))
}

/// The three counts that a request's good end states: the tokens of its
/// prompt, those of its answer, and the part of the prompt that came from
/// a cache. Zero where the end states none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndCounts {
    pub(crate) tokens_in: u32,
    pub(crate) tokens_out: u32,
    pub(crate) tokens_cached: u32,
}

/// Trues up the limits of `limits` that charged a request, at its good
/// end: `charged` is the word of its charge, and `counts` are the end's.
/// `by_kind` says whether a limit of the list states a kind
/// ([`Limit::counts_by_kind`]), as the engine keeps the word beside the
/// list. Its caller hands the good ends alone: a request that failed
/// keeps its charge.
///
/// Each limit of the word takes the output's tokens and the prompt's true
/// count, less the tokens charged ([`Limit::true_up`]). An end that
/// states no count of its prompt takes the output, and the prompt's
/// charge stands. So it is for a word with no prompt part
/// ([`Charged::again`]). A word made again gives nothing back to a table
/// that has passed a tenant uncounted ([`Tenants::true_up`]). One that
/// takes alone gives nothing back to any counter ([`Again::Taking`]): its
/// end takes what the request used beyond its size, and nothing else.
///
/// An end that states neither count moves nothing, and reads no clock:
/// `now` is asked the instant behind that test alone. So it is for the
/// end of a word that takes alone, where the request used no more than
/// its size.
///
/// A limit that states a kind corrects each kind's budget, and counts the
/// end's tokens by kind ([`true_up_by_kind`]): a list with such a limit
/// reads the end's three counts there, and a list with none runs the body
/// below alone, on the one number its limits read.
pub(crate) fn true_up(
    limits: &[Limit],
    by_kind: bool,
    charged: Charged,
    counts: EndCounts,
    now: impl FnOnce() -> u64,
) {
    let stated = !charged.is(Again::Unsized) && counts.tokens_in != 0;
    let prompt = if stated {
        f64::from(counts.tokens_in) - f64::from(charged.tokens)
    } else {
        0.0
    };
    let delta = prompt + f64::from(counts.tokens_out);
    // The test of a list with no limit by kind stands first, as it stood:
    // an end that moves its one number runs nothing more ahead of the
    // clock. A list with a limit by kind still reads an end that this test
    // would drop where the end states either count: its cached part moves
    // two budgets where its sum moves none.
    if delta == 0.0 || (delta < 0.0 && charged.is(Again::Taking)) {
        let read = by_kind && (stated || counts.tokens_out != 0);
        if !read {
            return;
        }
    }
    // The one read of the clock, for both lists.
    let now = now();
    if by_kind {
        // The word's parts go out of line by value, each alone: the whole
        // word handed there would stand in memory for every list.
        let read = EndCounts {
            tokens_in: if stated { counts.tokens_in } else { 0 },
            ..counts
        };
        let (marks, tenant, cached) = (charged.marks, charged.tenant, charged.cached());
        true_up_by_kind(limits, marks, tenant, cached, delta, read, now);
        return;
    }
    let again = charged.marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            limit.true_up(charged.tenant, delta, now, again);
        }
    }
}

/// [`true_up`] under a list with a limit that states a kind, out of line:
/// a list with none runs no instruction of it. The word of the charge
/// comes in its parts: `marks` names the limits that took the request's
/// part, a bit a limit, and says how the word was made ([`Again`]),
/// `tenant` is the request's, and `charged` are the tokens that its
/// decision charged as cached ([`Charged::cached`]). `delta` is what the
/// end adds to the tokens of every kind together. `read` are the end's
/// counts as the word reads them: its `tokens_in` is zero where the end
/// states no prompt, and for a word with no prompt part. Each limit of the
/// word takes its part of the end ([`Ended`]): one that states no kind the
/// tokens of every kind together, and one that states a kind each kind's
/// part too, with the end's tokens counted by kind.
///
/// The tokens of every kind take `delta`: the answer's tokens and the
/// prompt's part, its true count less the tokens charged. The output
/// takes the answer's tokens: its decision charged none. The cached input
/// was charged the part that its decision estimated, nothing where it took
/// no estimate: it takes the cached tokens less that part. They are the
/// count the end states, held to the prompt's own count. The uncached
/// input was charged the rest of the body, so it takes the prompt's part
/// less the cached tokens, and the charged part back.
///
/// An end whose sum moves nothing is still read where it states a prompt:
/// its cached part moves two budgets, and its tokens are counted. One
/// that states neither count is not handed here: its caller reads no
/// clock for it, and `now` is the instant it read for this end. An end
/// that states no prompt leaves both input budgets as its decision charged
/// them.
///
/// A word that takes alone ([`Again::Taking`]) gives no budget anything
/// back: each part of its end that would give is nothing, and its tokens
/// are counted as any other end's.
#[inline(never)]
fn true_up_by_kind(
    limits: &[Limit],
    marks: u8,
    tenant: u64,
    charged: u32,
    delta: f64,
    read: EndCounts,
    now: u64,
) {
    let input = read.tokens_in;
    let cached = read.tokens_cached.min(input);
    let (held, output) = (f64::from(cached), f64::from(read.tokens_out));
    // The prompt's part: whole numbers under two to the fifty-third, so
    // the difference is exact.
    let prompt = delta - output;
    // What the decision charged as cached moves between the two input
    // budgets where the end states its prompt, and nowhere else.
    let charged = if input == 0 { 0.0 } else { f64::from(charged) };
    let mut deltas = [delta, output, prompt - held + charged, held - charged];
    if marks & Again::Taking as u8 != 0 {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [input - cached, cached, read.tokens_out].map(u64::from),
    };
    let again = marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if marks & bit(place) != 0 {
            limit.true_up(tenant, &end, now, again);
        }
    }
}

/// The limits' part of a word that ends untrued: `charged` is the word of
/// a request whose end failed, or that was given up, and `limits` are
/// those of its admission. Such an end states no count, so the request
/// keeps its charge. The part that its decision charged as cached was an
/// estimate ([`Charged::holding`]), and no count confirmed it. The request
/// may be asked again, by a retry or a later ask of its call, and that
/// ask's word is handed no part ([`Charged::again`]): its end settles
/// against a whole body charged as uncached. So each limit of the word
/// moves the part from its cached budget to its uncached one here, and the
/// charge stands as with no estimate.
///
/// A word that takes alone gives the cached budget nothing back
/// ([`Again::Taking`]). No token is counted by kind: what a failed attempt
/// used is never told. A word that holds no part moves nothing and reads
/// no clock: `now` is asked behind that test alone, as under every list
/// with no limit by kind.
#[cold]
#[inline(never)]
pub(crate) fn untrued(limits: &[Limit], charged: Charged, now: impl FnOnce() -> u64) {
    let cached = charged.cached();
    if cached == 0 {
        return;
    }
    let part = f64::from(cached);
    let mut deltas = [0.0, 0.0, part, -part];
    if charged.is(Again::Taking) {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [0; KINDS.len()],
    };
    let again = charged.marks & !LIMITS != 0;
    let now = now();
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            limit.true_up(charged.tenant, &end, now, again);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/limits/tests.rs"]
mod tests;
