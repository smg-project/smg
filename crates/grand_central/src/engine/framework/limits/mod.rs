//! The counters of an admission's limits: what each budget has spent, and
//! for whom.
//!
//! A limit gives each tenant a budget of requests and of tokens for a
//! minute. The requests that state no tenant share one budget of the same
//! amounts, and a tenant that the limit names has amounts of its own
//! ([`Limit::with_tenants`]). This module keeps what each has spent of its
//! budget ([`Limit`]). A counter is a bucket: it starts full, a charge
//! takes from it, and it fills again evenly, the whole budget in a minute
//! and never past it. A request is charged once, as one request and the
//! tokens that its host states of its body.
//!
//! **The bucket.** A bucket holds its limit's seconds of burst of the
//! amount ([`Limit::bursting`]): the whole budget at sixty, where a limit
//! states none. A request needs room in the bucket for what it asks, or
//! the whole bucket where it asks more than the bucket holds, and it takes
//! its whole ask: the refill pays what crosses the bucket. So does a
//! request that asks more than its host's share of the amount, up to the
//! amount as the limit states it. One that asks more than the stated
//! amount is never taken ([`Lack::room`]).
//!
//! **A limit refuses.** A limit refuses the request it has no room for
//! ([`judge`]). The limits of one admission answer a request together:
//! each looks under its lock, and the locks are held until the last has
//! answered. A request that one of them refuses charges no limit, and one
//! that none refuses is charged in each. A refusal says how long the
//! request is kept out ([`Wait`]).
//!
//! **The counters.** A limit keeps one counter for each tenant's
//! fingerprint, [`TENANTS`] at the most ([`Tenants`]), and one counter
//! more for the requests that state no tenant ([`Shared`]). Past that
//! bound a new tenant passes uncounted, until a counter is dropped. The
//! upkeep's pass drops a counter that has filled again
//! ([`Limit::settle`]): a tenant with no counter has its whole budget, so
//! the table holds the tenants whose budget is not full again and no
//! others. Where the host holds the whole share, that is a minute behind a
//! tenant's last charge at the most. It is longer where a charge over the
//! host's share left the counter in debt, or a lease's end did
//! ([`true_up`]). The log says once a document that a tenant passed
//! uncounted, from the upkeep's pass and never from a request
//! ([`Limit::say`]).
//!
//! **Across a pushed document.** A limit's counters and its counts are
//! one value, which the limit at the same place of the next document
//! takes over ([`Limit::succeed`]). Where the next document turns the
//! output's budget of the limit on or off, its counters keep another
//! count of numbers: the limit takes a copy, in which each tenant keeps
//! what it has spent of the requests and of the tokens. The amounts are
//! the next document's at once: a
//! counter holds what was spent, never what is left. The engine settles
//! the counters at the push ([`Limit::settle`]): the standing document's
//! amounts pay each counter the time it idled ahead of the push, and the
//! next document's pay the time behind it.
//!
//! **At a lease's end.** A limit of tokens trues up a request that it
//! charged ([`true_up`]). At a good end that states its counts, the
//! counter takes the output's tokens and the prompt's true count, less the
//! charge. That can give back, to nothing spent at the most, or leave the
//! counter in debt, which the refill pays. What a request was charged is
//! one word ([`Charged`]), kept from its decision to its lease's end.
//!
//! **The output's budget.** A limit may state a budget for the answers'
//! tokens too. Such a limit keeps three numbers a counter, the order of
//! [`AMOUNTS`], and a limit that states none keeps two ([`State`]). Each
//! runs bodies of its own, so a limit with no such budget pays one test
//! for the other's counters. A decision charges nothing to the output:
//! nobody knows an answer's length. A budget that is asked nothing has
//! room where it is not in debt ([`asks`]). A good end charges the
//! output's budget the answer's tokens ([`Ended`]), and the limit counts
//! those tokens ([`Counts::told`]).
//!
//! **Among hosts.** A limit whose host's share follows the count of hosts
//! states its budgets anew behind a count that moved ([`Limit::turn`]):
//! the limit's own and each named tenant's, each amount over that count.
//! Until a first count such a limit has room for no request
//! ([`Limit::following`]).

use std::{
    array,
    collections::hash_map::Entry,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
        Arc, OnceLock,
    },
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tracing::warn;

use super::limit_hint::{Lack, Wait, MINUTE_SECS};
use crate::{
    document::spec::{AdmissionRateLimit, MAX_ADMISSIONS, MAX_ADMISSION_LIMITS},
    engine::decision::LimitAmount,
};

mod charged;

pub(crate) use charged::{true_up, Charged, EndCounts};

/// The most tenants one limit counts. A new tenant past it passes the
/// limit uncounted until the upkeep's pass drops a counter
/// ([`Limit::settle`]).
pub(crate) const TENANTS: usize = 65_536;

/// The shards of one limit's table: requests of different tenants seldom
/// meet on one lock, and the upkeep's pass holds one shard's lock at a
/// time.
const SHARDS: usize = 16;

/// A minute on the engine's clock, in microseconds: the time in which a
/// whole budget fills again.
const MINUTE_MICROS: f64 = 60_000_000.0;

/// What each number of a budget among hosts holds, as a multiple of the
/// plain number: one part in 2^40 over it, 4,096 of a float's last steps.
/// The three numbers that a count moves take it alike: the part of a
/// minute, the bucket, and the refill of a microsecond
/// ([`Budget::among`]).
///
/// A count of hosts leaves parts that no float holds: 120 a minute among
/// 7 hosts under 6 seconds of burst are 12 over 7 a bucket, filled by 2
/// over 7 a second. A counter meets the brim of such a bucket, and its
/// own empty mark, behind a refill, and the refill's rounding may read it
/// a last step short of either at the exact instant the refill ends.
/// Without the slack, the request that comes one second behind the first
/// is refused there, and the request ahead of it is told to wait two
/// seconds. So is a request that asks more than its bucket, which has
/// room on a full counter alone. With the slack a request has room at the
/// exact instant its refill ends, and a refusal says the exact seconds.
///
/// The slack is wide beside one refill's rounding, a step or two, and
/// narrow beside all that a limit counts. A bucket holds no whole ask
/// more: its part is a whole count of sixtieths over the hosts, so the
/// next whole number stands more than one part in 2^38 of it away, for
/// every amount that a limit states. A request passes sooner than its
/// exact instant by one part in 2^40 of its wait and its bucket's
/// seconds: under a tenth of a microsecond for the longest wait that a
/// hint says. And a host fills one part in 2^40 more than its part.
///
/// It covers one refill, and not a counter's whole past. Each look at a
/// counter stores its refill, under any budget, and many of them between
/// two charges keep their rounding.
const SLACK: f64 = 1.0 + 4096.0 * f64::EPSILON;

/// The results a limit counts, as its series names them, in the order of
/// the counts a limit reads out ([`Limit::read`]): the requests it
/// charged, those it refused, and the new tenants' requests that it passed
/// uncounted past its bound ([`TENANTS`]).
pub(crate) const RESULTS: [&str; 3] = ["passed", "refused", "past-bound"];

/// The place of `refused` among [`RESULTS`]: the one result that is told
/// by the first amount with no room ([`Counts::by_amount`]).
const REFUSED: usize = 1;

/// The amounts that a limit can state, in the order a refusal names them
/// ([`LimitAmount`]): a counter keeps what was spent of each in this
/// order. A limit counts the requests it refused by the first of them with
/// no room ([`Counts`]).
pub(crate) const AMOUNTS: [LimitAmount; 3] = [
    LimitAmount::Requests,
    LimitAmount::Tokens,
    LimitAmount::OutputTokens,
];

/// The amounts a limit that states no budget of the output counts: the
/// requests and the tokens, the first two of [`AMOUNTS`].
const PLAIN: usize = 2;

/// The amounts a limit that states the output's budget counts: each of
/// [`AMOUNTS`].
const EVERY: usize = AMOUNTS.len();

/// What a request of `tokens` tokens asks of each amount at its decision,
/// in the order of [`AMOUNTS`]: one request, and its tokens of every kind
/// together. Of the output it asks nothing: nobody knows an answer's
/// length.
///
/// An amount that is asked nothing has room where it is not in debt: an
/// end may take a counter past its budget, and the refill pays that back.
///
/// A counter is handed the first `N` alone, the amounts it keeps: one of
/// two numbers runs its loops over two.
#[inline(always)]
fn asks<const N: usize>(tokens: f64) -> [f64; N] {
    let every = [1.0, tokens, 0.0];
    array::from_fn(|at| every[at])
}

/// One number of an amount that a host's share moves ([`Amount`]), as its
/// bits: one plain move reads it, and one writes it.
#[derive(Debug)]
struct Moved(AtomicU64);

impl Moved {
    fn new(number: f64) -> Self {
        Self(AtomicU64::new(number.to_bits()))
    }

    /// The number as it stands.
    #[inline(always)]
    fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Relaxed))
    }

    /// Puts `number` in its place.
    fn set(&self, number: f64) {
        self.0.store(number.to_bits(), Relaxed);
    }
}

/// One amount of a limit for a minute, what its bucket holds of it, and
/// what it fills again in a microsecond. An amount the limit does not
/// state is infinite: a request always has room in it, and a refill gives
/// back whatever was taken of it.
///
/// The first three numbers are the ones that a host's share moves. A
/// limit whose share follows the count of hosts writes them anew behind a
/// count that moved, under every lock of its counters ([`Limit::turn`]),
/// each with the slack of a budget among hosts ([`SLACK`]).
/// A judgment reads them under one of those locks, as it reads its
/// counter: so it reads the numbers of one budget, and takes no lock of
/// its own for them. Any other limit never writes them.
#[derive(Debug)]
struct Amount {
    whole: Moved,
    /// The most a counter holds spent of the amount with room left: the
    /// whole amount, or the part of it that the limit's seconds of burst
    /// fill ([`Budget::bursting`]).
    bucket: Moved,
    a_micro: Moved,
    /// The amount as the limit states it, at a share of one: the most a
    /// request may ask of it ([`Lack::bound`]). It is `whole` itself where
    /// the host holds the whole share. The number is kept as stated: the
    /// host's part over its share reads other bits for some amounts.
    stated: f64,
}

impl Amount {
    /// The amount that its limit states as `stated`, with the three
    /// numbers that a share moves as `moved` gives them: the whole part,
    /// the bucket, and the refill of a microsecond.
    fn at(stated: f64, moved: [f64; 3]) -> Self {
        let [whole, bucket, a_micro] = moved.map(Moved::new);
        Self {
            whole,
            bucket,
            a_micro,
            stated,
        }
    }

    /// What a request that asks `asked` of the amount meets where `spent`
    /// is spent of it: the limit's one test ([`Lack::room`]) and its wait
    /// ([`Lack::wait`]) both read this.
    #[inline(always)]
    fn lack(&self, spent: f64, asked: f64) -> Lack {
        Lack {
            asked,
            spent,
            budget: self.whole.get(),
            bucket: self.bucket.get(),
            bound: self.stated,
        }
    }
}

/// A limit's amounts, in the order of [`AMOUNTS`]. A counter reads as many
/// of them as it keeps numbers, from the first.
#[derive(Debug)]
struct Budget([Amount; AMOUNTS.len()]);

impl Budget {
    /// The budget of a limit that states `amounts` for a minute, in the
    /// order of [`AMOUNTS`], in a host that holds `share` of them. Each
    /// bucket holds its whole amount.
    fn of(amounts: [Option<u32>; AMOUNTS.len()], share: f64) -> Self {
        Self(amounts.map(|stated| {
            let whole = stated.map_or(f64::INFINITY, |stated| f64::from(stated) * share);
            let stated = stated.map_or(f64::INFINITY, f64::from);
            Amount::at(stated, [whole, whole, whole / MINUTE_MICROS])
        }))
    }

    /// The budget of the same stated amounts in a host that is one of
    /// `hosts` that decide alone, each bucket at `seconds` of its
    /// amount's rate: each amount over the count itself. So the part of
    /// an amount that the count divides whole is that whole number, where
    /// times a rounded part of one it may fall just under it, as 98 times
    /// 1 over 49 does.
    ///
    /// A bucket's part of under sixty seconds is the stated amount times
    /// the seconds, over sixty times the count: two whole products and
    /// one division. At sixty it is the whole part. Each part then takes
    /// the slack of a budget among hosts ([`SLACK`]), and the refill is
    /// the minute's part with its slack over a minute: a request has room
    /// at the exact instant its refill ends, and a bucket of a whole
    /// count holds that count of requests, and no other. An amount that
    /// the limit does not state stays infinite.
    fn among(&self, hosts: u32, seconds: u32) -> Self {
        let (hosts, seconds) = (f64::from(hosts), f64::from(seconds));
        Self(self.0.each_ref().map(|amount| {
            let whole = amount.stated / hosts * SLACK;
            let bucket = if seconds >= MINUTE_SECS {
                whole
            } else {
                amount.stated * seconds / (MINUTE_SECS * hosts) * SLACK
            };
            Amount::at(amount.stated, [whole, bucket, whole / MINUTE_MICROS])
        }))
    }

    /// The budget of the same stated amounts in a host whose share follows
    /// a count that no host stated yet: a share of 0. An amount that the
    /// limit states fills nothing, and its bucket is no number: it has
    /// room for no request, and is never full, so nothing passes from a
    /// full counter either ([`Lack::room`]). A request that it keeps out
    /// waits one second ([`Lack::wait`]), and one that asks more than the
    /// stated amount is never taken, as under any budget. An amount that
    /// the limit does not state stays infinite.
    fn awaiting(&self) -> Self {
        Self(self.0.each_ref().map(|amount| {
            let moved = if amount.stated.is_finite() {
                [0.0, f64::NAN, 0.0]
            } else {
                [f64::INFINITY; 3]
            };
            Amount::at(amount.stated, moved)
        }))
    }

    /// Puts the numbers of `next` that a share moves in the place of this
    /// budget's own. The caller holds every lock under which a judgment
    /// reads them ([`Limit::turn`]).
    fn put(&self, next: &Self) {
        for (amount, next) in self.0.iter().zip(&next.0) {
            amount.whole.set(next.whole.get());
            amount.bucket.set(next.bucket.get());
            amount.a_micro.set(next.a_micro.get());
        }
    }

    /// The budget with buckets that hold `seconds` of each amount's rate:
    /// that many sixtieths of the amount. At sixty a bucket is its whole
    /// amount, to the bit. Under sixty the product stands ahead of the
    /// division, so a bucket of a whole count is that count. The amount
    /// times a rounded part of sixty may fall just under it, and the
    /// bucket's last request would find no room. The refill does not
    /// move: an amount fills whole in a minute, whatever its bucket holds.
    ///
    /// Called where the budget's limit is made, ahead of its first
    /// request: nothing reads the buckets yet.
    fn bursting(&self, seconds: u32) {
        let seconds = f64::from(seconds);
        let whole_minute = seconds >= MINUTE_SECS;
        for amount in &self.0 {
            let whole = amount.whole.get();
            let part = whole * seconds / MINUTE_SECS;
            amount.bucket.set(if whole_minute { whole } else { part });
        }
    }

    /// The budget of a tenant that states `own` of its limit's amounts, in
    /// a host that holds `share` of them, where this budget is the
    /// limit's: an amount that the tenant states is its own, and one that
    /// it leaves out is the limit's as it stands.
    fn with_own(&self, own: [Option<u32>; AMOUNTS.len()], share: f64) -> Self {
        let mut budget = Self::of(own, share);
        for ((amount, own), limit) in budget.0.iter_mut().zip(own).zip(&self.0) {
            if own.is_none() {
                let moved = [limit.whole.get(), limit.bucket.get(), limit.a_micro.get()];
                *amount = Amount::at(limit.stated, moved);
            }
        }
        budget
    }

    /// Which amounts the limit states, in the order of [`AMOUNTS`].
    fn states(&self) -> [bool; AMOUNTS.len()] {
        self.0.each_ref().map(|amount| amount.stated.is_finite())
    }
}

/// One counter: what its key has spent of a limit's amounts, the first `N`
/// of [`AMOUNTS`], and the engine's clock at its last refill, in
/// microseconds. A limit that states no budget of the output keeps two
/// numbers: twenty-four bytes, and with its key a table's slot of
/// thirty-two. A limit that states one keeps the three: thirty-two bytes,
/// and a slot of forty.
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
            *spent = (*spent - since * amount.a_micro.get()).max(0.0);
        }
        self.refilled_at = now;
    }

    /// How long what the counter has spent of `budget` keeps one request
    /// of `tokens` tokens out: the longest wait of its amounts, and no
    /// wait where each has room for what the request asks of it
    /// ([`asks`], [`Lack::room`]). The counter is read as it stands: its
    /// caller filled it again first ([`Self::refill`]).
    fn wait(&self, budget: &Budget, tokens: f64) -> Wait {
        let stands = self.spent.iter().zip(asks::<N>(tokens)).zip(&budget.0);
        let waits = stands.map(|((spent, asked), amount)| amount.lack(*spent, asked).wait());
        waits.reduce(Wait::max).unwrap_or(Wait::None)
    }

    /// The first amount of `budget` that has no room for one request of
    /// `tokens` tokens, in the order a refusal names them. Asked of a
    /// counter that keeps the request out ([`Self::wait`]): one of its
    /// amounts lacks then, and where the ones ahead of the counter's last
    /// have room, it is the last. The counter is read as it stands.
    fn lacks(&self, budget: &Budget, tokens: f64) -> LimitAmount {
        let stands = AMOUNTS.into_iter().zip(self.spent).zip(asks::<N>(tokens));
        let mut named = LimitAmount::Requests;
        for (((amount, spent), ask), of) in stands.zip(&budget.0) {
            named = amount;
            if !of.lack(spent, ask).room() {
                break;
            }
        }
        named
    }

    /// Takes one request of `tokens` tokens with no question of room: its
    /// caller looked first ([`Self::wait`]). The request takes its whole
    /// ask, also where it asks more than a bucket holds: the refill pays
    /// what crosses the bucket.
    fn take(&mut self, tokens: f64) {
        for (spent, ask) in self.spent.iter_mut().zip(asks::<N>(tokens)) {
            *spent += ask;
        }
    }

    /// Whether the counter has filled again by `now`: nothing of `budget`
    /// is spent.
    fn filled(&mut self, budget: &Budget, now: u64) -> bool {
        self.refill(budget, now);
        !self.spends()
    }

    /// Whether the counter has something spent of an amount, as it stands.
    fn spends(&self) -> bool {
        self.spent.iter().any(|spent| *spent > 0.0)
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

    /// This counter as one of `M` numbers ([`Counters::kept`]): what it
    /// has spent of each amount that both keep, and nothing of an amount
    /// that it gains. The last refill stands.
    fn kept<const M: usize>(&self) -> Counter<M> {
        Counter {
            spent: array::from_fn(|at| self.spent.get(at).copied().unwrap_or(0.0)),
            refilled_at: self.refilled_at,
        }
    }
}

/// What a good end hands the counters of the limits that charged its
/// request ([`true_up`]): its two parts ([`Ended`]), or the one number
/// that a limit with no budget of the output reads, where no limit of the
/// list states one.
trait End: Copy {
    /// What the end adds to each amount of tokens, in the order of
    /// [`AMOUNTS`] behind the requests. A counter of two numbers reads
    /// the first alone.
    fn deltas(self) -> [f64; EVERY - 1];

    /// The tokens of the end's answer.
    fn output(self) -> u64;
}

/// The end of a request under a list with no budget of the output: what it
/// adds to the tokens of every kind together, its answer's tokens and its
/// prompt's true count, less the tokens charged. It tells no output.
impl End for f64 {
    #[inline(always)]
    fn deltas(self) -> [f64; EVERY - 1] {
        [self, 0.0]
    }

    #[inline(always)]
    fn output(self) -> u64 {
        0
    }
}

/// An end as a table settles a word made again in a shard that has passed
/// a tenant uncounted ([`Tenants::true_up`]): what the end takes of each
/// amount, and nothing that it would give back. Its output is counted as
/// the end's own.
#[derive(Clone, Copy, Debug)]
struct TakingAlone<E>(E);

impl<E: End> End for TakingAlone<E> {
    #[inline]
    fn deltas(self) -> [f64; EVERY - 1] {
        self.0.deltas().map(|part| part.max(0.0))
    }

    #[inline]
    fn output(self) -> u64 {
        self.0.output()
    }
}

/// The parts of one good end, as a list with a limit that states the
/// output's budget reads them (`true_up_with_output`): made once an end,
/// and read by each limit of its word.
#[derive(Clone, Copy, Debug)]
struct Ended {
    /// What the end adds to each amount of tokens ([`End::deltas`]).
    deltas: [f64; EVERY - 1],
    /// The tokens of the end's answer ([`End::output`]).
    output: u64,
}

impl End for &Ended {
    #[inline]
    fn deltas(self) -> [f64; EVERY - 1] {
        self.deltas
    }

    #[inline]
    fn output(self) -> u64 {
        self.output
    }
}

/// What the requests judged under one lock were answered: how many the
/// limit charged, and how many it refused. The refused are counted by the
/// first amount that had no room, the first `N` of [`AMOUNTS`]: the ones a
/// counter of that lock keeps. Counted under that lock, so a judged
/// request writes no word of its own for its count.
///
/// Its counts lie in their written order, the pass count first: the one
/// that every charged request writes then lies on the cache line of the
/// lock it is counted under, in a shard and beside the counter of the
/// requests that state no tenant ([`Shard`], [`Shared`]).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Judged<const N: usize> {
    passed: u64,
    refused: [u64; N],
}

impl<const N: usize> Default for Judged<N> {
    fn default() -> Self {
        Self {
            passed: 0,
            refused: [0; N],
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
    }

    /// Settles one request that a limit looked at, where every limit of
    /// its admission has answered: `passed` is their answer so far
    /// ([`Passed`]), and what this returns is their answer with this
    /// limit's part in it. A request that goes on is charged in `counter`
    /// and counted as passed. One that this limit keeps out, by `wait`, is
    /// counted as refused under the first amount of `budget` with no room
    /// for it, and its answer names that amount where it stands ahead of
    /// the one named so far. One that another limit alone refuses takes
    /// nothing and counts nothing here.
    fn settle<W>(
        &mut self,
        counter: &mut Counter<N>,
        budget: &Budget,
        tokens: f64,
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
/// uncounted past the table's bound, and the output tokens that its
/// tenants' ends told ([`Told`]).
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

/// The output tokens that the ends of a lock's requests told. A limit that
/// states no budget of the output writes none: one word a lock, which a
/// shard holds inside its own line.
type Told = u64;

/// The counters of one limit's tenants: [`SHARDS`] maps by a tenant's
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

    /// Takes a place for a new tenant's counter. `false` where the table
    /// holds [`TENANTS`] already.
    fn takes_place(&self) -> bool {
        let place = |held: usize| (held < TENANTS).then_some(held + 1);
        self.held.try_update(Relaxed, Relaxed, place).is_ok()
    }

    /// Looks at the request `ask` states under its tenant's shard's lock
    /// ([`Limit::answer`]), holds the lock while the limits of `rest`
    /// answer, and settles the request there. `budget` is the tenant's
    /// ([`Limit::budget_of`]). Returns what those limits answer with this
    /// limit's part in it ([`Passed`]), and whether the request passed
    /// this limit uncounted past the table's bound.
    ///
    /// A tenant the table does not hold has its whole budget. It takes
    /// its place only where it is charged, so a request that is refused
    /// leaves no counter behind. Where the table is full it is not judged:
    /// it passes uncounted.
    fn answer<W: Marks>(
        &self,
        budget: &Budget,
        ask: Ask,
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
                let passed = answered(rest, ask, longest);
                let passed = judged.settle(counter, budget, ask.tokens, wait, passed);
                (passed, false)
            }
            Entry::Vacant(_) if self.held.load(Relaxed) >= TENANTS => {
                let passed = answered(rest, ask, longest);
                *past_bound += u64::from(passed.is_ok());
                (passed, passed.is_ok())
            }
            Entry::Vacant(free) => {
                let mut counter = Counter::default();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = answered(rest, ask, longest);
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
    /// output there ([`Told`]). `budget` is the tenant's
    /// ([`Limit::budget_of`]). A tenant the table does not hold has its
    /// whole budget: nothing is given back to it, and a debt takes a place
    /// for its counter first. Where the table is full the debt is dropped,
    /// as a new tenant's charge is there.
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
        // As the counter of the requests that state no tenant does: the
        // counters of two numbers write no output.
        if N == EVERY {
            *told += end.output();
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

    /// The upkeep's pass at `now`: drops every counter that has filled
    /// again under its tenant's budget, which `budget_of` answers, one
    /// shard's lock at a time, and gives the places back. A shard that
    /// falls to a quarter of its slots gives the rest of them back too, so
    /// a limit's table follows the tenants it counts down as well as up.
    fn sweep<'b>(&self, budget_of: impl Fn(u64) -> &'b Budget, now: u64) {
        for shard in &self.shards {
            let mut shard = shard.0.lock();
            let counters = &mut shard.counters;
            let held = counters.len();
            counters.retain(|tenant, counter| !counter.filled(budget_of(*tenant), now));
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

/// What a limit holds under the one lock of the requests that state no
/// tenant: their counter, the answers of the requests judged there, and
/// the output tokens that their ends told ([`Told`]).
type Whole<const N: usize> = (Counter<N>, Judged<N>, Told);

/// The one counter of the requests that state no tenant, under its lock:
/// they share one budget, the limit's own amounts.
///
/// On cache lines of its own, as a [`Shard`] is: under a host that states
/// no tenant every request of the admission's bindings takes this lock,
/// and no write beside it lands on the lock's lines. A request that the
/// limit charges writes the first of them alone where the limit states no
/// budget of the output: the lock's byte, the counter and the pass count
/// ([`Judged`]).
#[derive(Debug, Default)]
#[repr(align(128))]
struct Shared<const N: usize>(Mutex<Whole<N>>);

/// A limit's counters, each of `N` amounts: one a tenant, and the one that
/// the requests of no tenant share.
#[derive(Debug, Default)]
struct Counters<const N: usize> {
    tenants: Tenants<N>,
    shared: Shared<N>,
}

impl<const N: usize> Counters<N> {
    /// A copy of these counters with `M` numbers each, made where a
    /// document turns the output's budget of a limit on or off
    /// ([`State::reshaped`]). Each counter keeps what it has spent of the
    /// requests and of the tokens. A budget of the output that comes
    /// starts full. A counter with nothing spent of the amounts that the
    /// copy keeps takes no place in it: one whose only debt was the
    /// output's, where that budget goes.
    ///
    /// The counts start from zero, as those of a limit at a new place do.
    /// The standing document decides requests until the swap, so a count
    /// copied here could stand under the one that a scrape read last, and
    /// a row that goes down reads as a reset from another number.
    ///
    /// One shard's lock at a time, as the upkeep's pass holds them. A
    /// request that the standing document still charges behind a shard's
    /// copy is not in the copy.
    fn kept<const M: usize>(&self) -> Counters<M> {
        let next = Counters::<M>::default();
        let spending = |(tenant, counter): (&u64, &Counter<N>)| {
            let kept = counter.kept::<M>();
            kept.spends().then_some((*tenant, kept))
        };
        let mut held = 0;
        for (from, to) in self.tenants.shards.iter().zip(&next.tenants.shards) {
            let from = from.0.lock();
            let mut to = to.0.lock();
            to.counters = from.counters.iter().filter_map(spending).collect();
            held += to.counters.len();
        }
        next.tenants.held.store(held, Relaxed);
        next.shared.0.lock().0 = self.shared.0.lock().0.kept();
        next
    }

    /// Runs `turn` under every lock of these counters, and returns what it
    /// returns: each shard's of the tenants' table, taken in the shards'
    /// order, and then the one lock of the requests that state no tenant,
    /// all held together. Every judgment reads its budget under one of
    /// them. So what `turn` writes of a budget, no judgment reads in part.
    ///
    /// A turn waits for each lock's judgment in flight. That judgment is
    /// its request's chain: it keeps the lock while the limits behind it
    /// answer. The turn holds the locks it has taken while it waits for
    /// the rest, and then for the write, a handful of stores. So a request
    /// on a lock taken early waits out the judgments in flight on the
    /// later ones, once a turn.
    fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        let _shards = self.tenants.shards.each_ref().map(|shard| shard.0.lock());
        let _shared = self.shared.0.lock();
        turn()
    }
}

/// What a limit keeps across the documents that hold it at one place: its
/// counters and its counts. Each form's bodies are compiled apart
/// ([`Counters`]), so a limit runs its own form's alone, behind the one
/// test of which it holds.
#[derive(Debug)]
enum State {
    /// Of a limit that states no budget of the output: the requests and
    /// the tokens, a table's slot of thirty-two bytes.
    Plain(Counters<PLAIN>),
    /// Of a limit that states the output's budget: each amount, a slot of
    /// forty bytes.
    WithOutput(Counters<EVERY>),
}

impl State {
    /// The state of a limit that has counted nothing, with a counter of
    /// each amount where `with_output` says that the limit states the
    /// output's budget.
    fn new(with_output: bool) -> Self {
        if with_output {
            Self::WithOutput(Counters::default())
        } else {
            Self::Plain(Counters::default())
        }
    }

    /// A copy of this state in the other form ([`Counters::kept`]): what a
    /// limit takes over where it states the output's budget and the limit
    /// before it stated none, or the other way round.
    fn reshaped(&self) -> Self {
        match self {
            Self::Plain(counters) => Self::WithOutput(counters.kept()),
            Self::WithOutput(counters) => Self::Plain(counters.kept()),
        }
    }
}

/// One limit of an admission: its budgets under the document in force,
/// the state it keeps across documents ([`Limit::succeed`]), and what it
/// has said under this one ([`Limit::say`]).
#[derive(Debug)]
pub(crate) struct Limit {
    /// The limit's own amounts: the budget of each tenant that it does
    /// not name, and the one budget that the requests of no tenant share.
    budget: Budget,
    /// The budgets of the tenants that the limit names, each by its
    /// tenant's fingerprint, in the order of the fingerprints
    /// ([`Self::with_tenants`]).
    own: Box<[(u64, Budget)]>,
    /// Whether a budget of the limit states an amount of tokens: of every
    /// kind together, or of the output ([`Self::counts_tokens`]).
    counts_tokens: bool,
    /// Whether a budget of the limit states the output's amount: its
    /// counters then keep each amount ([`State::WithOutput`]).
    with_output: bool,
    /// The seconds of each amount's rate that a bucket holds
    /// ([`Self::bursting`]): sixty where the limit states none.
    burst_s: u32,
    /// Whether the host's share follows the count of hosts that decide
    /// alone ([`Self::following`]): the limit's budgets are then stated
    /// anew behind a count that moved ([`Self::turn`]). `false` under a
    /// share that the document writes as a number, and in a host that
    /// reads none.
    follows: bool,
    /// Made at the limit's first request or its first turn, where the
    /// limit took over none.
    state: OnceLock<Arc<State>>,
    /// Whether the limit passed a new tenant uncounted past its bound
    /// under this document ([`TENANTS`]).
    past_bound: AtomicBool,
    /// Whether the log has said so.
    said: AtomicBool,
}

impl Limit {
    /// A limit that states `amounts` for a minute, in the order of
    /// [`AMOUNTS`], in a host that holds `share` of them. Its counters
    /// start full, and each bucket holds its whole amount
    /// ([`Self::bursting`]).
    pub(crate) fn new(amounts: [Option<u32>; AMOUNTS.len()], share: f64) -> Self {
        let [_, tokens, output] = amounts;
        Self {
            budget: Budget::of(amounts, share),
            own: Box::default(),
            counts_tokens: tokens.is_some() || output.is_some(),
            with_output: output.is_some(),
            burst_s: AdmissionRateLimit::MOST_BURST_SECONDS,
            follows: false,
            state: OnceLock::new(),
            past_bound: AtomicBool::new(false),
            said: AtomicBool::new(false),
        }
    }

    /// The limit with the amounts of their own that `tenants` states: for
    /// each tenant its fingerprint and its amounts, in the order of
    /// [`AMOUNTS`], in a host that holds `share` of them. An amount that a
    /// tenant states is its own in the place of the limit's, and one that
    /// it leaves out is the limit's. A limit counts tokens where a
    /// tenant's budget states them, and its counters keep each amount
    /// where a tenant's budget states the output's ([`State::WithOutput`]).
    ///
    /// Called where the limit is made, ahead of [`Self::bursting`] and of
    /// its first request: a limit that was charged keeps the counters it
    /// made.
    #[must_use]
    pub(crate) fn with_tenants(
        mut self,
        tenants: impl IntoIterator<Item = (u64, [Option<u32>; AMOUNTS.len()])>,
        share: f64,
    ) -> Self {
        let budget_of = |own| self.budget.with_own(own, share);
        let own = tenants.into_iter();
        let mut own: Vec<_> = own.map(|(tenant, own)| (tenant, budget_of(own))).collect();
        own.sort_unstable_by_key(|(tenant, _)| *tenant);
        for (_, budget) in &own {
            let [_, tokens, output] = budget.states();
            self.counts_tokens |= tokens || output;
            self.with_output |= output;
        }
        self.own = own.into();
        self
    }

    /// The limit with buckets that hold `seconds` of each amount's rate,
    /// from 1 to 60: the document's seconds of burst. A wave behind a quiet
    /// spell then passes that part of a minute's amount and no more, and
    /// the amount keeps its sum over time. At sixty the limit is as it
    /// was: a bucket holds its whole amount.
    ///
    /// Called where the limit is made, behind [`Self::with_tenants`]: it
    /// sizes the buckets of every budget that the limit holds by then.
    #[must_use]
    pub(crate) fn bursting(mut self, seconds: u32) -> Self {
        self.budget.bursting(seconds);
        for (_, budget) in &self.own {
            budget.bursting(seconds);
        }
        self.burst_s = seconds;
        self
    }

    /// The limit in a host whose share follows the count of hosts that
    /// decide alone under the spec (`share: auto`): each of its budgets is
    /// its amounts over that count, which the engine states anew behind a
    /// count that moved ([`Self::turn`]). Until a first count the share
    /// reads as 0: the limit has room for no request, and keeps each one
    /// out for one second ([`Budget::awaiting`]).
    ///
    /// Called where the limit is made, behind [`Self::bursting`]. A limit
    /// under a share that its document writes as a number never follows:
    /// its budgets are never written again, and it pays nothing for the
    /// word.
    #[must_use]
    pub(crate) fn following(mut self) -> Self {
        self.budget = self.budget.awaiting();
        for (_, budget) in &mut self.own {
            *budget = budget.awaiting();
        }
        self.follows = true;
        self
    }

    /// Whether the limit's budgets follow the count of hosts
    /// ([`Self::following`]).
    pub(crate) const fn follows(&self) -> bool {
        self.follows
    }

    /// States the budgets of a limit that follows the count of hosts anew,
    /// at `now`, the engine's clock in microseconds: the limit's own
    /// amounts and each named tenant's, in a host that is one of `hosts`
    /// that decide alone, each over that count itself
    /// ([`Budget::among`]), each bucket at the limit's seconds of burst.
    /// Any other limit is left as it is.
    ///
    /// The counters are settled first, by the budget that stood
    /// ([`Self::settle`]): the time a counter idled ahead of the turn is
    /// paid by those amounts, and the new ones pay the time behind it. A
    /// counter keeps what its key spent. So a larger part opens room at
    /// once, and under a smaller one a counter that stands over its new
    /// bucket refuses until the refill has paid.
    ///
    /// The write below lands behind `now`, by the settle's pass over the
    /// limit's counters and the wait for their locks. The new amounts pay
    /// a counter that stretch too. Where the counter judges a request
    /// ahead of the write, the amounts that stood pay up to that request's
    /// instant, and the new ones from there.
    ///
    /// The numbers are written in each budget's own place, under every
    /// lock of the limit's counters ([`Counters::locked`]). A judgment
    /// reads its budget under one of those locks, as it reads its counter:
    /// so it reads the numbers of one budget, and a turn costs it nothing.
    /// A limit that holds no counter yet makes its own here, as its first
    /// request would.
    ///
    /// The engine calls it under its document's lock of the turns
    /// (`Admitted::turn`), at its upkeep and where it puts a document in
    /// force, behind that document's take-over of the standing counters
    /// ([`Self::succeed`]). No request calls it: one call at a time.
    pub(crate) fn turn(&self, hosts: u32, now: u64) {
        if !self.follows {
            return;
        }
        self.settle(now);
        let among = |budget: &Budget| budget.among(hosts, self.burst_s);
        let next = among(&self.budget);
        let own: Vec<Budget> = self.own.iter().map(|(_, budget)| among(budget)).collect();
        self.locked(|| {
            self.budget.put(&next);
            for ((_, budget), next) in self.own.iter().zip(&own) {
                budget.put(next);
            }
        });
    }

    /// Runs `turn` under every lock of the limit's counters
    /// ([`Counters::locked`]), which the limit makes where it holds none
    /// yet.
    fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        match &**self.state() {
            State::Plain(counters) => counters.locked(turn),
            State::WithOutput(counters) => counters.locked(turn),
        }
    }

    /// Whether a budget of the limit states an amount of tokens, of every
    /// kind together or of the output: the limit then charges each
    /// request's size, which its host counts for it, and reads each
    /// request's end.
    pub(crate) const fn counts_tokens(&self) -> bool {
        self.counts_tokens
    }

    /// Whether a budget of the limit states the output's amount
    /// ([`Self::new`], [`Self::with_tenants`]).
    pub(crate) const fn counts_output(&self) -> bool {
        self.with_output
    }

    /// The budget of the request of `tenant`, a tenant's fingerprint, or
    /// zero for a request that states none: the limit's own amounts, or
    /// the tenant's where the limit names it ([`Self::with_tenants`]). A
    /// limit that names no tenant pays one test here.
    #[inline(always)]
    fn budget_of(&self, tenant: u64) -> &Budget {
        if self.own.is_empty() {
            &self.budget
        } else {
            self.own_of(tenant)
        }
    }

    /// [`Self::budget_of`] under a limit that names a tenant, out of line:
    /// a limit that names none runs no instruction of the search.
    #[inline(never)]
    fn own_of(&self, tenant: u64) -> &Budget {
        match self.own.binary_search_by_key(&tenant, |(named, _)| *named) {
            Ok(at) => &self.own[at].1,
            Err(_) => &self.budget,
        }
    }

    /// The limit's state: its own, made here, where it took over none.
    fn state(&self) -> &Arc<State> {
        self.state
            .get_or_init(|| Arc::new(State::new(self.with_output)))
    }

    /// Takes over what `standing` has counted, the limit at this one's
    /// place under the document before: its counters and its counts. Where
    /// the counters of both keep as many numbers the two share that state,
    /// so a request decided under either document is charged in one
    /// counter. Where one of the two states the output's budget and the
    /// other does not, this limit takes a copy in its own form
    /// ([`State::reshaped`]): each tenant keeps what it has spent of the
    /// requests and of the tokens, the output's budget starts full, and
    /// the limit's counts start from zero. A request that `standing` still
    /// charges behind the copy is not in it.
    ///
    /// Called ahead of this limit's first charge: a limit that has been
    /// charged keeps the state it made.
    ///
    /// A counter is refilled where it is charged, by the amounts of the
    /// limit that charges it. So the engine settles `standing` at the
    /// push ([`Self::settle`]), ahead of this call: the time a counter
    /// idled ahead of it is paid by the amounts of `standing`, this
    /// limit's amounts pay the time behind it alone, and a copy holds each
    /// counter as it was settled.
    pub(crate) fn succeed(&self, standing: &Self) {
        // A limit that was charged already keeps its own state: a state
        // that is set twice stays the first.
        if self.with_output == standing.with_output {
            let _ = self.state.set(Arc::clone(standing.state()));
        } else if let Some(counted) = standing.state.get() {
            let _ = self.state.set(Arc::new(counted.reshaped()));
        }
    }

    /// Looks at the request `ask` states under the limit's lock, holds the
    /// lock while the limits of `rest` answer ([`answered`]), and settles
    /// the request then ([`Judged::settle`]): one that goes on is charged
    /// and counted as passed, and one this limit keeps out is counted as
    /// refused, under the first amount with no room. `longest` takes this
    /// limit's wait where it is the longest so far. Returns the answer of
    /// this limit and those of `rest` ([`Passed`]): for a request that goes
    /// on the word of the limits that charged it, and for one that does not
    /// the first amount with no room among them.
    ///
    /// A new tenant past the table's bound passes uncounted. It is counted
    /// so where the request goes on: a limit passes no request that another
    /// refuses. The limit charged nothing then, and the word says so.
    fn answer<W: Marks>(&self, ask: Ask, longest: &mut Wait, rest: &[Self]) -> Passed<W> {
        match &**self.state() {
            State::Plain(counters) => self.answer_in(counters, ask, longest, rest),
            State::WithOutput(counters) => self.answer_with_output(counters, ask, longest, rest),
        }
    }

    /// [`Self::answer`] in the counters of a limit that states the
    /// output's budget, out of line, as its true-up is
    /// ([`Self::true_up_with_output`]): the judge of a limit that states
    /// none keeps the size it had.
    #[inline(never)]
    fn answer_with_output<W: Marks>(
        &self,
        counters: &Counters<EVERY>,
        ask: Ask,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        self.answer_in(counters, ask, longest, rest)
    }

    /// [`Self::answer`] in `counters`, the limit's own, of `N` amounts: a
    /// request that states no tenant under the one lock of such requests,
    /// and every other under its tenant's shard's.
    fn answer_in<W: Marks, const N: usize>(
        &self,
        counters: &Counters<N>,
        ask: Ask,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        let budget = self.budget_of(ask.tenant);
        if ask.tenant == 0 {
            let mut held = counters.shared.0.lock();
            let (counter, judged, _) = &mut *held;
            counter.refill(budget, ask.now);
            let wait = counter.wait(budget, ask.tokens);
            *longest = (*longest).max(wait);
            let passed = answered::<W>(rest, ask, longest);
            let passed = judged.settle(counter, budget, ask.tokens, wait, passed);
            return passed.map(|rest| rest.behind(true));
        }
        let (passed, past_bound) = counters.tenants.answer::<W>(budget, ask, longest, rest);
        if past_bound {
            self.latch();
        }
        passed.map(|rest| rest.behind(!past_bound))
    }

    /// Trues up the counter of a request that the limit charged, at `now`
    /// and by what `end` states ([`Counter::true_up`]): the counter of
    /// `tenant`, or the one that the requests of no tenant share. A limit
    /// that states the output's budget counts the end's output there too
    /// ([`Told`]). It moves no count of the limit's answers: a request is
    /// counted once, at its first decision.
    ///
    /// `again` says a word made again. The one counter of the requests
    /// that state no tenant passes none of them uncounted: it settles such
    /// a word both ways. The tenants' table gives it nothing back in a
    /// shard that has passed a tenant uncounted ([`Tenants::true_up`]).
    fn true_up(&self, tenant: u64, end: impl End, now: u64, again: bool) {
        match &**self.state() {
            State::Plain(counters) => self.true_up_in(counters, tenant, end, now, again),
            State::WithOutput(counters) => {
                self.true_up_with_output(counters, tenant, end, now, again);
            }
        }
    }

    /// [`Self::true_up`] in the counters of a limit that states the
    /// output's budget, out of line: a limit that states none runs its own
    /// form's body alone, behind the one test of which it holds.
    #[inline(never)]
    fn true_up_with_output(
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
        let budget = self.budget_of(tenant);
        if tenant != 0 {
            counters.tenants.true_up(tenant, budget, end, now, again);
            return;
        }
        let mut held = counters.shared.0.lock();
        let (counter, _, told) = &mut *held;
        // The counters of a limit that states no budget of the output
        // keep no output told: the end of a list that holds such a budget
        // hands them its output too, and they write none.
        if N == EVERY {
            *told += end.output();
        }
        counter.true_up(budget, end, now);
    }

    /// Latches that the limit passed a new tenant uncounted, by a read
    /// alone where it is latched already: a limit that passes many
    /// requests uncounted writes the word once.
    fn latch(&self) {
        if !self.past_bound.load(Relaxed) {
            self.past_bound.store(true, Relaxed);
        }
    }

    /// Settles the limit's counters at `now`, the engine's clock in
    /// microseconds: each is paid the time since its last refill by its
    /// own budget under this limit. A tenant's counter that has filled
    /// again is dropped ([`Tenants::sweep`]), and the one counter of the
    /// requests that state no tenant is filled where it stands. A limit
    /// that was never charged has nothing to settle.
    ///
    /// The upkeep's pass calls it, so the table holds the tenants whose
    /// budget is not full again and no others. The engine calls it too on
    /// a standing document's limit where the next document is applied,
    /// right ahead of the limit's take-over ([`Self::succeed`]) and behind
    /// the last word that the apply tells a stage. A request still charged
    /// under this limit behind that call is paid by these amounts as ever.
    /// A counter that nobody charges between the call and the swap is paid
    /// that stretch by the next amounts. The stretch is the engine's own
    /// work: the take-over of the document's limits, with a copy of the
    /// counters where a limit's output budget comes or goes, and the
    /// second take-over of the counts of sends under a load limit.
    pub(crate) fn settle(&self, now: u64) {
        match self.state.get().map(|state| &**state) {
            Some(State::Plain(counters)) => self.settle_in(counters, now),
            Some(State::WithOutput(counters)) => self.settle_in(counters, now),
            None => {}
        }
    }

    /// Settles `counters`, the limit's own, at `now` ([`Self::settle`]).
    fn settle_in<const N: usize>(&self, counters: &Counters<N>, now: u64) {
        counters.shared.0.lock().0.refill(&self.budget, now);
        counters.tenants.sweep(|tenant| self.budget_of(tenant), now);
    }

    /// Writes one warning where the limit has passed a new tenant
    /// uncounted under this document and has said nothing yet. It names
    /// the admission and the limit's place in its list, `rate_limit`. The
    /// upkeep's pass says it, within the second, and no request does.
    pub(crate) fn say(&self, admission: &str, limit: usize) {
        if !self.past_bound.load(Relaxed) || self.said.swap(true, Relaxed) {
            return;
        }
        warn!(
            %admission,
            rate_limit = limit,
            tenants = TENANTS,
            "an admission's rate limit counts its most tenants: a new tenant passes it uncounted"
        );
    }

    /// What the limit has counted, and the counters it holds now
    /// ([`Counts`]). A limit that states the output's budget reads the
    /// output tokens its ends told too. A read makes no state: a limit
    /// that was never charged reads its zeros.
    pub(crate) fn read(&self) -> Counts {
        let mut counts = Counts {
            states: self.states(),
            told: self.with_output.then_some(0),
            ..Counts::default()
        };
        match self.state.get().map(|state| &**state) {
            Some(State::Plain(counters)) => Self::read_in(counters, &mut counts),
            Some(State::WithOutput(counters)) => Self::read_in(counters, &mut counts),
            None => {}
        }
        counts
    }

    /// Which amounts a budget of the limit states, in the order of
    /// [`AMOUNTS`]: the limit's own, or one of a tenant that it names.
    fn states(&self) -> [bool; AMOUNTS.len()] {
        let own = self.own.iter().map(|(_, budget)| budget.states());
        own.fold(self.budget.states(), |any, states| {
            array::from_fn(|at| any[at] || states[at])
        })
    }

    /// Reads what the locks of `counters` counted into `counts`
    /// ([`Self::read`]): the requests by the limit's answer, the refused
    /// by amount, the counters that the tenants' table holds now, and the
    /// output told where `counts` keeps it. The one counter of the
    /// requests that state no tenant takes no place of the table, and is
    /// not among the counters held.
    fn read_in<const N: usize>(counters: &Counters<N>, counts: &mut Counts) {
        let (mut judged, mut past_bound) = (Judged::<N>::default(), 0);
        let mut told = Told::default();
        for shard in &counters.tenants.shards {
            let shard = shard.0.lock();
            judged.add(&shard.judged);
            past_bound += shard.past_bound;
            told += shard.told;
        }
        {
            let shared = counters.shared.0.lock();
            judged.add(&shared.1);
            told += shared.2;
        }
        counts.results = [judged.passed, judged.refused.iter().sum(), past_bound];
        for (count, judged) in counts.refused.iter_mut().zip(judged.refused) {
            *count = judged;
        }
        counts.counters = counters.tenants.held.load(Relaxed);
        if let Some(output) = &mut counts.told {
            *output = told;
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
    /// Which of those amounts a budget of the limit states: a series
    /// shows a row for each of them, and for one that holds a count
    /// ([`Self::by_amount`]).
    pub(crate) states: [bool; AMOUNTS.len()],
    /// The counters the limit's table holds now: one a tenant whose budget
    /// is not full again, [`TENANTS`] at the most.
    pub(crate) counters: usize,
    /// The output tokens of the requests the limit charged, as their good
    /// ends told them: under a limit that states the output's budget.
    /// `None` under one that states none: it counts no output, and its
    /// series show no such row.
    pub(crate) told: Option<u64>,
}

impl Counts {
    /// The requests of the result at `place` of [`RESULTS`] by the first
    /// amount that had no room, in the order of [`AMOUNTS`]: what the
    /// refused are told by. `None` for a result that names no amount.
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
        if place != REFUSED {
            return None;
        }
        let rows = AMOUNTS.into_iter().zip(self.refused).zip(self.states);
        Some(rows.filter_map(|(row, states)| (states || row.1 > 0).then_some(row)))
    }
}

/// A refusal of the limits, as the shed that answers it says it: the
/// retry hint ([`Wait::hint`]), and the first amount that had no room for
/// the request, in the order a refusal names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoRoom {
    pub(crate) retry_after_secs: u16,
    pub(crate) amount: Option<LimitAmount>,
}

/// What the limits of an admission answer one request: for a request that
/// goes on the word of those that charged it ([`Marks`]), and for one that
/// a limit keeps out the first amount with no room, in the order a
/// refusal names them, among the limits that have settled it so far. The
/// amount rides the answer back up the limits, so a request that goes on
/// writes no word for it.
type Passed<W> = Result<W, Option<LimitAmount>>;

/// What one request asks of the limits of its admission: its tenant's
/// fingerprint, zero where it states none, the tokens of its body, and
/// the engine's clock in microseconds.
#[derive(Clone, Copy, Debug)]
struct Ask {
    tenant: u64,
    tokens: f64,
    now: u64,
}

/// Judges one request in every limit of its admission, `limits`, at
/// `now`, the engine's clock in microseconds: the request of the tenant
/// whose fingerprint is `tenant`, zero where it states none, with
/// `tokens` prompt tokens. Returns its refusal where a limit has no room
/// for it ([`NoRoom`]): the retry hint and the first amount with no room.
/// `None` for a request that goes on.
///
/// The limits answer together ([`answered`]). A request that one of them
/// refuses charges no limit, and each of them that keeps it out counts it
/// as refused. A request that none refuses is charged in each.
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
pub(crate) fn judge(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<NoRoom> {
    let ask = Ask {
        tenant,
        tokens: f64::from(tokens),
        now,
    };
    let mut longest = Wait::None;
    let answer = answered::<()>(limits, ask, &mut longest);
    answer.err().map(|amount| NoRoom {
        retry_after_secs: longest.hint(),
        amount,
    })
}

/// [`judge`] under a document that states a limit of tokens, in a body of
/// its own: the other judge keeps no word. For a request that goes on it
/// returns the limits that charged it, a bit a limit by its place in the
/// list: what the word of its charge is made of ([`Charged::first`]).
///
/// # Errors
///
/// The refusal of a request that a limit refuses: its retry hint and the
/// first amount with no room ([`NoRoom`]).
#[inline(always)]
pub(crate) fn judge_marking(
    limits: &[Limit],
    tenant: u64,
    tokens: u32,
    now: u64,
) -> Result<u8, NoRoom> {
    let ask = Ask {
        tenant,
        tokens: f64::from(tokens),
        now,
    };
    let mut longest = Wait::None;
    let passed = answered::<u8>(limits, ask, &mut longest);
    passed.map_err(|amount| NoRoom {
        retry_after_secs: longest.hint(),
        amount,
    })
}

/// Asks each limit of `limits`, in the list's order, whether it has room
/// for the request `ask` states. Returns their answer ([`Passed`]): for a
/// request that goes on the word of those limits that charged it, and for
/// one that a limit keeps out the first amount with no room. `longest` is
/// the longest wait of the limits that answered so far.
///
/// Each limit looks under its lock and holds it while the limits behind
/// it answer ([`Limit::answer`]). So one request's locks are taken in
/// the list's order and held together, its answer is one, and each limit
/// settles it under the lock it looked under. A list holds four limits at
/// the most, so four calls stand on one another at the deepest.
fn answered<W: Marks>(limits: &[Limit], ask: Ask, longest: &mut Wait) -> Passed<W> {
    match limits.split_first() {
        // Behind the last limit: no limit that keeps the request out has
        // settled it yet, so no amount is named here.
        None if *longest == Wait::None => Ok(W::NONE),
        None => Err(None),
        Some((limit, rest)) => limit.answer(ask, longest, rest),
    }
}

/// What a judge keeps of the limits that charged a request it passes: a
/// word of them, a bit a limit by its place in its admission's list, or
/// nothing. The limits answer in a body compiled once for each
/// ([`answered`]). Under a document that states no limit of tokens the
/// judge keeps nothing, and holds no instruction of a word.
trait Marks: Copy {
    /// The word of no limit.
    const NONE: Self;

    /// This word of a list's later limits, behind the limit in front of
    /// them: that limit's bit stands under theirs, set where it `charged`
    /// the request.
    #[must_use]
    fn behind(self, charged: bool) -> Self;
}

impl Marks for () {
    const NONE: Self = ();

    #[inline(always)]
    fn behind(self, _: bool) {}
}

impl Marks for u8 {
    const NONE: Self = 0;

    #[inline(always)]
    fn behind(self, charged: bool) -> Self {
        (self << 1) | Self::from(charged)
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

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/limits/tests.rs"]
mod tests;
