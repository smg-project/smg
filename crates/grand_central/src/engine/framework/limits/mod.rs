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
//! **The bucket.** A bucket holds its limit's seconds of burst of the
//! amount ([`Limit::bursting`]): the whole budget at sixty, where a limit
//! states none. A request needs room in the bucket for what it asks, or
//! the whole bucket where it asks more than the bucket holds, and it takes
//! its whole ask: the refill pays what crosses the bucket. So does a
//! request that asks more than its host's share of the amount, up to the
//! amount as the limit states it. One that asks more than the stated
//! amount is never taken ([`Lack::room`]).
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
//! whose budget is not full again and no others. Where the host holds the
//! whole share, that is a minute behind a tenant's last charge at the
//! most. It is longer where a charge over the host's share left the
//! counter in debt, or a lease's end did ([`true_up`]). A request that
//! states no tenant passes such a limit uncounted too. The log says each
//! of the two causes once a document, from the upkeep's pass and never
//! from a request ([`Limit::say`]).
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
//! answer's tokens, the prompt's uncached tokens, its cached ones and the
//! whole prompt. Such a limit keeps six numbers a counter, the order of
//! [`AMOUNTS`], and a limit that states no kind keeps the two it kept
//! ([`Slot`]). Each runs bodies of its own, so a limit with no kind pays
//! one test for the other's slot. Where the engine estimates a cached part
//! of the body, a decision charges that part to the cached budget and the
//! rest to the uncached one ([`Parted`]). With no estimate the whole body
//! is uncached. The input takes the whole body, and the output nothing: a
//! budget that is asked nothing has room where it is not in debt
//! ([`Size::asks`]). A good end corrects each kind's budget by the counts
//! it states, less what the decision charged that budget ([`Ended`]), and
//! the limit counts those tokens by kind ([`KINDS`]).
//!
//! **Ahead of an estimate.** An estimate costs a naming of the request's
//! prompt. So the engine first asks the limits that enforce whether an
//! amount that needs no estimate keeps the request out ([`look_ahead`]).
//! Nothing is charged or counted there, and a request that one of them
//! keeps out is judged as with no estimate. A limit that awaits its first
//! count of hosts judges no size: the request takes its estimate.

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

use super::limit_hint::{Lack, Wait, MINUTE_SECS};
use crate::{
    document::spec::{AdmissionRateLimit, RateLimitBy, MAX_ADMISSIONS, MAX_ADMISSION_LIMITS},
    engine::decision::LimitAmount,
};

mod charged;

pub(crate) use charged::{true_up, untrued, Charged, EndCounts, Held};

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
pub(crate) const AMOUNTS: [LimitAmount; 6] = [
    LimitAmount::Requests,
    LimitAmount::Tokens,
    LimitAmount::OutputTokens,
    LimitAmount::UncachedTokens,
    LimitAmount::CachedTokens,
    LimitAmount::InputTokens,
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

/// A body with no estimate of a cached part: the whole of it is asked of
/// the uncached input and of the input, and nothing of the cached input.
impl Size for f64 {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let every = [1.0, self, 0.0, self, 0.0, self];
        array::from_fn(|at| every[at])
    }
}

/// A body of `tokens` tokens of which the engine estimates `cached` as
/// held in a cache ([`Held`]): that part is asked of the cached input, the
/// rest of the uncached input, and the whole body of the input.
#[derive(Clone, Copy, Debug)]
struct Parted {
    tokens: f64,
    cached: f64,
}

impl Size for Parted {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let uncached = self.tokens - self.cached;
        let every = [1.0, self.tokens, 0.0, uncached, self.cached, self.tokens];
        array::from_fn(|at| every[at])
    }
}

/// A body ahead of its estimate ([`look_ahead`]): the amounts that need
/// none, the input's among them, are asked as ever, and each part of the
/// input nothing, so it keeps the request out only where it is in debt.
#[derive(Clone, Copy, Debug)]
struct Ahead(f64);

impl Size for Ahead {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let every = [1.0, self.0, 0.0, 0.0, 0.0, self.0];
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
    fn bursting(self, seconds: u32) -> Self {
        let seconds = f64::from(seconds);
        let whole_minute = seconds >= MINUTE_SECS;
        for amount in &self.0 {
            let whole = amount.whole.get();
            let part = whole * seconds / MINUTE_SECS;
            amount.bucket.set(if whole_minute { whole } else { part });
        }
        self
    }

    /// Whether the budget stands at no count of hosts yet
    /// ([`Self::awaiting`]): the bucket of an amount that its limit states
    /// is no number.
    fn awaits(&self) -> bool {
        self.0.iter().any(|amount| amount.bucket.get().is_nan())
    }

    /// What `wait` says of a request ahead of its estimate
    /// ([`look_ahead`]), asked under the lock that `wait` was read under.
    /// A budget that awaits its first count keeps the request out whatever
    /// it asks, and says so.
    fn looked(&self, wait: Wait) -> Look {
        match wait {
            Wait::None => Look::Room,
            _ if self.awaits() => Look::Awaits,
            _ => Look::KeptOut,
        }
    }

    /// Which amounts the limit states, in the order of [`AMOUNTS`].
    fn states(&self) -> [bool; AMOUNTS.len()] {
        self.0.each_ref().map(|amount| amount.stated.is_finite())
    }
}

/// One counter: what its key has spent of a limit's amounts, the first `N`
/// of [`AMOUNTS`], and the engine's clock at its last refill, in
/// microseconds. A limit that states no kind keeps two numbers:
/// twenty-four bytes, and with its key a table's slot of thirty-two. A
/// limit that states a kind keeps the six: fifty-six bytes, and a slot of
/// sixty-four.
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

    /// Charges one request of `tokens` tokens at `now`, where each amount
    /// of `budget` has room for what the request asks of it
    /// ([`Size::asks`], [`Lack::room`]). Returns whether they had: with no
    /// room in one, the counter takes nothing. A request that is charged
    /// takes its whole ask, also where it asks more than a bucket holds:
    /// the refill pays what crosses the bucket.
    fn charge(&mut self, budget: &Budget, tokens: impl Size, now: u64) -> bool {
        self.refill(budget, now);
        let mut stands = self.spent.iter().zip(tokens.asks::<N>()).zip(&budget.0);
        let room = stands.all(|((spent, ask), amount)| amount.lack(*spent, ask).room());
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
        let waits = stands.map(|((spent, asked), amount)| amount.lack(*spent, asked).wait());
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
            if !of.lack(spent, ask).room() {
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
        [self, 0.0, 0.0, 0.0, 0.0]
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
/// reads them (`true_up_by_kind`): made once an end, and read by each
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

    /// Counts one request by whether the limit had `room` for it. A
    /// request the limit had no room for is counted under the amount that
    /// `lacks` names, which is asked for it alone, and that amount is
    /// returned: none for a request with room.
    fn count(&mut self, room: bool, lacks: impl FnOnce() -> LimitAmount) -> Option<LimitAmount> {
        if room {
            self.passed += 1;
            None
        } else {
            let amount = lacks();
            count_by(&mut self.would_refuse, amount);
            Some(amount)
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
    /// table is full. Beside [`Answer::WouldRefuse`] stands the amount that
    /// the request lacked ([`Judged::count`]), and beside each other answer
    /// none: the caller tells it with the lock free again.
    fn charge(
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

    /// What the counter of the tenant of `ask` says of the request `ask`
    /// states, ahead of its estimate ([`Limit::keeps_out`]): read under
    /// the shard's lock, with nothing counted and nothing taken. A tenant
    /// the table does not hold has its whole budget and takes no place.
    /// Where the table is full it is not judged, as a limit that enforces
    /// passes it uncounted.
    fn keeps_out(&self, budget: &Budget, ask: Ask<Ahead>) -> Look {
        let mut shard = self.shard(ask.tenant).0.lock();
        let wait = match shard.counters.get_mut(&ask.tenant) {
            Some(counter) => {
                counter.refill(budget, ask.now);
                counter.wait(budget, ask.tokens)
            }
            None if self.held.load(Relaxed) >= TENANTS => Wait::None,
            None => Counter::<N>::default().wait(budget, ask.tokens),
        };
        budget.looked(wait)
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

    /// Runs `turn` under every lock of these counters, and returns what it
    /// returns: the one lock of a limit by admission, or each shard's of a
    /// table by tenant, taken in the shards' order and held together.
    /// Every judgment reads its limit's budget under one of them. So what
    /// `turn` writes of that budget, no judgment reads in part.
    ///
    /// A table's turn waits for each shard's judgment in flight. Under a
    /// limit that enforces, that judgment is its request's chain: it keeps
    /// the shard while the limits behind it answer. The turn holds the
    /// shards it has taken while it waits for the rest, and then for the
    /// write, a handful of stores. So a request on a shard taken early
    /// waits out the judgments in flight on the later ones, once a turn.
    fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        match self {
            Self::Admission(counter) => {
                let _held = counter.lock();
                turn()
            }
            Self::Tenants(tenants) => {
                let _held = tenants.shards.each_ref().map(|shard| shard.0.lock());
                turn()
            }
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
    /// Of a limit that states a kind: each amount, a slot of sixty-four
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
    /// The seconds of each amount's rate that a bucket holds
    /// ([`Self::bursting`]): sixty where the limit states none.
    burst_s: u32,
    /// Whether the host's share follows the count of hosts that decide
    /// alone ([`Self::following`]): the limit's budget is then stated anew
    /// behind a count that moved ([`Self::turn`]). `false` under a share
    /// that the document writes as a number, and in a host that reads none.
    follows: bool,
    /// Made at the limit's first request or its first turn, where the
    /// limit took over none.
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
            budget: Budget::of([requests, tokens, None, None, None, None], share),
            counts_tokens: tokens.is_some(),
            by_kind: false,
            enforces: false,
            burst_s: AdmissionRateLimit::MOST_BURST_SECONDS,
            follows: false,
            state: OnceLock::new(),
            latched: AtomicU8::new(0),
            said: AtomicU8::new(0),
        }
    }

    /// The limit with the budgets of `kinds` for a minute, where it states
    /// one: the output's tokens, the uncached input's, the cached input's
    /// and the input's, the order of [`AMOUNTS`] behind the first two, in a
    /// host that holds `share` of them. A limit that states a kind counts
    /// tokens, and its counters keep each amount ([`Slot::ByKind`]). With
    /// no kind stated the limit is as it was.
    ///
    /// Called where the limit is made, ahead of its first request: a
    /// limit that was charged keeps the counters it made.
    #[must_use]
    pub(crate) fn with_kinds(mut self, kinds: [Option<u32>; EVERY - PLAIN], share: f64) -> Self {
        let [output, uncached, cached, input] = kinds;
        let stated = Budget::of([None, None, output, uncached, cached, input], share);
        for (amount, kind) in self.budget.0.iter_mut().zip(stated.0).skip(PLAIN) {
            *amount = kind;
        }
        self.by_kind = kinds.iter().any(Option::is_some);
        self.counts_tokens |= self.by_kind;
        self
    }

    /// The limit with buckets that hold `seconds` of each amount's rate,
    /// from 1 to 60: the document's seconds of burst. A wave behind a quiet
    /// spell then passes that part of a minute's amount and no more, and
    /// the amount keeps its sum over time. At sixty the limit is as it
    /// was: a bucket holds its whole amount.
    ///
    /// Called where the limit is made, behind [`Self::with_kinds`]: it
    /// sizes the buckets of the amounts that the limit states by then.
    #[must_use]
    pub(crate) fn bursting(mut self, seconds: u32) -> Self {
        self.budget = self.budget.bursting(seconds);
        self.burst_s = seconds;
        self
    }

    /// The limit in a host whose share follows the count of hosts that
    /// decide alone under the spec (`share: auto`): its budget is its
    /// amounts over that count, which the engine states anew behind a
    /// count that moved ([`Self::turn`]). Until a first count the share
    /// reads as 0: the limit has room for no request, and keeps each one
    /// out for one second ([`Budget::awaiting`]).
    ///
    /// Called where the limit is made, behind [`Self::bursting`]. A limit
    /// under a share that its document writes as a number never follows:
    /// its budget is never written again, and it pays nothing for the
    /// word.
    #[must_use]
    pub(crate) fn following(mut self) -> Self {
        self.budget = self.budget.awaiting();
        self.follows = true;
        self
    }

    /// Whether the limit's budget follows the count of hosts
    /// ([`Self::following`]).
    pub(crate) const fn follows(&self) -> bool {
        self.follows
    }

    /// States the budget of a limit that follows the count of hosts anew,
    /// at `now`, the engine's clock in microseconds: its amounts in a host
    /// that is one of `hosts` that decide alone, each over that count
    /// itself ([`Budget::among`]), each bucket at the limit's seconds of
    /// burst. Any other limit is left as it is.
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
    /// The numbers are written in the budget's own place, under every lock
    /// of the limit's counters ([`Counters::locked`]). A judgment reads
    /// its budget under one of those locks, as it reads its counter: so it
    /// reads the numbers of one budget, and a turn costs it nothing. A
    /// limit that holds no counter yet makes its own here, as its first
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
        let next = self.budget.among(hosts, self.burst_s);
        self.locked(|| self.budget.put(&next));
    }

    /// Runs `turn` under every lock of the limit's counters
    /// ([`Counters::locked`]), which the limit makes where it holds none
    /// yet.
    fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        match &self.state().counters {
            Slot::Plain(counters) => counters.locked(turn),
            Slot::ByKind(counters) => counters.locked(turn),
        }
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

    /// Whether the limit states the budget of a part of the input, the
    /// uncached or the cached: a decision that estimates the cached part of
    /// its request's body charges such a limit by the estimate
    /// ([`judge_estimated`]). One of the output or the whole input alone
    /// reads no part of a body, and takes none.
    pub(crate) fn takes_estimate(&self) -> bool {
        let [.., uncached, cached, _] = self.budget.states();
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
    /// is charged; one it has no room for takes nothing, and `lacked` is
    /// told the first amount that had no room for it, in the order a
    /// refusal names them. It is told with the limit's lock free again,
    /// and of no other request: one with room pays nothing for the word.
    ///
    /// In line at each judge ([`judge`], [`judge_marking`]): it stood in
    /// line while one judge called it, and the judge that marks is a second
    /// caller, which would put it out of line for both.
    #[inline(always)]
    pub(crate) fn charge(
        &self,
        tenant: u64,
        tokens: u32,
        now: u64,
        lacked: impl FnOnce(LimitAmount),
    ) -> Answer {
        self.charge_sized(tenant, f64::from(tokens), now, lacked)
    }

    /// [`Self::charge`] by the size its request states in one of the forms
    /// a judge hands ([`Size`]): the body alone, or the body with the part
    /// of it that the engine estimates as cached. In line at each judge,
    /// as [`Self::charge`] is.
    #[inline(always)]
    fn charge_sized(
        &self,
        tenant: u64,
        tokens: impl Size,
        now: u64,
        lacked: impl FnOnce(LimitAmount),
    ) -> Answer {
        let state = self.state();
        match &state.counters {
            Slot::Plain(counters) => self.charge_in(counters, state, tenant, tokens, now, lacked),
            Slot::ByKind(counters) => self.charge_in(counters, state, tenant, tokens, now, lacked),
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
        lacked: impl FnOnce(LimitAmount),
    ) -> Answer {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged, _) = &mut *held;
                let room = counter.charge(&self.budget, tokens, now);
                let lacks = judged.count(room, || counter.lacks(&self.budget, tokens));
                // A request with room leaves here, and gives the lock back
                // as it did: it runs no test for the word.
                let Some(amount) = lacks else {
                    return Answer::Passed;
                };
                drop(held);
                lacked(amount);
                Answer::WouldRefuse
            }
            Counters::Tenants(tenants) => {
                if tenant == 0 {
                    state.no_tenant.fetch_add(1, Relaxed);
                    self.latch(NO_TENANT);
                    return Answer::NoTenant;
                }
                let (answer, lacks) = tenants.charge(tenant, &self.budget, tokens, now);
                // One test for a request that the table charged, as before
                // the word. The table answers no room with its amount, and
                // else that it is past its bound.
                if answer != Answer::Passed {
                    match lacks {
                        Some(amount) => lacked(amount),
                        None => self.latch(PAST_BOUND),
                    }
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

    /// What the limit says of the request `ask` states, ahead of its
    /// estimate ([`look_ahead`]). It has no room where an amount that
    /// needs no estimate lacks, or a kind's budget is in debt, and for no
    /// request while it awaits its first count of hosts. The limit's lock
    /// is taken for the read alone, and the answer is made under it.
    /// Nothing is counted and nothing is taken: the judge that follows
    /// counts the request, and charges it where it goes on.
    ///
    /// A request that states no tenant passes a limit by tenant, and so
    /// does a new tenant past the table's bound, as under its judge
    /// ([`Self::enforce`]).
    fn keeps_out(&self, ask: Ask<Ahead>) -> Look {
        match &self.state().counters {
            Slot::Plain(counters) => self.keeps_out_in(counters, ask),
            Slot::ByKind(counters) => self.keeps_out_in(counters, ask),
        }
    }

    /// [`Self::keeps_out`] in `counters`, the limit's own, of `N` amounts.
    fn keeps_out_in<const N: usize>(&self, counters: &Counters<N>, ask: Ask<Ahead>) -> Look {
        match counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, ..) = &mut *held;
                counter.refill(&self.budget, ask.now);
                self.budget.looked(counter.wait(&self.budget, ask.tokens))
            }
            Counters::Tenants(tenants) if ask.tenant != 0 => tenants.keeps_out(&self.budget, ask),
            Counters::Tenants(_) => Look::Room,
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
/// A request that goes on may find no room in a limit that does not
/// enforce. `lacked` is told the first amount with no room there, once for
/// each such limit. A request that a limit refuses tells nothing: its
/// refusal names its amount.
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
    lacked: impl Fn(LimitAmount),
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
            limit.charge(tenant, tokens, now, &lacked);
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
/// ([`Charged::first`]). `lacked` is told as [`judge`] tells it.
///
/// Always in line: with the estimate's step as a second caller a build
/// left it out of line, and each charge under a limit that states no
/// part of the input paid 11 to 29 instructions for the call, counted with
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
    lacked: impl Fn(LimitAmount),
) -> Result<u8, NoRoom> {
    marking(limits, tenant, f64::from(tokens), now, lacked)
}

/// [`judge_marking`] for a request of whose body the engine estimates a
/// cached part: `held` is the body and that part, as the word of the
/// charge keeps it ([`Held`]). Each limit is asked the part of its cached
/// budget and the rest of the body of its uncached one ([`Parted`]), and
/// every other amount as ever. It is the request's one charge: the limits
/// that enforce answer together, and a request that one of them refuses
/// charges none. `lacked` is told as [`judge`] tells it.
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
    lacked: impl Fn(LimitAmount),
) -> Result<u8, NoRoom> {
    marking(limits, tenant, held.parted(), now, lacked)
}

/// The one body of the judges that mark ([`judge_marking`],
/// [`judge_estimated`]), compiled once for each form of a request's size
/// ([`Size`]) and in line at each: a request with no estimate runs the
/// body it ran.
#[inline(always)]
fn marking<S: Size>(
    limits: &[Limit],
    tenant: u64,
    tokens: S,
    now: u64,
    lacked: impl Fn(LimitAmount),
) -> Result<u8, NoRoom> {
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
                if limit.charge_sized(tenant, tokens, now, &lacked) == Answer::Passed {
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

/// What the limits that enforce say of a request ahead of an estimate of
/// its cached part ([`look_ahead`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    /// Each amount that needs no estimate has room, and no kind's budget
    /// is in debt.
    Room,
    /// An amount that needs no estimate lacks, or a kind's budget is in
    /// debt: the request is refused whatever its estimate says.
    KeptOut,
    /// A limit awaits its first count of hosts ([`Limit::following`]): it
    /// keeps every request out, and has judged no size.
    Awaits,
}

/// What the limits of `limits` that enforce say at `now` of one request
/// of `tenant` with `tokens` tokens, ahead of an estimate of its cached
/// part: [`Look::Room`] where each has room for it. A limit has no room
/// where an amount that needs no estimate lacks, the requests, the tokens
/// of every kind together or the input's, or a kind's budget is in debt
/// ([`Ahead`]). Such a request is refused whatever its estimate says
/// ([`Look::KeptOut`]). So its caller takes none, and judges the request
/// as with no estimate ([`judge_marking`]).
///
/// A limit that awaits its first count of hosts has room for no request,
/// which says nothing of the request's size ([`Look::Awaits`]). Judged
/// with its whole body as uncached, a prompt that a worker holds would be
/// told that no retry helps wherever that body is over the uncached
/// amount, though it passes once a count stands. So its caller takes the
/// estimate. The limit answers under the lock it looked under: a count
/// that lands behind the look turns nothing of the answer.
///
/// A limit that awaits answers ahead of one that keeps the request out,
/// wherever the two stand in the list: a turn states a list's limits one
/// at a time, so a limit that stands at the count and is spent may stand
/// ahead of one that awaits it still. Every limit that enforces is
/// looked at until one awaits.
///
/// Each limit is read under its own lock, one at a time, with nothing
/// counted and nothing taken. The judge that follows is the request's one
/// charge, and its test is the one that counts: a request that passes here
/// may still be refused there, where another request took the room between
/// the two. A limit that does not enforce refuses nothing, and is not
/// asked.
pub(crate) fn look_ahead(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Look {
    let ask = Ask {
        tenant,
        tokens: Ahead(f64::from(tokens)),
        now,
    };
    let mut said = Look::Room;
    for limit in limits.iter().filter(|limit| limit.enforces) {
        match limit.keeps_out(ask) {
            Look::Awaits => return Look::Awaits,
            Look::KeptOut => said = Look::KeptOut,
            Look::Room => {}
        }
    }
    said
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

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/limits/tests.rs"]
mod tests;
