//! The counters of an admission's limits: what each budget has spent, and for whom.
//!
//! A limit gives a tenant, or every request of an admission's bindings, a budget of requests
//! and tokens for a minute. A counter is a bucket ([`Counter`]): it starts full, a charge takes
//! from it, and it refills evenly, the whole budget in a minute and never past it. A request is
//! charged once, as one request and the tokens its host states of its body.
//! - **Bucket**: holds the limit's seconds of burst ([`Limit::bursting`]), the whole budget at
//!   sixty where none is stated. A request that asks more than the bucket needs the whole
//!   bucket, and takes its whole ask; above the stated amount it is never taken
//!   ([`Counter::charge`], [`Lack::room`]).
//! - **Count-only**: a limit counts its [`Answer`]: it charges with room, takes nothing
//!   without, and counts a would-refuse.
//! - **`enforce`**: the limits of one admission that enforce answer a request together, each
//!   under its lock, all held until the last has answered. A request one of them refuses
//!   charges no limit; one that none refuses is charged in each. A refusal says how long the
//!   request is kept out ([`judge`], [`Wait`]).
//! - **By tenant**: one counter per tenant fingerprint, [`TENANTS`] at most ([`Tenants`]). Past
//!   that a new tenant passes uncounted, as does a request that states no tenant. The upkeep's
//!   pass drops a counter that has filled again ([`Limit::sweep`]), so the table holds only
//!   tenants whose budget is not full: a minute behind a tenant's last charge at most where the
//!   host holds the whole share, longer where a charge over the share, or a lease's end
//!   ([`true_up`]), left the counter in debt. The log says each of the two causes once a
//!   document, never from a request ([`Limit::say`]).
//! - **Pushed document**: counters and counts are one value, which the limit at the same place
//!   of the next document takes over where it counts by the same key ([`Limit::succeed`]).
//!   Amounts are the next document's at once; a counter holds what was spent, never what is
//!   left ([`Limit::settle`]).
//! - **Lease's end**: a limit of tokens trues up a charged request ([`true_up`], [`Charged`]):
//!   it can give back, to nothing spent at most, or leave the counter in debt, which the refill
//!   pays.
//! - **By kind**: a limit may state budgets for the output, the uncached, the cached and the whole
//!   input, and counts those tokens by kind ([`KINDS`]). It keeps six numbers a
//!   counter, in the order of [`AMOUNTS`], and one that states no kind keeps two ([`Slot`]). An
//!   estimated cached part of the body is charged to the cached budget and the rest to the
//!   uncached ([`Parted`]), else the whole body is uncached; a good end corrects each kind by
//!   its counts ([`Ended`]).
//! - **Before an estimate**: naming a prompt costs a cache lookup; [`look_ahead`] can settle a
//!   refusal without it.

use std::{
    array,
    hint::cold_path,
    sync::{
        atomic::{AtomicU64, AtomicU8, Ordering::Relaxed},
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
#[cfg(feature = "controller")]
pub(crate) mod spending;
mod tenants;

pub(crate) use charged::{true_up, untrued, Charged, EndCounts, Held};
// `Shard` is named only by doc links of this module.
#[cfg(doc)]
use tenants::Shard;
use tenants::Tenants;

/// The most tenants one limit counts. A new tenant past it passes uncounted
/// ([`Answer::PastBound`]) until the upkeep's pass drops a counter ([`Limit::sweep`]).
pub(crate) const TENANTS: usize = 65_536;

/// A minute on the engine's clock, in microseconds.
const MINUTE_MICROS: f64 = 60_000_000.0;

/// The multiplier on each number a budget among hosts derives ([`Budget::among`]): one part in
/// 2^40 over one, 4,096 of a float's last steps, on the part of a minute, the bucket and the
/// refill of a microsecond.
///
/// A count of hosts leaves parts no float holds: 120 a minute among 7 hosts under 6 seconds of
/// burst are 12 over 7 a bucket, refilled 2 over 7 a second. The refill's rounding may read a
/// counter a last step short of the brim, or of its own empty mark, at the exact instant the
/// refill ends. Without the slack, the request one second behind the first is refused there,
/// and the one ahead of it is told to wait two seconds; so is a request that asks more than its
/// bucket, which has room on a full counter alone. With it a request has room at that instant,
/// and a refusal says the exact seconds.
///
/// The slack is wide beside one refill's rounding, a step or two, and narrow beside all a limit
/// counts: a bucket holds no whole ask more, as its part is a whole count of sixtieths over the
/// hosts and the next whole number is more than one part in 2^38 away, for every stated amount.
/// A request passes sooner than its exact instant by one part in 2^40 of its wait and its
/// bucket's seconds (under a tenth of a microsecond for the longest wait a hint says), and a
/// host fills one part in 2^40 more than its part. It covers one refill, not a counter's whole
/// past: each look stores its refill under any budget, and many between two charges keep their
/// rounding. A load limit's bound tests take the same slack ([`super::admission::fits`]).
pub(super) const SLACK: f64 = 1.0 + 4096.0 * f64::EPSILON;

/// The results a limit counts, as its series names them, in the order of [`Limit::read`].
/// `refused` stays zero for a limit that does not enforce.
pub(crate) const RESULTS: [&str; 5] = [
    "passed",
    "refused",
    "would-refuse",
    "no-tenant",
    "past-bound",
];

/// The amounts a limit can state, in the order a counter keeps them and a refusal names them
/// ([`LimitAmount`]). A refusal or would-refuse is counted by the first one with no room
/// ([`Counts`]).
pub(crate) const AMOUNTS: [LimitAmount; 6] = [
    LimitAmount::Requests,
    LimitAmount::Tokens,
    LimitAmount::OutputTokens,
    LimitAmount::UncachedTokens,
    LimitAmount::CachedTokens,
    LimitAmount::InputTokens,
];

const INPUT_PARTS: [LimitAmount; 2] = [LimitAmount::UncachedTokens, LimitAmount::CachedTokens];

/// The amounts a limit that states no kind counts: the first two of [`AMOUNTS`].
const PLAIN: usize = 2;

/// The amounts a limit that states a kind counts: all of [`AMOUNTS`].
const EVERY: usize = AMOUNTS.len();

/// The kinds a limit tells its ends' tokens by, as its series names them, in the order of
/// [`Counts::told`].
pub(crate) const KINDS: [&str; 3] = ["uncached", "cached", "output"];

/// What a request states of its size to the limits that judge it: its tokens of every kind
/// together, and what the engine knows of their kinds at its decision. Judge bodies are
/// compiled once per form, so a request with no estimate runs bodies without the split.
trait Size: Copy {
    /// What a request asks of each amount at its decision, in the order of [`AMOUNTS`]: one
    /// request, and its tokens of every kind together. The output is asked nothing (nobody
    /// knows an answer's length), and an amount asked nothing has room where it is not in
    /// debt: an end may take a counter past its budget, and the refill pays that back. A
    /// counter takes the first `N` only, so a two-number counter loops over two.
    fn asks<const N: usize>(self) -> [f64; N];
}

/// A body with no estimate of a cached part: all of it is asked of the uncached input and of
/// the input, none of the cached input.
impl Size for f64 {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let every = [1.0, self, 0.0, self, 0.0, self];
        array::from_fn(|at| every[at])
    }
}

/// A body of `tokens` tokens of which the engine estimates `cached` as held in a cache
/// ([`Held`]): that part is asked of the cached input, the rest of the uncached input, the
/// whole of the input.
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

/// The cause a limit latches where it passes a request that states no tenant uncounted.
const NO_TENANT: u8 = 1;

/// The cause a limit latches where it passes a new tenant uncounted past its bound.
const PAST_BOUND: u8 = 2;

/// What a limit answered one request, at the place of its word among [`RESULTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The limit had room, and the request is charged.
    Passed = 0,
    /// The limit enforces and had no room: the request is refused and takes nothing of any
    /// limit ([`judge`]).
    Refused = 1,
    /// No room, and the limit does not enforce: the request takes nothing of it and goes
    /// on.
    WouldRefuse = 2,
    /// The request states no tenant: it passes a limit by tenant uncounted.
    NoTenant = 3,
    /// The limit counts [`TENANTS`] already: a new tenant passes uncounted.
    PastBound = 4,
}

/// One number of an [`Amount`] that a host's share moves, as its bits: one plain move reads or
/// writes it.
#[derive(Debug)]
struct Moved(AtomicU64);

impl Moved {
    fn new(number: f64) -> Self {
        Self(AtomicU64::new(number.to_bits()))
    }

    #[inline(always)]
    fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Relaxed))
    }

    fn set(&self, number: f64) {
        self.0.store(number.to_bits(), Relaxed);
    }
}

/// One amount of a limit for a minute, what its bucket holds of it, and what it refills in a
/// microsecond. An amount the limit does not state is infinite: a request always has room in
/// it, and a refill gives back whatever was taken of it.
///
/// The first three numbers are the ones a host's share moves. A limit whose share follows the
/// count of hosts writes them anew behind a count that moved, under every lock of its counters
/// ([`Limit::turn`]), each with [`SLACK`]. A judgment reads them under one of those locks, as
/// it reads its counter, so it reads the numbers of one budget and takes no lock of its own for
/// them. Any other limit never writes them.
#[derive(Debug)]
struct Amount {
    whole: Moved,
    /// The most a counter holds spent of the amount with room left: the whole amount, or
    /// the part its limit's seconds of burst fill ([`Budget::bursting`]).
    bucket: Moved,
    a_micro: Moved,
    /// The amount as the limit states it, at a share of one: the most a request may ask
    /// ([`Lack::bound`]). Kept as stated: the host's part over its share reads other bits
    /// for some amounts.
    stated: f64,
}

impl Amount {
    /// The amount its limit states as `stated`, with the three numbers a share moves as
    /// `moved` gives them: the whole part, the bucket, and the refill of a microsecond.
    fn at(stated: f64, moved: [f64; 3]) -> Self {
        let [whole, bucket, a_micro] = moved.map(Moved::new);
        Self {
            whole,
            bucket,
            a_micro,
            stated,
        }
    }

    /// What a request that asks `asked` of the amount meets where `spent` is spent of it:
    /// the limit's one test ([`Lack::room`]) and its wait ([`Lack::wait`]) read this.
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

/// A limit's amounts, in the order of [`AMOUNTS`]. A counter reads as many as it keeps numbers,
/// from the first.
#[derive(Debug)]
struct Budget([Amount; AMOUNTS.len()]);

impl Budget {
    /// The budget of a limit that states `amounts` for a minute, in the order of
    /// [`AMOUNTS`], in a host that holds `share` of them. Each bucket holds its whole
    /// amount.
    fn of(amounts: [Option<u32>; AMOUNTS.len()], share: f64) -> Self {
        Self(amounts.map(|stated| {
            let whole = stated.map_or(f64::INFINITY, |stated| f64::from(stated) * share);
            let stated = stated.map_or(f64::INFINITY, f64::from);
            Amount::at(stated, [whole, whole, whole / MINUTE_MICROS])
        }))
    }

    /// The budget of the same stated amounts in a host that is one of `hosts` that decide
    /// alone, each bucket at `seconds` of its amount's rate: each amount over the count
    /// itself, so the part of an amount that the count divides whole is that whole number,
    /// where times a rounded part of one it may fall just under it (98 times 1 over 49). A
    /// bucket under sixty seconds is the stated amount times the seconds, over sixty times
    /// the count: two whole products and one division; at sixty it is the whole part. Each
    /// part takes [`SLACK`], and the refill is the minute's part with its slack over a
    /// minute: a request has room at the exact instant its refill ends, and a bucket of a
    /// whole count holds that count of requests, and no other. An amount the limit does not
    /// state stays infinite.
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

    /// The budget of the same stated amounts in a host whose share follows a count that no
    /// host stated yet: a share of 0. A stated amount fills nothing and its bucket is NaN:
    /// no room for any request, and never full, so nothing passes from a full counter
    /// either ([`Lack::room`]). A request it keeps out waits one second ([`Lack::wait`]);
    /// one that asks more than the stated amount is never taken, as under any budget. An
    /// amount the limit does not state stays infinite.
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

    /// Puts the numbers of `next` that a share moves in the place of this budget's own. The
    /// caller holds every lock under which a judgment reads them ([`Limit::turn`]).
    fn put(&self, next: &Self) {
        for (amount, next) in self.0.iter().zip(&next.0) {
            amount.whole.set(next.whole.get());
            amount.bucket.set(next.bucket.get());
            amount.a_micro.set(next.a_micro.get());
        }
    }

    /// The budget with buckets of `seconds` of each amount's rate: that many sixtieths of
    /// the amount. At sixty a bucket is its whole amount, to the bit; under sixty the
    /// product comes before the division, so a bucket of a whole count is that count (the
    /// amount times a rounded part of sixty may fall just under it, and the bucket's last
    /// request would find no room). The refill does not move: an amount fills whole in a
    /// minute, whatever its bucket holds.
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

    /// Whether the budget has no count of hosts yet ([`Self::awaiting`]): the bucket of a
    /// stated amount is NaN.
    fn awaits(&self) -> bool {
        self.0.iter().any(|amount| amount.bucket.get().is_nan())
    }

    /// Which amounts the limit states, in the order of [`AMOUNTS`].
    fn states(&self) -> [bool; AMOUNTS.len()] {
        self.0.each_ref().map(|amount| amount.stated.is_finite())
    }
}

/// One counter: what its key has spent of a limit's amounts, the first `N` of [`AMOUNTS`], and
/// the engine's clock at its last refill, in microseconds. A limit that states no kind keeps
/// two numbers: 24 bytes, and 32 with its key as a table slot. One that states a kind keeps
/// six: 56 and 64.
///
/// It holds what was spent, not what is left: a counter never charged and one that has filled
/// again are one value, the default, and a changed amount moves no word of a counter.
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
    /// Gives back what `budget` refills between the last refill and `now`, to nothing spent
    /// at most. A `now` at or behind the last refill gives nothing back and leaves the
    /// stamp: moving it back would pay the same stretch of time out twice at the next
    /// refill.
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

    /// Charges one request of `tokens` tokens at `now` where each amount of `budget` has
    /// room for what the request asks of it ([`Size::asks`], [`Lack::room`]); returns
    /// whether they had. With no room in one, the counter takes nothing. A charged request
    /// takes its whole ask, also where it asks more than a bucket holds: the refill pays
    /// what crosses the bucket.
    fn charge(&mut self, budget: &Budget, tokens: impl Size, now: u64) -> bool {
        self.refill(budget, now);
        let mut stands = self.spent.iter().zip(tokens.asks::<N>()).zip(&budget.0);
        let room = stands.all(|((spent, ask), amount)| amount.lack(*spent, ask).room());
        if room {
            self.take(tokens);
        }
        room
    }

    /// How long what the counter has spent of `budget` keeps one request of `tokens` tokens
    /// out: the longest wait of its amounts, none where each has room. The counter is read
    /// as it stands: the caller refilled it first ([`Self::refill`]). It says no wait
    /// exactly where [`Self::charge`] finds room.
    fn wait(&self, budget: &Budget, tokens: impl Size) -> Wait {
        let stands = self.spent.iter().zip(tokens.asks::<N>()).zip(&budget.0);
        let waits = stands.map(|((spent, asked), amount)| amount.lack(*spent, asked).wait());
        waits.reduce(Wait::max).unwrap_or(Wait::None)
    }

    /// Any split fits if each part can take the whole body. Until the
    /// first host count, a refusal says nothing about the request's size.
    fn wait_before_estimate(&self, budget: &Budget, tokens: f64) -> Option<Wait> {
        if N == EVERY {
            for part in INPUT_PARTS {
                let at = part as usize;
                if !budget.0[at].lack(self.spent[at], tokens).room() {
                    return None;
                }
            }
        }
        let wait = self.wait(budget, tokens);
        (wait == Wait::None || !budget.awaits()).then_some(wait)
    }

    /// The first amount of `budget`, in the order a refusal names them, that has no room
    /// for one request of `tokens` tokens. Asked of a counter that keeps the request out
    /// ([`Self::wait`], [`Self::charge`]): one of its amounts lacks then, and where those
    /// ahead of the last have room, it is the last. The counter is read as it stands.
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

    /// The amount that keeps one request of `tokens` tokens out ([`Self::lacks`]), `None`
    /// where each amount has room ([`Self::wait`]).
    fn kept_out_by(&self, budget: &Budget, tokens: impl Size) -> Option<LimitAmount> {
        (self.wait(budget, tokens) != Wait::None).then(|| self.lacks(budget, tokens))
    }

    /// Takes one request of `tokens` tokens with no test of room: the caller looked first
    /// ([`Self::wait`]).
    fn take(&mut self, tokens: impl Size) {
        for (spent, ask) in self.spent.iter_mut().zip(tokens.asks::<N>()) {
            *spent += ask;
        }
    }

    /// Whether nothing of `budget` is spent at `now`, after a refill.
    fn filled(&mut self, budget: &Budget, now: u64) -> bool {
        self.refill(budget, now);
        self.spent.iter().all(|spent| *spent <= 0.0)
    }

    /// Trues the counter up at `now` by what a request's good end states, less what it was
    /// charged ([`End::deltas`]), after a refill. A part below zero gives back, to nothing
    /// spent at most; one above what is left leaves the counter in debt, which the refill
    /// pays.
    ///
    /// A give-back is exact while that much stayed spent from the charge on. Where less
    /// stayed spent and the counter was charged again, it gives back what the refill had
    /// already paid: the overcharge at most.
    fn true_up(&mut self, budget: &Budget, end: impl End, now: u64) {
        self.refill(budget, now);
        // The requests stand first, and an end moves none of them.
        for (spent, delta) in self.spent.iter_mut().skip(1).zip(end.deltas()) {
            *spent = (*spent + delta).max(0.0);
        }
    }

    /// Whether `end` takes from a counter that holds nothing spent: a part of one of its
    /// amounts is above zero. A part at or below zero gives back, and a full budget takes
    /// nothing back.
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

/// The end of a request that no limit by kind charged: what it adds to the tokens of every kind
/// together, its answer's tokens and its prompt's true count, less the tokens charged. It tells
/// no kind.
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

/// What the requests judged under one lock were answered: how many the limit charged, how many
/// it refused, and how many it had no room for and let go on. The last two are counted by the
/// first amount with no room, the first `N` of [`AMOUNTS`]. Counted under that lock, so a
/// judged request writes no word of its own for its count.
///
/// The counts lie in written order, the pass count first: the one every charged request writes
/// then lies on the cache line of the lock it is counted under, in a shard and in the state of
/// a limit that states no kind ([`Shard`], [`State`]).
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

/// Counts one request in `counts` under `amount`, at its place among [`AMOUNTS`]. An amount
/// that the lock's counters do not keep counts nowhere.
fn count_by<const N: usize>(counts: &mut [u64; N], amount: LimitAmount) {
    if let Some(count) = counts.get_mut(amount as usize) {
        *count += 1;
    }
}

impl<const N: usize> Judged<N> {
    /// Adds what another lock of the same limit counted.
    fn add(&mut self, other: &Self) {
        self.passed += other.passed;
        for (sum, count) in self.refused.iter_mut().zip(other.refused) {
            *sum += count;
        }
        for (sum, count) in self.would_refuse.iter_mut().zip(other.would_refuse) {
            *sum += count;
        }
    }

    /// Counts one request by whether the limit had `room` for it. A request with no room is
    /// counted under the amount `lacks` names, which is asked for it alone, and that amount
    /// is returned: none for a request with room.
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

    fn refuse(&mut self, amount: LimitAmount, first: Option<LimitAmount>) -> LimitAmount {
        count_by(&mut self.refused, amount);
        first.map_or(amount, |first| first.min(amount))
    }

    /// Settles one request that a limit that enforces looked at, once every such limit of
    /// its admission has answered: `passed` is their answer so far ([`Passed`]), and the
    /// return is their answer with this limit's part. A request that goes on is charged in
    /// `counter` and counted as passed. One this limit keeps out, by `wait`, is counted as
    /// refused under the first amount of `budget` with no room, and the answer names that
    /// amount where it stands ahead of the one named so far. One that another limit alone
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
                Err(Some(self.refuse(amount, first)))
            }
            Err(first) => Err(first),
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

    /// A refusal may count under the lock but cannot charge the counter.
    fn inspect<R>(
        &self,
        budget: &Budget,
        ask: Ask<impl Size>,
        read: impl FnOnce(&Counter<N>, &mut Judged<N>) -> R,
    ) -> Option<R> {
        match self {
            Self::Admission(whole) => {
                let mut held = whole.lock();
                let (counter, judged, _) = &mut *held;
                counter.refill(budget, ask.now);
                Some(read(counter, judged))
            }
            Self::Tenants(tenants) if ask.tenant != 0 => tenants.inspect(budget, ask, read),
            Self::Tenants(_) => None,
        }
    }

    fn can_refuse_early(&self, budget: &Budget, ask: Ask) -> bool {
        self.inspect(budget, ask, |counter, _| {
            counter.wait_before_estimate(budget, ask.tokens)
        })
        .flatten()
        .is_some_and(|wait| wait != Wait::None)
    }

    /// Runs `turn` under every lock of these counters and returns its result: the one lock
    /// of a limit by admission, or each shard's of a table by tenant, taken in the shards'
    /// order and held together. Every judgment reads its limit's budget under one of them,
    /// so none reads in part what `turn` writes of it.
    ///
    /// A table's turn waits for each shard's judgment in flight. Under a limit that
    /// enforces, that judgment keeps the shard while the limits behind it answer. The turn
    /// holds the shards it has taken while it waits for the rest, and then for the write, a
    /// handful of stores. So a request on a shard taken early waits out the judgments in
    /// flight on the later ones, once a turn.
    fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        match self {
            Self::Admission(counter) => {
                let _held = counter.lock();
                turn()
            }
            Self::Tenants(tenants) => tenants.locked(turn),
        }
    }
}

/// A limit's counters in the slot its limit asks for. Slots compile their bodies apart
/// ([`Counters`]), so a limit runs its own slot's alone, behind the one test of which it holds.
#[derive(Debug)]
enum Slot {
    /// Of a limit that states no kind: the requests and the tokens, a slot of 32 bytes.
    Plain(Counters<PLAIN>),
    /// Of a limit that states a kind: each amount, a slot of 64 bytes.
    ByKind(Counters<EVERY>),
}

/// What a limit keeps across the documents that hold it at one place by one key and in one
/// slot: its counters, and the requests it passed for want of a tenant.
///
/// On cache lines of its own, as a [`Shard`] is: every request of an admission's bindings takes
/// the one lock of a limit by admission, and no write beside the state lands on that lock's
/// lines. A request such a limit charges writes the first line alone where it states no kind
/// (the lock's byte, the counter and the pass count, [`Judged`]); with the longer counter of a
/// limit that states a kind, two at most.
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

/// The budgets of the tenants that a limit names ([`Limit::naming`]), apart
/// from its counters: one for each set of amounts that the tenants state.
#[derive(Debug)]
struct Named {
    /// Each tenant's fingerprint with the place of its budget, at the first
    /// free slot from its low bits. Half are free at the least: one holds
    /// 0, the fingerprint of no tenant, and a place past every budget.
    slots: Box<[(u64, usize)]>,
    budgets: Box<[Budget]>,
}

impl Named {
    fn of(placed: &[(u64, usize)], budgets: Box<[Budget]>) -> Self {
        let mut slots = vec![(0, usize::MAX); (2 * placed.len()).next_power_of_two()];
        let last = slots.len() - 1;
        for &(tenant, place) in placed {
            let mut at = tenant as usize & last;
            while slots[at].0 != 0 && slots[at].0 != tenant {
                at = (at + 1) & last;
            }
            slots[at] = (tenant, place);
        }
        let slots = slots.into();
        Self { slots, budgets }
    }

    /// In line, so that no judgment runs a call: one or two slots for most.
    #[inline(always)]
    fn budget_of(&self, tenant: u64) -> Option<&Budget> {
        let last = self.slots.len() - 1;
        let mut at = tenant as usize;
        loop {
            let (held, place) = self.slots[at & last];
            if held == tenant {
                return self.budgets.get(place);
            }
            if held == 0 {
                return None;
            }
            at = at.wrapping_add(1);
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
    named: Option<Box<Named>>,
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
    /// Whether the host's share follows the count of hosts that decide alone
    /// ([`Self::following`]), so [`Self::turn`] restates the budget. `false` under a
    /// numeric share, and in a host that reads none.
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
            named: None,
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

    /// The limit with the budgets of `kinds` for a minute: the output's tokens, the
    /// uncached input's, the cached input's and the input's, the order of [`AMOUNTS`]
    /// behind the first two, in a host that holds `share` of them. A limit that states a
    /// kind counts tokens, and its counters keep each amount ([`Slot::ByKind`]); with no
    /// kind stated it is unchanged.
    ///
    /// Called where the limit is made, ahead of its first request: a limit that was charged
    /// keeps the counters it made.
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

    /// The limit with buckets that hold `seconds` of each amount's rate, from 1 to 60: the
    /// document's seconds of burst. A wave behind a quiet spell then passes that part of a
    /// minute's amount and no more, and the amount keeps its sum over time. At sixty the
    /// limit is unchanged.
    ///
    /// Called where the limit is made, behind [`Self::with_kinds`]: it sizes the buckets of
    /// the amounts the limit states by then.
    #[must_use]
    pub(crate) fn bursting(mut self, seconds: u32) -> Self {
        self.budget = self.budget.bursting(seconds);
        self.burst_s = seconds;
        self
    }

    /// The limit in a host whose share follows the count of hosts that decide alone under
    /// the spec (`share: auto`): its budget is its amounts over that count, which the
    /// engine states anew when the count moves ([`Self::turn`]). Until a first count the
    /// share reads as 0: the limit has room for no request, and keeps each one out for one
    /// second ([`Budget::awaiting`]).
    ///
    /// Called where the limit is made, behind [`Self::bursting`]. A limit under a numeric
    /// share never follows: its budget is never written again, and it pays nothing for the
    /// flag.
    #[must_use]
    pub(crate) fn following(mut self) -> Self {
        self.budget = self.budget.awaiting();
        self.follows = true;
        self
    }

    /// The limit with a budget of its own for each tenant of `named`, by
    /// fingerprint: the six amounts that judge it, in the order of
    /// [`AMOUNTS`]. Called behind [`Self::bursting`] and [`Self::following`],
    /// whose burst and count of hosts each budget takes.
    #[must_use]
    pub(crate) fn naming(
        mut self,
        named: impl IntoIterator<Item = (u64, [Option<u32>; EVERY])>,
        share: f64,
    ) -> Self {
        let (mut placed, mut budgets) = (Vec::new(), Vec::new());
        let mut stated = FxHashMap::default();
        for (tenant, amounts) in named {
            let place = *stated.entry(amounts).or_insert_with(|| {
                let budget = Budget::of(amounts, share).bursting(self.burst_s);
                let awaits = self.follows;
                budgets.push(if awaits { budget.awaiting() } else { budget });
                budgets.len() - 1
            });
            placed.push((tenant, place));
        }
        if !placed.is_empty() {
            self.named = Some(Box::new(Named::of(&placed, budgets.into())));
            let states = self.states();
            self.by_kind |= states[PLAIN..].contains(&true);
            self.counts_tokens |= states[1..].contains(&true);
        }
        self
    }

    #[inline(always)]
    fn budget_of(&self, tenant: u64) -> &Budget {
        let Some(named) = &self.named else {
            return &self.budget;
        };
        cold_path();
        named.budget_of(tenant).unwrap_or(&self.budget)
    }

    /// Which amounts the limit or a tenant it names states.
    fn states(&self) -> [bool; AMOUNTS.len()] {
        let named = self.named.iter().flat_map(|named| &named.budgets);
        named.fold(self.budget.states(), |states, budget| {
            let named = budget.states();
            array::from_fn(|at| states[at] || named[at])
        })
    }

    pub(crate) const fn follows(&self) -> bool {
        self.follows
    }

    /// States the budget of a limit that follows the count of hosts anew, at `now`, the
    /// engine's clock in microseconds: its amounts in a host that is one of `hosts` that
    /// decide alone, each over that count itself ([`Budget::among`]), each bucket at the
    /// limit's seconds of burst. Any other limit is left as it is.
    ///
    /// The counters are settled first, by the budget that stood ([`Self::settle`]): its
    /// amounts pay the time a counter idled ahead of the turn, and the new ones the time
    /// behind it. So a larger part opens room at once, and under a smaller one a counter
    /// over its new bucket refuses until the refill has paid.
    ///
    /// The write lands behind `now`, by the settle's pass and the wait for locks, and the
    /// new amounts pay a counter that stretch too. Where a counter judges a request ahead
    /// of the write, the standing amounts pay up to that request's instant, and the new
    /// ones from there. The numbers are written under every lock of the limit's counters
    /// ([`Counters::locked`]), which a limit with none yet makes here.
    ///
    /// The engine calls it under its document's lock of the turns (`Admitted::turn`), at
    /// its upkeep and where it puts a document in force, behind that document's take-over
    /// of the standing counters ([`Self::succeed`]). No request calls it: one call at a
    /// time.
    pub(crate) fn turn(&self, hosts: u32, now: u64) {
        if !self.follows {
            return;
        }
        self.settle(now);
        let next = self.budget.among(hosts, self.burst_s);
        let named = self.named.iter().flat_map(|named| &named.budgets);
        let named = named.map(|budget| (budget, budget.among(hosts, self.burst_s)));
        let named: Vec<_> = named.collect();
        self.locked(|| {
            self.budget.put(&next);
            for (budget, next) in &named {
                budget.put(next);
            }
        });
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

    pub(crate) const fn enforces(&self) -> bool {
        self.enforces
    }

    pub(crate) const fn by(&self) -> RateLimitBy {
        self.by
    }

    /// Whether the limit states an amount of tokens, of every kind
    /// together or of one kind: it then charges each request's size, which
    /// its host counts for it, and reads each request's end.
    pub(crate) const fn counts_tokens(&self) -> bool {
        self.counts_tokens
    }

    pub(crate) const fn counts_by_kind(&self) -> bool {
        self.by_kind
    }

    /// Whether the limit states the budget of a part of the input, the uncached or the
    /// cached: a decision that estimates the cached part of a body charges such a limit by
    /// the estimate ([`judge_estimated`]). One of the output or the whole input alone reads
    /// no part of a body.
    pub(crate) fn takes_estimate(&self) -> bool {
        let states = self.states();
        INPUT_PARTS.into_iter().any(|part| states[part as usize])
    }

    /// The limit's state: its own, made here, where it took over none.
    fn state(&self) -> &Arc<State> {
        self.state
            .get_or_init(|| Arc::new(State::new(self.by, self.by_kind)))
    }

    /// Takes over what `standing` has counted, the limit at this one's place under the
    /// document before, where both count by the same key and in the same slot: its counters
    /// and its counts. The two then share that state, so a request decided under either
    /// document is charged in one counter. A limit of another key keeps its own state, and
    /// starts full; so does one that states its first kind, or states its last no more: its
    /// counters keep other numbers than the standing one's ([`Slot`]).
    ///
    /// Called ahead of this limit's first charge: a limit that has been charged keeps the
    /// state it made. A counter is refilled where it is charged, by the amounts of the limit
    /// that charges it, so the engine settles `standing` ahead of the swap ([`Self::settle`]):
    /// `standing`'s amounts pay the time before the push, and this limit's the time behind it.
    pub(crate) fn succeed(&self, standing: &Self) {
        if self.by == standing.by && self.by_kind == standing.by_kind {
            // A limit that was charged already keeps its own: nothing to do.
            let _ = self.state.set(Arc::clone(standing.state()));
        }
    }

    /// Judges one request at `now`, the engine's clock in microseconds, and counts the
    /// answer: the request of the tenant whose fingerprint is `tenant`, zero where it
    /// states none, with `tokens` tokens of its body as its host states them. A request
    /// with room is charged; one without takes nothing, and `lacked` is told the first
    /// amount that had no room, in the order a refusal names them. It is told with the
    /// limit's lock free again, and of no other request: one with room pays nothing for it.
    ///
    /// Inlined at each judge ([`judge`], [`judge_marking`]): the judge that marks is a
    /// second caller, which would otherwise put it out of line for both.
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
                // A request with room leaves here, and gives the lock back with
                // no test for `lacked`.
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
                let budget = self.budget_of(tenant);
                let (answer, lacks) = tenants.charge(tenant, budget, tokens, now);
                // One test for a request that the table charged. Else the table
                // answers no room with its amount, and otherwise that it is past
                // its bound.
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

    /// Looks at the request `ask` states under the limit's lock, holds the lock while the
    /// limits of `rest` answer ([`enforced`]), and settles the request then
    /// ([`Judged::settle`]). `longest` takes this limit's wait where it is the longest so
    /// far. Returns the answer of this limit and those of `rest` ([`Passed`]): for a
    /// request that goes on, the marks (`W`) of the limits that charged it; for one that
    /// does not, the first amount with no room among them.
    ///
    /// A request that states no tenant passes a limit by tenant uncounted, and so does a
    /// new tenant past the table's bound. Each is counted so where the request goes on
    /// only: a limit passes no request that another refuses. Such a limit charged nothing,
    /// and the marks say so.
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

    /// [`Self::enforce`] in the counters of a limit that states a kind, out of line, as its
    /// true-up is ([`Self::true_up_kinds`]): the judge of a limit that states none stays
    /// small.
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
                let rest = |longest: &mut Wait| enforced::<W, S>(rest, ask, longest);
                let budget = self.budget_of(ask.tenant);
                let (passed, past_bound) = tenants.enforce::<W, S>(budget, ask, longest, rest);
                if past_bound {
                    self.latch(PAST_BOUND);
                }
                passed.map(|rest| rest.behind(!past_bound))
            }
        }
    }

    /// Trues up the counter of a request that the limit charged, at `now` and by what `end`
    /// states ([`Counter::true_up`]): the one counter of a limit by admission, and under a
    /// limit by tenant the counter of `tenant`. A limit that states a kind counts the end's
    /// tokens by kind there too ([`tell`]). It moves no count of the limit's answers: a
    /// request is counted once, at its first decision.
    ///
    /// `again` says a word made again. A limit by admission holds one counter, which no
    /// request passes uncounted: it settles such a word both ways. A table by tenant gives
    /// it nothing back in a shard that has passed a tenant uncounted
    /// ([`Tenants::true_up`]).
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
                // The slot of a limit that states no kind keeps no tokens by
                // kind: the end of a list that holds a limit by kind hands it
                // the kinds too, and it writes none.
                if N == EVERY {
                    tell(told, end);
                }
                counter.true_up(&self.budget, end, now);
            }
            Counters::Tenants(tenants) if tenant != 0 => {
                tenants.true_up(tenant, self.budget_of(tenant), end, now, again);
            }
            Counters::Tenants(_) => {}
        }
    }

    /// Looks at the request `ask` states, which a limit of its admission refused, in a
    /// limit that does not enforce: it is counted as one the limit would refuse, under the
    /// first amount with no room, where the limit has none, and as nothing where it has.
    /// The request takes nothing. One that states no tenant is nothing to a limit by tenant
    /// here: no limit passed it.
    ///
    /// Inlined at each judge, as [`Self::charge`] is.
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
        let budget = self.budget_of(ask.tenant);
        counters.inspect(budget, ask, |counter, judged| {
            if let Some(amount) = counter.kept_out_by(budget, ask.tokens) {
                count_by(&mut judged.would_refuse, amount);
            }
        });
    }

    fn can_refuse_early(&self, ask: Ask) -> bool {
        let budget = || self.budget_of(ask.tenant);
        self.enforces
            && match &self.state().counters {
                Slot::Plain(counters) => counters.can_refuse_early(budget(), ask),
                Slot::ByKind(counters) => counters.can_refuse_early(budget(), ask),
            }
    }

    // Modes can change across documents that share counters. Take locks in
    // list order and count on return, once no limit needs the estimate.
    fn refuse_ahead(limits: &[Self], ask: Ask, longest: Wait) -> Option<NoRoom> {
        let Some((limit, rest)) = limits.split_first() else {
            return (longest != Wait::None).then(|| NoRoom {
                retry_after_secs: longest.hint(),
                amount: None,
            });
        };
        match &limit.state().counters {
            Slot::Plain(counters) => limit.refuse_ahead_in(counters, ask, longest, rest),
            Slot::ByKind(counters) => limit.refuse_ahead_in(counters, ask, longest, rest),
        }
    }

    fn refuse_ahead_in<const N: usize>(
        &self,
        counters: &Counters<N>,
        ask: Ask,
        mut longest: Wait,
        rest: &[Self],
    ) -> Option<NoRoom> {
        let budget = self.budget_of(ask.tenant);
        let check = |counter: &Counter<N>, judged: &mut Judged<N>| {
            let wait = counter.wait_before_estimate(budget, ask.tokens)?;
            if self.enforces {
                longest = longest.max(wait);
            }
            let mut refusal = Self::refuse_ahead(rest, ask, longest)?;
            if wait != Wait::None {
                let amount = counter.lacks(budget, ask.tokens);
                if self.enforces {
                    refusal.amount = Some(judged.refuse(amount, refusal.amount));
                } else {
                    count_by(&mut judged.would_refuse, amount);
                }
            }
            Some(refusal)
        };
        match counters.inspect(budget, ask, check) {
            Some(refusal) => refusal,
            None if ask.tenant == 0 => Self::refuse_ahead(rest, ask, longest),
            // A sweep can free a slot as soon as inspect releases the shard.
            None => None,
        }
    }

    /// Latches `cause`, by a read alone where it is latched already: a limit that passes
    /// many requests uncounted writes once.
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
        let budget = |tenant| self.budget_of(tenant);
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(Counters::Tenants(tenants))) => tenants.sweep(budget, now),
            Some(Slot::ByKind(Counters::Tenants(tenants))) => tenants.sweep(budget, now),
            Some(Slot::Plain(Counters::Admission(_)) | Slot::ByKind(Counters::Admission(_)))
            | None => {}
        }
    }

    /// Settles the limit's counters at `now`, the engine's clock in microseconds: each is
    /// paid the time since its last refill by this limit's own amounts. A limit by tenant
    /// drops the counters that have filled again, as its upkeep's pass does
    /// ([`Self::sweep`]). A limit that was never charged has nothing to settle.
    ///
    /// The engine calls it on a standing document's limit where the next document is
    /// applied, ahead of the swap ([`Self::succeed`]). A request still charged under this
    /// limit behind the call is paid by these amounts. A counter that nobody charges
    /// between the call and the swap is paid that stretch by the next amounts: the length
    /// of the engine's own pass over its limits, at the most.
    pub(crate) fn settle(&self, now: u64) {
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(counters)) => self.settle_in(counters, now),
            Some(Slot::ByKind(counters)) => self.settle_in(counters, now),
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

    /// Warns once for each cause for which the limit has passed a request uncounted under
    /// this document ([`Self::unsaid`]). Each names the admission and the limit's place in
    /// its list, `rate_limit`. The upkeep's pass says it, within the second, and no request
    /// does.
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

    /// The same budget settles both live counters and an incoming copy.
    fn settle_in<const N: usize>(&self, counters: &Counters<N>, now: u64) {
        match counters {
            Counters::Admission(counter) => counter.lock().0.refill(&self.budget, now),
            Counters::Tenants(tenants) => tenants.sweep(|tenant| self.budget_of(tenant), now),
        }
    }

    /// What the limit has counted, and the counters it holds now
    /// ([`Counts`]): a limit by admission holds one. A limit that states a
    /// kind reads the tokens its ends told too. A read makes no state: a
    /// limit that was never charged reads its zeros.
    pub(crate) fn read(&self) -> Counts {
        let mut counts = Counts {
            states: self.states(),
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
            Counters::Tenants(tenants) => tenants.totals(),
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
    /// The requests the limit refused, by the first amount that had no room, in the order
    /// of [`AMOUNTS`]: together, its `refused`.
    pub(crate) refused: [u64; AMOUNTS.len()],
    /// The requests the limit would refuse, in the same order: together, its
    /// `would-refuse`.
    pub(crate) would_refuse: [u64; AMOUNTS.len()],
    /// Which of those amounts the limit states: a series shows a row for
    /// each of them, and for one that holds a count ([`Self::by_amount`]).
    pub(crate) states: [bool; AMOUNTS.len()],
    /// The counters the limit holds now.
    pub(crate) counters: usize,
    /// The tokens of charged requests as their good ends told them, in the order of
    /// [`KINDS`]. `None` under a limit that states no kind: its series show no such row.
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

/// Judges one request in every limit of its admission, `limits`, at `now`, the engine's clock
/// in microseconds: the request of the tenant whose fingerprint is `tenant`, zero where it
/// states none, with `tokens` prompt tokens. Returns its refusal where a limit that enforces
/// has no room for it ([`NoRoom`]): the retry hint and the first amount with no room. `None`
/// for a request that goes on.
///
/// The limits that enforce answer first, and together ([`enforced`]). A request that none
/// refuses is charged in each of them, and then in each other limit that has room
/// ([`Limit::charge`]): those judge alone, each under its own lock.
///
/// A request that goes on may find no room in a limit that does not enforce: `lacked` is told
/// the first amount with no room there, once for each such limit. A request that a limit
/// refuses tells nothing: its refusal names its amount.
///
/// `enforces` is the list's flag: whether a limit of it enforces ([`Limit::enforces`]), as the
/// engine keeps it beside the list. Where it says that none does, the walk of the limits that
/// enforce is skipped, and the request is charged limit by limit.
///
/// It keeps no word of the limits that charged the request: the judge of a document that states
/// no limit of tokens, and of an admission that states none under a document that states one
/// ([`judge_marking`] is the other's).
///
/// Always in line: with its two callers a build left it out of line, which cost each charge
/// under a document that states no limit of tokens a call.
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

/// [`judge`] under a document that states a limit of tokens, in a body of its own: [`judge`]
/// keeps no word. For a request that goes on it returns the limits that charged it, a bit a
/// limit by its place in the list: what the word of its charge is made of ([`Charged::first`]).
/// `lacked` is told as [`judge`] tells it.
///
/// Always in line: with the estimate's step as a second caller a build left it out of line,
/// which cost each charge under a limit that states no part of the input a call.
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

/// [`judge_marking`] for a request of whose body the engine estimates a cached part: `held` is
/// the body and that part, as the word of the charge keeps it ([`Held`]). Each limit is asked
/// the part of its cached budget and the rest of the body of its uncached one ([`Parted`]), and
/// every other amount as [`judge_marking`] asks it. It is the request's one charge. `lacked` is
/// told as [`judge`] tells it.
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

/// The one body of the judges that mark ([`judge_marking`], [`judge_estimated`]), compiled once
/// for each form of a request's size ([`Size`]) and in line at each: a request with no estimate
/// runs a body without the split.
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

/// Refuse early only if each input part can fit the whole body, so no split
/// can change the amount, the wait or any limit's count. Otherwise leave
/// the request to [`judge_estimated`], the only step that can charge it.
pub(crate) fn look_ahead(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<NoRoom> {
    let ask = Ask {
        tenant,
        tokens: f64::from(tokens),
        now,
    };
    // Only a possible refusal needs several locks or a count-only counter.
    if limits.len() > 1 && !limits.iter().any(|limit| limit.can_refuse_early(ask)) {
        return None;
    }
    Limit::refuse_ahead(limits, ask, Wait::None)
}

/// Asks each limit of `limits` that enforces, in the list's order, whether it has room for the
/// request `ask` states. Returns their answer ([`Passed`]): for a request that goes on the word
/// of those limits that charged it, and for one that a limit keeps out the first amount with no
/// room. `longest` is the longest wait of the limits that answered so far.
///
/// Each limit looks under its lock and holds it while the limits behind it answer
/// ([`Limit::enforce`]). So one request's locks are taken in the list's order and held
/// together, its answer is one, and each limit settles it under the lock it looked under. A
/// list holds four limits at the most, so four calls stand on one another at the deepest.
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

/// What a judge keeps of the limits that charged a request it passes: a word of them, a bit a
/// limit by its place in its admission's list, or nothing. The limits that enforce answer in a
/// body compiled once for each ([`enforced`]). Under a document that states no limit of tokens
/// the judge keeps nothing (`()`), and holds no instruction of a word.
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
