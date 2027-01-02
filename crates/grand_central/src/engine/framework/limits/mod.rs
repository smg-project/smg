//! Counters of an admission's rate limits: token buckets per admission or per tenant that refill
//! the whole budget in a minute.

#[cfg(feature = "controller")]
use std::sync::atomic::{
    AtomicBool,
    Ordering::{Acquire, Release},
};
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
#[cfg(doc)]
use tenants::Shard;
use tenants::Tenants;

pub(crate) const TENANTS: usize = 65_536;

const MINUTE_MICROS: f64 = 60_000_000.0;

/// Slack on each number a budget among hosts derives, so a counter has room at the exact instant
/// its refill ends despite float rounding.
pub(super) const SLACK: f64 = 1.0 + 4096.0 * f64::EPSILON;

pub(crate) const RESULTS: [&str; 5] = [
    "passed",
    "refused",
    "would-refuse",
    "no-tenant",
    "past-bound",
];

pub(crate) const AMOUNTS: [LimitAmount; 6] = [
    LimitAmount::Requests,
    LimitAmount::Tokens,
    LimitAmount::OutputTokens,
    LimitAmount::UncachedTokens,
    LimitAmount::CachedTokens,
    LimitAmount::InputTokens,
];

const INPUT_PARTS: [LimitAmount; 2] = [LimitAmount::UncachedTokens, LimitAmount::CachedTokens];

/// A ticket's record has no cached part, so its turn never refunds a cached budget.
pub(super) const REFUNDABLE: [LimitAmount; 3] = [
    LimitAmount::Tokens,
    LimitAmount::UncachedTokens,
    LimitAmount::InputTokens,
];

const PLAIN: usize = 2;

const EVERY: usize = AMOUNTS.len();

pub(crate) const KINDS: [&str; 3] = ["uncached", "cached", "output"];

trait Size: Copy {
    fn asks<const N: usize>(self) -> [f64; N];
}

impl Size for f64 {
    #[inline(always)]
    fn asks<const N: usize>(self) -> [f64; N] {
        let every = [1.0, self, 0.0, self, 0.0, self];
        array::from_fn(|at| every[at])
    }
}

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

const NO_TENANT: u8 = 1;

const PAST_BOUND: u8 = 2;

/// What a limit answered one request, at the place of its word among [`RESULTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    Passed = 0,
    Refused = 1,
    WouldRefuse = 2,
    NoTenant = 3,
    PastBound = 4,
}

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

#[derive(Debug)]
struct Amount {
    whole: Moved,
    bucket: Moved,
    a_micro: Moved,
    stated: f64,
}

impl Amount {
    fn at(stated: f64, moved: [f64; 3]) -> Self {
        let [whole, bucket, a_micro] = moved.map(Moved::new);
        Self {
            whole,
            bucket,
            a_micro,
            stated,
        }
    }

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

#[derive(Debug)]
struct Budget([Amount; AMOUNTS.len()]);

impl Budget {
    fn of(amounts: [Option<u32>; AMOUNTS.len()], share: f64) -> Self {
        Self(amounts.map(|stated| {
            let whole = stated.map_or(f64::INFINITY, |stated| f64::from(stated) * share);
            let stated = stated.map_or(f64::INFINITY, f64::from);
            Amount::at(stated, [whole, whole, whole / MINUTE_MICROS])
        }))
    }

    fn among(&self, hosts: f64, seconds: u32) -> Self {
        let hosts = if hosts > 1.0 { hosts } else { 1.0 / hosts };
        let seconds = f64::from(seconds);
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

    /// Until a first host count the share reads as 0: a stated amount's bucket is NaN, so no
    /// request has room and a counter is never full.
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

    /// The caller holds every lock under which a judgment reads these numbers (Limit::turn).
    fn put(&self, next: &Self) {
        for (amount, next) in self.0.iter().zip(&next.0) {
            amount.whole.set(next.whole.get());
            amount.bucket.set(next.bucket.get());
            amount.a_micro.set(next.a_micro.get());
        }
    }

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

    fn awaits(&self) -> bool {
        self.0.iter().any(|amount| amount.bucket.get().is_nan())
    }

    fn states(&self) -> [bool; AMOUNTS.len()] {
        self.0.each_ref().map(|amount| amount.stated.is_finite())
    }
}

const DIRTY: u64 = (cfg!(feature = "controller") as u64) << 63;
const TIME: u64 = !DIRTY;

#[cfg(feature = "controller")]
#[derive(Debug)]
struct Superseded(AtomicBool);

#[cfg(not(feature = "controller"))]
#[derive(Debug)]
struct Superseded;

impl Superseded {
    const fn new() -> Self {
        #[cfg(feature = "controller")]
        {
            Self(AtomicBool::new(false))
        }
        #[cfg(not(feature = "controller"))]
        {
            Self
        }
    }
}

#[cfg(feature = "controller")]
#[inline(always)]
fn mark_superseded(superseded: &Superseded) {
    superseded.0.store(true, Release);
}

#[cfg(not(feature = "controller"))]
#[inline(always)]
const fn mark_superseded(_: &Superseded) {}

#[cfg(feature = "controller")]
#[inline(always)]
fn is_superseded(superseded: &Superseded) -> bool {
    superseded.0.load(Acquire)
}

#[cfg(not(feature = "controller"))]
#[inline(always)]
const fn is_superseded(_: &Superseded) -> bool {
    false
}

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
    /// A `now` at or behind the last refill leaves the stamp: moving it back would pay the same
    /// stretch out twice at the next refill.
    fn refill(&mut self, budget: &Budget, now: u64) -> bool {
        #[cfg(feature = "controller")]
        let now = now.min(TIME);
        let since = now.saturating_sub(self.refilled_at & TIME);
        if since == 0 {
            return false;
        }
        let since = since as f64;
        for (spent, amount) in self.spent.iter_mut().zip(&budget.0) {
            *spent = (*spent - since * amount.a_micro.get()).max(0.0);
        }
        self.refilled_at = (self.refilled_at & DIRTY) | now;
        true
    }

    fn charge(&mut self, budget: &Budget, tokens: impl Size, now: u64) -> bool {
        self.refill(budget, now);
        let mut stands = self.spent.iter().zip(tokens.asks::<N>()).zip(&budget.0);
        let room = stands.all(|((spent, ask), amount)| amount.lack(*spent, ask).room());
        if room {
            self.take(tokens);
        }
        room
    }

    /// The counter is read as it stands: the caller refilled it first (Self::refill).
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

    fn kept_out_by(&self, budget: &Budget, tokens: impl Size) -> Option<LimitAmount> {
        (self.wait(budget, tokens) != Wait::None).then(|| self.lacks(budget, tokens))
    }

    fn take(&mut self, tokens: impl Size) {
        for (spent, ask) in self.spent.iter_mut().zip(tokens.asks::<N>()) {
            *spent += ask;
        }
    }

    fn filled(&mut self, budget: &Budget, now: u64) -> bool {
        self.refill(budget, now);
        self.spent.iter().all(|spent| *spent <= 0.0)
    }

    fn true_up(&mut self, budget: &Budget, end: impl End, now: u64) {
        self.refill(budget, now);
        // The requests stand first, and an end moves none of them.
        for (spent, delta) in self.spent.iter_mut().skip(1).zip(end.deltas()) {
            *spent = (*spent + delta).max(0.0);
        }
    }

    fn taken_from_by(end: impl End) -> bool {
        let parts = end.deltas();
        let kept = N.saturating_sub(1);
        parts.iter().take(kept).any(|part| *part > 0.0)
    }
}

trait End: Copy {
    fn deltas(self) -> [f64; EVERY - 1];

    fn kinds(self) -> [u64; KINDS.len()];
}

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

#[derive(Clone, Copy, Debug)]
struct Ended {
    deltas: [f64; EVERY - 1],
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

/// Counts lie in written order, pass count first, so in a [`Shard`], and in a [`State`] of a limit
/// that states no kind, it lies on the cache line of the lock it is counted under.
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

fn count_by<const N: usize>(counts: &mut [u64; N], amount: LimitAmount) {
    if let Some(count) = counts.get_mut(amount as usize) {
        *count += 1;
    }
}

impl<const N: usize> Judged<N> {
    fn add(&mut self, other: &Self) {
        self.passed += other.passed;
        self.add_refusals(other);
    }

    fn add_refusals(&mut self, other: &Self) {
        for (sum, count) in self.refused.iter_mut().zip(other.refused) {
            *sum += count;
        }
        for (sum, count) in self.would_refuse.iter_mut().zip(other.would_refuse) {
            *sum += count;
        }
    }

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

type Told = [u64; KINDS.len()];

#[inline]
fn tell(told: &mut Told, end: impl End) {
    for (sum, part) in told.iter_mut().zip(end.kinds()) {
        *sum += part;
    }
}

type Whole<const N: usize> = (Counter<N>, Judged<N>, Told);

#[derive(Debug)]
enum Counters<const N: usize> {
    Admission(Mutex<Whole<N>>),
    Tenants(Box<Tenants<N>>),
}

impl<const N: usize> Counters<N> {
    fn new(by: RateLimitBy) -> Self {
        match by {
            RateLimitBy::Tenant => Self::Tenants(Box::default()),
            RateLimitBy::Admission => Self::Admission(Mutex::default()),
        }
    }

    fn inspect<R>(
        &self,
        (budget, default): (&Budget, &Budget),
        ask: Ask<impl Size>,
        superseded: &Superseded,
        read: impl FnOnce(&Budget, &Counter<N>, &mut Judged<N>, u8) -> R,
    ) -> R {
        match self {
            Self::Admission(whole) => {
                let mut held = whole.lock();
                let (counter, judged, _) = &mut *held;
                counter.refill(budget, ask.now);
                read(budget, counter, judged, 0)
            }
            Self::Tenants(tenants) => tenants.inspect((budget, default), ask, superseded, read),
        }
    }

    fn can_refuse_early(
        &self,
        budgets: (&Budget, &Budget),
        ask: Ask,
        superseded: &Superseded,
    ) -> bool {
        self.inspect(budgets, ask, superseded, |budget, counter, _, _| {
            counter.wait_before_estimate(budget, ask.tokens)
        })
        .is_some_and(|wait| wait != Wait::None)
    }

    /// A table's turn holds the shards it has taken while it waits for each later shard's judgment
    /// in flight, which under an enforcing limit keeps that shard while the limits behind answer.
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

#[derive(Debug)]
enum Slot {
    Plain(Counters<PLAIN>),
    ByKind(Counters<EVERY>),
}

#[derive(Debug)]
#[repr(align(128))]
struct State {
    counters: Slot,
}

impl State {
    fn new(by: RateLimitBy, by_kind: bool) -> Self {
        let counters = if by_kind {
            Slot::ByKind(Counters::new(by))
        } else {
            Slot::Plain(Counters::new(by))
        };
        Self { counters }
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
    #[cfg(feature = "controller")]
    digest: OnceLock<String>,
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
        Self {
            slots,
            budgets,
            #[cfg(feature = "controller")]
            digest: OnceLock::new(),
        }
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
    counts_tokens: bool,
    by_kind: bool,
    enforces: bool,
    burst_s: u32,
    follows: bool,
    state: OnceLock<Arc<State>>,
    /// The first spec from which this limit has carried each refundable budget without a break;
    /// `u64::MAX` for a budget that it does not state.
    carried_since: [AtomicU64; REFUNDABLE.len()],
    latched: AtomicU8,
    said: AtomicU8,
    superseded: Superseded,
}

impl Limit {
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
            carried_since: array::from_fn(|_| AtomicU64::new(u64::MAX)),
            latched: AtomicU8::new(0),
            said: AtomicU8::new(0),
            superseded: Superseded::new(),
        }
    }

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

    /// Called where the limit is made, behind Self::with_kinds: it sizes the buckets of the amounts
    /// the limit states by then.
    #[must_use]
    pub(crate) fn bursting(mut self, seconds: u32) -> Self {
        self.budget = self.budget.bursting(seconds);
        self.burst_s = seconds;
        self
    }

    /// Called where the limit is made, behind Self::bursting.
    #[must_use]
    pub(crate) fn following(mut self) -> Self {
        self.budget = self.budget.awaiting();
        self.follows = true;
        self
    }

    /// The limit with a budget of its own for each tenant of `named`, by fingerprint: the six
    /// amounts that judge it (the entry's where it states one, the limit's where it states none),
    /// in the order of [`AMOUNTS`]. Called behind [`Self::bursting`] and [`Self::following`],
    /// whose burst and count of hosts each budget takes. An entry states only amounts that the
    /// limit states, since counter width and token settlement follow the limit.
    #[must_use]
    pub(crate) fn naming(
        mut self,
        named: impl IntoIterator<Item = (u64, [Option<u32>; EVERY])>,
        share: f64,
    ) -> Self {
        let (mut placed, mut budgets) = (Vec::new(), Vec::new());
        let mut stated = FxHashMap::default();
        for (tenant, amounts) in named {
            debug_assert!(
                amounts
                    .iter()
                    .zip(self.budget.states())
                    .all(|(amount, states)| amount.is_some() == states),
                "a named tenant's budget states each amount its limit states, and no other",
            );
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

    pub(crate) const fn follows(&self) -> bool {
        self.follows
    }

    /// Called under the document's lock of the turns, never by a request: one call at a time.
    /// Counters are settled by the standing budget first.
    pub(crate) fn turn(&self, hosts: impl Into<f64>, now: u64) {
        let hosts = hosts.into();
        if !self.follows || !hosts.is_finite() || hosts <= 0.0 {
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

    fn locked<R>(&self, turn: impl FnOnce() -> R) -> R {
        match &self.state().counters {
            Slot::Plain(counters) => counters.locked(turn),
            Slot::ByKind(counters) => counters.locked(turn),
        }
    }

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

    pub(crate) const fn counts_tokens(&self) -> bool {
        self.counts_tokens
    }

    pub(crate) const fn counts_by_kind(&self) -> bool {
        self.by_kind
    }

    pub(crate) fn takes_estimate(&self) -> bool {
        let states = self.budget.states();
        INPUT_PARTS.into_iter().any(|part| states[part as usize])
    }

    fn state(&self) -> &Arc<State> {
        self.state
            .get_or_init(|| Arc::new(State::new(self.by, self.by_kind)))
    }

    /// Call as spec `number` takes this limit; [`Self::succeed`] then keeps the older stamps.
    pub(crate) fn held_under(&self, number: u64) {
        let states = self.budget.states();
        for (stamp, amount) in self.carried_since.iter().zip(REFUNDABLE) {
            if states[amount as usize] {
                stamp.store(number, Relaxed);
            }
        }
    }

    pub(crate) fn carried_since(&self) -> [u64; REFUNDABLE.len()] {
        self.carried_since
            .each_ref()
            .map(|stamp| stamp.load(Relaxed))
    }

    /// Call ahead of this limit's first charge; the engine settles `standing` ahead of the swap so
    /// its amounts pay the time before the push.
    pub(crate) fn succeed(&self, standing: &Self) {
        if self.by == standing.by
            && self.by_kind == standing.by_kind
            && self.state.set(Arc::clone(standing.state())).is_ok()
        {
            mark_superseded(&standing.superseded);
            let states = self.budget.states();
            let stamps = self.carried_since.iter().zip(standing.carried_since());
            for ((stamp, since), amount) in stamps.zip(REFUNDABLE) {
                if states[amount as usize] && since != u64::MAX {
                    stamp.store(since, Relaxed);
                }
            }
        }
    }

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

    #[inline(always)]
    fn charge_sized(
        &self,
        tenant: u64,
        tokens: impl Size,
        now: u64,
        lacked: impl FnOnce(LimitAmount),
    ) -> Answer {
        match &self.state().counters {
            Slot::Plain(counters) => self.charge_in(counters, tenant, tokens, now, lacked),
            Slot::ByKind(counters) => self.charge_in(counters, tenant, tokens, now, lacked),
        }
    }

    #[inline(always)]
    fn charge_in<const N: usize>(
        &self,
        counters: &Counters<N>,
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
                let Some(amount) = lacks else {
                    return Answer::Passed;
                };
                drop(held);
                lacked(amount);
                Answer::WouldRefuse
            }
            Counters::Tenants(tenants) => {
                let budgets = (self.budget_of(tenant), &self.budget);
                let (answer, lacks, cause) =
                    tenants.charge(tenant, budgets, tokens, now, &self.superseded);
                if answer != Answer::Passed {
                    self.latch(cause);
                    if let Some(amount) = lacks {
                        lacked(amount);
                    }
                }
                answer
            }
        }
    }

    fn enforce<W: Marks, S: Size>(
        &self,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        match &self.state().counters {
            Slot::Plain(counters) => self.enforce_in(counters, ask, longest, rest),
            Slot::ByKind(counters) => self.enforce_kinds(counters, ask, longest, rest),
        }
    }

    #[inline(never)]
    fn enforce_kinds<W: Marks, S: Size>(
        &self,
        counters: &Counters<EVERY>,
        ask: Ask<S>,
        longest: &mut Wait,
        rest: &[Self],
    ) -> Passed<W> {
        self.enforce_in(counters, ask, longest, rest)
    }

    fn enforce_in<W: Marks, S: Size, const N: usize>(
        &self,
        counters: &Counters<N>,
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
            Counters::Tenants(tenants) => {
                let rest = |longest: &mut Wait| enforced::<W, S>(rest, ask, longest);
                let budgets = (self.budget_of(ask.tenant), &self.budget);
                let (passed, cause) =
                    tenants.enforce::<W, S>(budgets, ask, longest, &self.superseded, rest);
                if cause != 0 {
                    self.latch(cause);
                }
                passed.map(|rest| rest.behind_slot(usize::from(cause == PAST_BOUND)))
            }
        }
    }

    fn true_up(&self, tenant: u64, end: impl End, now: u64, again: bool) {
        match &self.state().counters {
            Slot::Plain(counters) => self.true_up_in(counters, tenant, end, now, again),
            Slot::ByKind(counters) => self.true_up_kinds(counters, tenant, end, now, again),
        }
    }

    #[cold]
    fn true_up_overflow(&self, end: impl End, now: u64) {
        match &self.state().counters {
            Slot::Plain(Counters::Tenants(t)) => t.true_up_fallback(1, &self.budget, end, now),
            Slot::ByKind(Counters::Tenants(t)) => t.true_up_fallback(1, &self.budget, end, now),
            _ => {}
        }
    }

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
                if N == EVERY {
                    tell(told, end);
                }
                counter.true_up(&self.budget, end, now);
            }
            Counters::Tenants(tenants) if tenant != 0 => {
                let budgets = (self.budget_of(tenant), &self.budget);
                tenants.true_up(tenant, budgets, end, now, again);
            }
            Counters::Tenants(tenants) => tenants.true_up_fallback(0, &self.budget, end, now),
        }
    }

    #[inline(always)]
    fn look<S: Size>(&self, ask: Ask<S>) {
        match &self.state().counters {
            Slot::Plain(counters) => self.look_in(counters, ask),
            Slot::ByKind(counters) => self.look_in(counters, ask),
        }
    }

    #[inline(always)]
    fn look_in<S: Size, const N: usize>(&self, counters: &Counters<N>, ask: Ask<S>) {
        let budgets = (self.budget_of(ask.tenant), &self.budget);
        counters.inspect(
            budgets,
            ask,
            &self.superseded,
            |budget, counter, judged, cause| {
                if let Some(amount) = counter.kept_out_by(budget, ask.tokens) {
                    count_by(&mut judged.would_refuse, amount);
                    self.latch(cause);
                }
            },
        );
    }

    fn can_refuse_early(&self, ask: Ask) -> bool {
        let budget = || (self.budget_of(ask.tenant), &self.budget);
        self.enforces
            && match &self.state().counters {
                Slot::Plain(counters) => counters.can_refuse_early(budget(), ask, &self.superseded),
                Slot::ByKind(counters) => {
                    counters.can_refuse_early(budget(), ask, &self.superseded)
                }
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
        let budgets = (self.budget_of(ask.tenant), &self.budget);
        let check = |budget: &Budget, counter: &Counter<N>, judged: &mut Judged<N>, cause| {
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
                self.latch(cause);
            }
            Some(refusal)
        };
        counters.inspect(budgets, ask, &self.superseded, check)
    }

    #[cold]
    fn latch(&self, cause: u8) {
        if cause != 0 && self.latched.load(Relaxed) & cause == 0 {
            self.latched.fetch_or(cause, Relaxed);
        }
    }

    pub(crate) fn sweep(&self, now: u64) {
        let budget = |tenant| self.budget_of(tenant);
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(Counters::Tenants(tenants))) => {
                tenants.sweep(budget, now, &self.superseded);
            }
            Some(Slot::ByKind(Counters::Tenants(tenants))) => {
                tenants.sweep(budget, now, &self.superseded);
            }
            Some(Slot::Plain(Counters::Admission(_)) | Slot::ByKind(Counters::Admission(_)))
            | None => {}
        }
    }

    pub(crate) fn settle(&self, now: u64) {
        match self.state.get().map(|state| &state.counters) {
            Some(Slot::Plain(counters)) => self.settle_in(counters, now),
            Some(Slot::ByKind(counters)) => self.settle_in(counters, now),
            None => {}
        }
    }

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

    pub(crate) fn say(&self, admission: &str, limit: usize) {
        self.unsaid(|cause| match cause {
            Answer::NoTenant => warn!(
                %admission,
                rate_limit = limit,
                "an admission's rate limit by tenant counts requests that state no tenant against one shared fallback budget"
            ),
            Answer::PastBound => warn!(
                %admission,
                rate_limit = limit,
                tenants = TENANTS,
                "an admission's rate limit counts its most tenants: new tenants past the bound share one fallback budget"
            ),
            Answer::Passed | Answer::Refused | Answer::WouldRefuse => {}
        });
    }

    fn settle_in<const N: usize>(&self, counters: &Counters<N>, now: u64) {
        match counters {
            Counters::Admission(counter) => {
                counter.lock().0.refill(&self.budget, now);
            }
            Counters::Tenants(tenants) => {
                tenants.sweep(|tenant| self.budget_of(tenant), now, &self.superseded);
            }
        }
    }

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
        counts
    }

    fn read_in<const N: usize>(counters: &Counters<N>, counts: &mut Counts) {
        let (judged, no_tenant, past_bound, held, told) = match counters {
            Counters::Admission(counter) => {
                let held = counter.lock();
                (held.1, 0, 0, 1, held.2)
            }
            Counters::Tenants(tenants) => tenants.totals(),
        };
        counts.results[Answer::Passed as usize] = judged.passed;
        counts.results[Answer::Refused as usize] = judged.refused.iter().sum();
        counts.results[Answer::WouldRefuse as usize] = judged.would_refuse.iter().sum();
        counts.results[Answer::NoTenant as usize] = no_tenant;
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) results: [u64; RESULTS.len()],
    pub(crate) refused: [u64; AMOUNTS.len()],
    pub(crate) would_refuse: [u64; AMOUNTS.len()],
    pub(crate) states: [bool; AMOUNTS.len()],
    pub(crate) counters: usize,
    pub(crate) told: Option<[u64; KINDS.len()]>,
}

impl Counts {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoRoom {
    pub(crate) retry_after_secs: u16,
    pub(crate) amount: Option<LimitAmount>,
}

type Passed<W> = Result<W, Option<LimitAmount>>;

#[derive(Clone, Copy, Debug)]
struct Ask<S = f64> {
    tenant: u64,
    tokens: S,
    now: u64,
}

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

pub(crate) fn judge_estimated(
    limits: &[Limit],
    tenant: u64,
    held: Held,
    now: u64,
    lacked: impl Fn(LimitAmount),
) -> Result<u8, NoRoom> {
    marking(limits, tenant, held.parted(), now, lacked)
}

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
            Ok(charged) => match limit.charge_sized(tenant, tokens, now, &lacked) {
                Answer::Passed | Answer::NoTenant => *charged = charged.with(place),
                Answer::PastBound => *charged |= bit(place) | (bit(place) << LIMIT_BITS),
                Answer::WouldRefuse | Answer::Refused => {}
            },
            Err(_) => limit.look(ask),
        }
    }
    passed.map_err(|amount| NoRoom {
        retry_after_secs: longest.hint(),
        amount,
    })
}

/// Refuse early only if each input part can fit the whole body, so no split can change the amount,
/// the wait or any limit's count.
pub(crate) fn look_ahead(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<NoRoom> {
    let ask = Ask {
        tenant,
        tokens: f64::from(tokens),
        now,
    };
    if limits.len() > 1 && !limits.iter().any(|limit| limit.can_refuse_early(ask)) {
        return None;
    }
    Limit::refuse_ahead(limits, ask, Wait::None)
}

/// Each limit holds its lock while the limits behind it answer, so one request's locks are taken in
/// list order and held together.
fn enforced<W: Marks, S: Size>(limits: &[Limit], ask: Ask<S>, longest: &mut Wait) -> Passed<W> {
    match limits.split_first() {
        None if *longest == Wait::None => Ok(W::NONE),
        None => Err(None),
        Some((limit, rest)) if limit.enforces => limit.enforce(ask, longest, rest),
        Some((_, rest)) => enforced::<W, S>(rest, ask, longest).map(|rest| rest.behind(false)),
    }
}

trait Marks: Copy {
    const NONE: Self;

    #[must_use]
    fn behind(self, charged: bool) -> Self;

    fn behind_slot(self, _slot: usize) -> Self {
        self.behind(true)
    }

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
        ((self & LIMITS) << 1) & LIMITS | ((self & !LIMITS) << 1) | Self::from(charged)
    }

    #[inline(always)]
    fn behind_slot(self, slot: usize) -> Self {
        self.behind(true) | ((slot as Self) << LIMIT_BITS)
    }

    #[inline(always)]
    fn with(self, place: usize) -> Self {
        self | bit(place)
    }
}

const LIMIT_BITS: usize = 4;

const LIMITS: u8 = (1 << LIMIT_BITS) - 1;

// A word names a list's limits in the low `LIMIT_BITS` bits. `Charged::admission` keeps its
// admission's place in those bits and each limit's overflow mark above them, so a bound raised
// past either fails to build here.
const _: () = assert!(MAX_ADMISSION_LIMITS <= LIMIT_BITS);
const _: () = assert!(MAX_ADMISSIONS <= 1 << LIMIT_BITS);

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
