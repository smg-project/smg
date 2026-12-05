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
//! **Log-only.** A limit judges a request and counts its answer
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
//! last charge at the most. A request that states no tenant passes such a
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

use std::{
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
use crate::document::spec::LimitBy;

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

/// A limit's two amounts for a minute, and what each fills again in a
/// microsecond. An amount the limit does not state is infinite: a request
/// always has room in it, and a refill gives back whatever was taken of
/// it.
#[derive(Clone, Copy, Debug)]
struct Budget {
    requests: f64,
    tokens: f64,
    requests_a_micro: f64,
    tokens_a_micro: f64,
}

impl Budget {
    /// The budget of a limit that states `requests` and `tokens` for a
    /// minute, in a host that holds `share` of them.
    fn of(requests: Option<u32>, tokens: Option<u32>, share: f64) -> Self {
        let amount =
            |stated: Option<u32>| stated.map_or(f64::INFINITY, |stated| f64::from(stated) * share);
        let (requests, tokens) = (amount(requests), amount(tokens));
        Self {
            requests,
            tokens,
            requests_a_micro: requests / MINUTE_MICROS,
            tokens_a_micro: tokens / MINUTE_MICROS,
        }
    }
}

/// One counter: what its key has spent of a limit's two amounts, and the
/// engine's clock at its last refill, in microseconds. Twenty-four bytes:
/// with its key, a table's slot is thirty-two.
///
/// It holds what was spent and not what is left. So a counter that was
/// never charged and one that has filled again are one value, the default,
/// and a changed amount moves no word of a counter.
#[derive(Clone, Copy, Debug, Default)]
struct Counter {
    requests: f64,
    tokens: f64,
    refilled_at: u64,
}

impl Counter {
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
        self.requests = (self.requests - since * budget.requests_a_micro).max(0.0);
        self.tokens = (self.tokens - since * budget.tokens_a_micro).max(0.0);
        self.refilled_at = now;
    }

    /// Charges one request of `tokens` tokens at `now`, where both amounts
    /// of `budget` have room for it. Returns whether they had: with no
    /// room in either, the counter takes nothing.
    fn charge(&mut self, budget: &Budget, tokens: f64, now: u64) -> bool {
        self.refill(budget, now);
        let (requests, tokens) = (self.requests + 1.0, self.tokens + tokens);
        let room = requests <= budget.requests && tokens <= budget.tokens;
        if room {
            self.requests = requests;
            self.tokens = tokens;
        }
        room
    }

    /// How long what the counter has spent of `budget` keeps one request
    /// of `tokens` tokens out: the longer wait of its two amounts, and no
    /// wait where both have room. The counter is read as it stands: its
    /// caller filled it again first ([`Self::refill`]).
    ///
    /// It says no wait exactly where [`Self::charge`] finds room.
    fn wait(&self, budget: &Budget, tokens: f64) -> Wait {
        let requests = Lack {
            asked: 1.0,
            spent: self.requests,
            budget: budget.requests,
        };
        let tokens = Lack {
            asked: tokens,
            spent: self.tokens,
            budget: budget.tokens,
        };
        requests.wait().max(tokens.wait())
    }

    /// Takes one request of `tokens` tokens with no question of room: its
    /// caller looked first ([`Self::wait`]).
    fn take(&mut self, tokens: f64) {
        self.requests += 1.0;
        self.tokens += tokens;
    }

    /// Whether the counter has filled again by `now`: nothing of `budget`
    /// is spent.
    fn filled(&mut self, budget: &Budget, now: u64) -> bool {
        self.refill(budget, now);
        self.requests <= 0.0 && self.tokens <= 0.0
    }
}

/// What the requests judged under one lock were answered: how many the
/// limit charged, how many it refused, and how many it had no room for
/// and let go on. Counted under that lock, so a judged request writes no
/// word of its own for its count.
#[derive(Clone, Copy, Debug, Default)]
struct Judged {
    passed: u64,
    refused: u64,
    would_refuse: u64,
}

impl Judged {
    /// Counts one request by whether the limit had `room` for it, and
    /// names the answer.
    fn count(&mut self, room: bool) -> Answer {
        if room {
            self.passed += 1;
            Answer::Passed
        } else {
            self.would_refuse += 1;
            Answer::WouldRefuse
        }
    }

    /// Settles one request that a limit that enforces looked at, where
    /// every such limit of its admission has answered. A request that
    /// goes on is charged in `counter` and counted as passed. One that
    /// this limit keeps out, by `wait`, is counted as refused. One that
    /// another limit alone refuses takes nothing and counts nothing here.
    fn settle(&mut self, counter: &mut Counter, tokens: f64, wait: Wait, passed: bool) {
        if passed {
            counter.take(tokens);
            self.passed += 1;
        } else if wait != Wait::None {
            self.refused += 1;
        }
    }
}

/// One shard of a limit's table, on cache lines of its own: a request
/// whose tenant falls in the next shard writes neither this shard's lock
/// nor its map's header.
#[derive(Debug, Default)]
#[repr(align(128))]
struct Shard(Mutex<Counted>);

/// What one shard holds under its lock: its tenants' counters, the answers
/// of the requests judged there, and the new tenants that passed there
/// uncounted past the table's bound.
#[derive(Debug, Default)]
struct Counted {
    counters: FxHashMap<u64, Counter>,
    judged: Judged,
    past_bound: u64,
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
struct Tenants {
    shards: [Shard; SHARDS],
    held: AtomicUsize,
}

impl Tenants {
    /// The shard of `tenant`, by the bits of its fingerprint above its low
    /// word: a fingerprint is mixed over all its bits, and the shard's own
    /// map buckets a key by other bits than these.
    fn shard(&self, tenant: u64) -> &Shard {
        // A power of two of shards, so the mask names one of them.
        &self.shards[(tenant >> 32) as usize & (SHARDS - 1)]
    }

    /// Judges one request of `tenant` with `tokens` tokens at `now` under
    /// its shard's lock, and counts the answer there. A tenant the table
    /// does not hold takes a place first, and passes uncounted where the
    /// table is full.
    fn charge(&self, tenant: u64, budget: &Budget, tokens: f64, now: u64) -> Answer {
        let mut shard = self.shard(tenant).0.lock();
        let Counted {
            counters,
            judged,
            past_bound,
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
        judged.count(counter.charge(budget, tokens, now))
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
    /// Returns whether the request goes on, and whether it passed this
    /// limit uncounted past the table's bound.
    ///
    /// A tenant the table does not hold has its whole budget. It takes
    /// its place only where it is charged, so a request that is refused
    /// leaves no counter behind. Where the table is full it is not judged:
    /// it passes uncounted, as under a limit that does not enforce.
    fn enforce(
        &self,
        budget: &Budget,
        ask: Ask,
        longest: &mut Wait,
        rest: &[Limit],
    ) -> (bool, bool) {
        let mut shard = self.shard(ask.tenant).0.lock();
        let Counted {
            counters,
            judged,
            past_bound,
        } = &mut *shard;
        match counters.entry(ask.tenant) {
            Entry::Occupied(held) => {
                let counter = held.into_mut();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = enforced(rest, ask, longest);
                judged.settle(counter, ask.tokens, wait, passed);
                (passed, false)
            }
            Entry::Vacant(_) if self.held.load(Relaxed) >= TENANTS => {
                let passed = enforced(rest, ask, longest);
                *past_bound += u64::from(passed);
                (passed, passed)
            }
            Entry::Vacant(free) => {
                let mut counter = Counter::default();
                counter.refill(budget, ask.now);
                let wait = counter.wait(budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = enforced(rest, ask, longest);
                if passed && !self.takes_place() {
                    *past_bound += 1;
                    return (true, true);
                }
                judged.settle(&mut counter, ask.tokens, wait, passed);
                if passed {
                    free.insert(counter);
                }
                (passed, false)
            }
        }
    }

    /// Looks at the request `ask` states, which a limit of its admission
    /// refused, as a limit that does not enforce does ([`Limit::look`]):
    /// it is counted as one the limit would refuse where its tenant's
    /// counter has no room for it. Nothing is taken. A tenant the table
    /// does not hold takes no place: it has its whole budget, and is not
    /// judged where the table is full.
    fn look(&self, budget: &Budget, ask: Ask) {
        let mut shard = self.shard(ask.tenant).0.lock();
        let wait = match shard.counters.get_mut(&ask.tenant) {
            Some(counter) => {
                counter.refill(budget, ask.now);
                counter.wait(budget, ask.tokens)
            }
            None if self.held.load(Relaxed) >= TENANTS => Wait::None,
            None => Counter::default().wait(budget, ask.tokens),
        };
        shard.judged.would_refuse += u64::from(wait != Wait::None);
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

/// A limit's counters, by its key.
#[derive(Debug)]
enum Counters {
    /// One counter for every request of the admission's bindings, with the
    /// answers of the requests judged under its lock.
    Admission(Mutex<(Counter, Judged)>),
    /// One counter a tenant.
    Tenants(Box<Tenants>),
}

/// What a limit keeps across the documents that hold it at one place by
/// one key: its counters, and the requests it passed for want of a tenant.
#[derive(Debug)]
struct State {
    counters: Counters,
    no_tenant: AtomicU64,
}

impl State {
    /// The state of a limit by `by` that has counted nothing.
    fn new(by: LimitBy) -> Self {
        let counters = match by {
            LimitBy::Tenant => Counters::Tenants(Box::default()),
            LimitBy::Admission => Counters::Admission(Mutex::default()),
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
    by: LimitBy,
    budget: Budget,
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
    pub(crate) fn new(by: LimitBy, requests: Option<u32>, tokens: Option<u32>, share: f64) -> Self {
        Self {
            by,
            budget: Budget::of(requests, tokens, share),
            enforces: false,
            state: OnceLock::new(),
            latched: AtomicU8::new(0),
            said: AtomicU8::new(0),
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
    pub(crate) const fn by(&self) -> LimitBy {
        self.by
    }

    /// Whether the limit states an amount of tokens: it then charges each
    /// request's size, which its host counts for it.
    pub(crate) const fn counts_tokens(&self) -> bool {
        self.budget.tokens.is_finite()
    }

    /// The limit's state: its own, made here, where it took over none.
    fn state(&self) -> &Arc<State> {
        self.state.get_or_init(|| Arc::new(State::new(self.by)))
    }

    /// Takes over what `standing` has counted, the limit at this one's
    /// place under the document before, where both count by the same key:
    /// its counters and its counts. The two then share that state, so a
    /// request decided under either document is charged in one counter.
    /// A limit of another key keeps its own state, and starts full.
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
        if self.by == standing.by {
            // A limit that was charged already keeps its own: nothing to do.
            let _ = self.state.set(Arc::clone(standing.state()));
        }
    }

    /// Judges one request at `now`, the engine's clock in microseconds,
    /// and counts the answer: the request of the tenant whose fingerprint
    /// is `tenant`, zero where it states none, with `tokens` tokens of
    /// its body as its host states them. A request the limit has room for
    /// is charged; one it has no room for takes nothing.
    pub(crate) fn charge(&self, tenant: u64, tokens: u32, now: u64) -> Answer {
        let tokens = f64::from(tokens);
        let state = self.state();
        match &state.counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged) = &mut *held;
                judged.count(counter.charge(&self.budget, tokens, now))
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
    /// refused. `longest` takes this limit's wait where it is the longest
    /// so far. Returns whether the request goes on.
    ///
    /// A request that states no tenant passes a limit by tenant uncounted,
    /// and so does a new tenant past the table's bound. Each is counted so
    /// where the request goes on: a limit passes no request that another
    /// refuses.
    fn enforce(&self, ask: Ask, longest: &mut Wait, rest: &[Self]) -> bool {
        let state = self.state();
        match &state.counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged) = &mut *held;
                counter.refill(&self.budget, ask.now);
                let wait = counter.wait(&self.budget, ask.tokens);
                *longest = (*longest).max(wait);
                let passed = enforced(rest, ask, longest);
                judged.settle(counter, ask.tokens, wait, passed);
                passed
            }
            Counters::Tenants(_) if ask.tenant == 0 => {
                let passed = enforced(rest, ask, longest);
                if passed {
                    state.no_tenant.fetch_add(1, Relaxed);
                    self.latch(NO_TENANT);
                }
                passed
            }
            Counters::Tenants(tenants) => {
                let (passed, past_bound) = tenants.enforce(&self.budget, ask, longest, rest);
                if past_bound {
                    self.latch(PAST_BOUND);
                }
                passed
            }
        }
    }

    /// Looks at the request `ask` states, which a limit of its admission
    /// refused, in a limit that does not enforce: it is counted as one
    /// the limit would refuse where the limit has no room for it, and as
    /// nothing where it has. The request takes nothing. One that states
    /// no tenant is nothing to a limit by tenant here: no limit passed it.
    fn look(&self, ask: Ask) {
        let state = self.state();
        match &state.counters {
            Counters::Admission(counter) => {
                let mut held = counter.lock();
                let (counter, judged) = &mut *held;
                counter.refill(&self.budget, ask.now);
                let wait = counter.wait(&self.budget, ask.tokens);
                judged.would_refuse += u64::from(wait != Wait::None);
            }
            Counters::Tenants(tenants) if ask.tenant != 0 => tenants.look(&self.budget, ask),
            Counters::Tenants(_) => {}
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
        let state = self.state.get().map(|state| &state.counters);
        if let Some(Counters::Tenants(tenants)) = state {
            tenants.sweep(&self.budget, now);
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
            Some(Counters::Admission(counter)) => counter.lock().0.refill(&self.budget, now),
            Some(Counters::Tenants(tenants)) => tenants.sweep(&self.budget, now),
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
    /// in its list, `limit`. The upkeep's pass says it, within the second,
    /// and no request does.
    pub(crate) fn say(&self, admission: &str, limit: usize) {
        self.unsaid(|cause| match cause {
            Answer::NoTenant => warn!(
                %admission,
                limit,
                "an admission's limit by tenant passes a request that states no tenant uncounted"
            ),
            Answer::PastBound => warn!(
                %admission,
                limit,
                tenants = TENANTS,
                "an admission's limit counts its most tenants: a new tenant passes it uncounted"
            ),
            Answer::Passed | Answer::Refused | Answer::WouldRefuse => {}
        });
    }

    /// The limit's counts in the order of [`RESULTS`], and the counters it
    /// holds now: a limit by admission holds one. A read makes no state:
    /// a limit that was never charged reads its zeros.
    pub(crate) fn read(&self) -> ([u64; RESULTS.len()], usize) {
        let mut counts = [0; RESULTS.len()];
        let Some(state) = self.state.get() else {
            return (counts, usize::from(self.by == LimitBy::Admission));
        };
        let (judged, past_bound, held) = match &state.counters {
            Counters::Admission(counter) => {
                let judged = counter.lock().1;
                (judged, 0, 1)
            }
            Counters::Tenants(tenants) => {
                let (mut judged, mut past_bound) = (Judged::default(), 0);
                for shard in &tenants.shards {
                    let shard = shard.0.lock();
                    judged.passed += shard.judged.passed;
                    judged.refused += shard.judged.refused;
                    judged.would_refuse += shard.judged.would_refuse;
                    past_bound += shard.past_bound;
                }
                (judged, past_bound, tenants.held.load(Relaxed))
            }
        };
        counts[Answer::Passed as usize] = judged.passed;
        counts[Answer::Refused as usize] = judged.refused;
        counts[Answer::WouldRefuse as usize] = judged.would_refuse;
        counts[Answer::NoTenant as usize] = state.no_tenant.load(Relaxed);
        counts[Answer::PastBound as usize] = past_bound;
        (counts, held)
    }
}

/// What one request asks of the limits of its admission: its tenant's
/// fingerprint, zero where it states none, its tokens, and the engine's
/// clock in microseconds.
#[derive(Clone, Copy, Debug)]
struct Ask {
    tenant: u64,
    tokens: f64,
    now: u64,
}

/// Judges one request in every limit of its admission, `limits`, at
/// `now`, the engine's clock in microseconds: the request of the tenant
/// whose fingerprint is `tenant`, zero where it states none, with
/// `tokens` prompt tokens. Returns the retry hint of its refusal where a
/// limit that enforces has no room for it ([`Wait::hint`]), and `None`
/// for a request that goes on.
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
pub(crate) fn judge(
    limits: &[Limit],
    enforces: bool,
    tenant: u64,
    tokens: u32,
    now: u64,
) -> Option<u16> {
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
    let passed = !enforces || enforced(limits, ask, &mut longest);
    for limit in limits.iter().filter(|limit| !limit.enforces) {
        if passed {
            limit.charge(tenant, tokens, now);
        } else {
            limit.look(ask);
        }
    }
    if passed {
        None
    } else {
        Some(longest.hint())
    }
}

/// Asks each limit of `limits` that enforces, in the list's order,
/// whether it has room for the request `ask` states, and returns whether
/// the request goes on: no limit keeps it out. `longest` is the longest
/// wait of the limits that answered so far.
///
/// Each limit looks under its lock and holds it while the limits behind
/// it answer ([`Limit::enforce`]). So one request's locks are taken in
/// the list's order and held together, its answer is one, and each limit
/// settles it under the lock it looked under. A list holds four limits at
/// the most, so four calls stand on one another at the deepest.
fn enforced(limits: &[Limit], ask: Ask, longest: &mut Wait) -> bool {
    match limits.split_first() {
        None => *longest == Wait::None,
        Some((limit, rest)) if limit.enforces => limit.enforce(ask, longest, rest),
        Some((_, rest)) => enforced(rest, ask, longest),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/limits/tests.rs"]
mod tests;
