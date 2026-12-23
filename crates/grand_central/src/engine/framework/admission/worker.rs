//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    any::Any,
    hint,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{
            fence, AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
        Arc, Weak,
    },
    thread,
    time::Instant,
};

use arc_swap::Guard;
use smg_worker::{identity::basic::Worker, runtime::WorkerRuntime};
use tracing::warn;

use super::{
    booked::{Key as BookedKey, DECODE_POOL},
    defer_contained, defer_or_release, fits, has_room, member_among, over_bit, reaches,
    uncounted_bit, under, Admitted, BandEntries, DeferredPayloads, Held, Key, LoadDefer,
    LoadLimitRule, LoadLimits, OwnLimit, Part, Senders, Since, Stated, Tally, Update, NOT_READY,
    OVER_MASK, RETIRED, SLACK, UNCOUNTED, UNDER_SLACK, UNREPORTED, USAGE_FAILED, USAGE_WARNED,
};
use crate::{
    engine::{
        records::{DecisionClock, WorkerVerdict},
        view::{Role, WorkerId},
    },
    load::{ReportSignals, SignalColumn},
};

#[derive(Debug)]
enum AheadDiscount<'a> {
    Worker {
        worker: &'a Arc<dyn Worker>,
        runtime: Option<Arc<WorkerRuntime>>,
    },
    Key((WorkerId, u16)),
}

#[derive(Debug)]
pub(crate) struct DecodeDiscount<'a> {
    booked: Option<Arc<Since>>,
    ahead: Option<AheadDiscount<'a>>,
}

impl DecodeDiscount<'_> {
    fn matches(&self, member: &Arc<Since>, key: (WorkerId, u16)) -> bool {
        if self
            .booked
            .as_ref()
            .is_some_and(|booked| Arc::ptr_eq(booked, member))
        {
            return true;
        }
        match &self.ahead {
            Some(AheadDiscount::Worker { worker, runtime }) => {
                member
                    .load
                    .live_worker
                    .as_ref()
                    .is_some_and(|live| ptr::addr_eq(Weak::as_ptr(live), Arc::as_ptr(*worker)))
                    || runtime
                        .as_ref()
                        .zip(member.load.live_runtime.as_ref())
                        .is_some_and(|(ahead, live)| {
                            ptr::addr_eq(Weak::as_ptr(live), Arc::as_ptr(ahead))
                        })
            }
            Some(AheadDiscount::Key(target)) => *target == key,
            None => false,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Verdicts<'a> {
    senders: Guard<Arc<Senders>>,
    limits: &'a Arc<LoadLimits>,
    level: usize,
    pools: u8,
    shut: bool,
    discount: Option<&'a DecodeDiscount<'a>>,
}

#[derive(Debug)]
pub(crate) struct RequestVerdicts<'a>(Verdicts<'a>, u32, u32);

type Rooms = [[f64; BandEntries::LEVELS]; super::put_out::RULES];
type MemberWord<'a> = (&'a Arc<Since>, usize, u64);

#[derive(Debug)]
pub(crate) enum WorkerVerdicts<'a> {
    Plain(Verdicts<'a>),
    Sized(RequestVerdicts<'a>),
}

impl<'a> WorkerVerdicts<'a> {
    #[inline(always)]
    pub(crate) fn as_dyn(&self) -> &dyn WorkerVerdict {
        match self {
            Self::Plain(v) => v,
            Self::Sized(v) => v,
        }
    }

    pub(crate) fn discount_decode<'d>(
        self,
        discount: Option<&'d DecodeDiscount<'d>>,
    ) -> WorkerVerdicts<'d>
    where
        'a: 'd,
    {
        match self {
            Self::Plain(v) => WorkerVerdicts::Plain(Verdicts { discount, ..v }),
            Self::Sized(RequestVerdicts(v, prompt, output)) => {
                WorkerVerdicts::Sized(RequestVerdicts(Verdicts { discount, ..v }, prompt, output))
            }
        }
    }
}

impl<'a> Verdicts<'a> {
    pub(crate) const fn shut(mut self, shut: bool) -> Self {
        self.shut = shut;
        self
    }

    #[cold]
    #[inline(never)]
    pub(crate) const fn for_request(self, prompt: u32, output: u32) -> RequestVerdicts<'a> {
        RequestVerdicts(self, prompt, output)
    }
}

impl Admitted {
    pub(crate) fn verdicts<'a>(
        &self,
        limits: &'a Arc<LoadLimits>,
        band: Option<i32>,
    ) -> Verdicts<'a> {
        let pools = if limits.hears_no_report() {
            limits.local_pools
        } else {
            limits.filtered_pools
        };
        Verdicts {
            senders: self.senders.load(),
            limits,
            level: band.map_or(0, |band| limits.hold.entries.level_of(band)),
            pools,
            shut: false,
            discount: None,
        }
    }

    pub(crate) fn decode_discount<'a>(
        &self,
        booking: Option<BookedKey>,
        ahead_worker: Option<&'a Arc<dyn Worker>>,
        ahead_key: Option<(WorkerId, u16)>,
    ) -> Option<DecodeDiscount<'a>> {
        if self.in_flight_pools & DECODE_POOL == 0 {
            return None;
        }
        let booked = booking.and_then(|key| self.booked_decode_in_flight(key));
        let ahead = match (ahead_worker, ahead_key) {
            (Some(worker), _) => Some(AheadDiscount::Worker {
                worker,
                runtime: worker.runtime_state(),
            }),
            (None, Some(key)) => Some(AheadDiscount::Key(key)),
            (None, None) => None,
        };
        (booked.is_some() || ahead.is_some()).then_some(DecodeDiscount { booked, ahead })
    }

    #[inline]
    pub(crate) fn refresh(&self, clock: &DecisionClock, now: Instant) -> (bool, u64) {
        let through = self.valid_through.load(Acquire);
        if through == u64::MAX {
            return (false, 0);
        }
        let at = clock.micros(now);
        let due = |through| through == 0 || at > through;
        if due(through) {
            return self.refresh_due(clock, now, at);
        }
        (false, 0)
    }

    #[cold]
    #[inline(never)]
    fn refresh_due(&self, clock: &DecisionClock, now: Instant, at: u64) -> (bool, u64) {
        let mut payloads = DeferredPayloads::default();
        let mut defer = LoadDefer::enter(&mut payloads);
        let mut kept = self.kept.lock();
        let through = self.valid_through.load(Relaxed);
        let reopened = (through == 0 || at > through)
            && self.restated(&mut kept, Update::Refresh, None, defer.sink(), clock, now);
        let faults = defer.sink().faults;
        drop(kept);
        drop(defer);
        (reopened, faults)
    }
}

impl Held {
    pub(super) fn refresh_until(
        &mut self,
        key: Key,
        now: u64,
        columns: &[SignalColumn],
        (changed, url_faulted): (bool, bool),
        payloads: &mut DeferredPayloads,
    ) -> Option<(u64, bool)> {
        if !changed && self.valid_through != 0 && now <= self.valid_through {
            return Some((self.valid_through, false));
        }
        let reopened = self.restate(key, now, (true, url_faulted), payloads)?;
        let signals = ReportSignals::new(self.cells.row(0).unwrap_or_default());
        let ends = columns.iter().filter_map(|column| {
            let cell = column.told(signals)?;
            Some(
                cell.sampled_at_micros
                    .saturating_add(column.max_age_micros()?),
            )
        });
        self.valid_through = ends.filter(|&end| end >= now).min().unwrap_or(u64::MAX);
        Some((self.valid_through, reopened))
    }
}

impl Verdicts<'_> {
    #[inline(always)]
    fn member_word(&self, role: Role, key: (WorkerId, u16)) -> Option<Result<MemberWord<'_>, ()>> {
        let pool = match role {
            Role::Single | Role::Prefill => 0,
            Role::Decode => 1,
            Role::Encode => LoadLimits::ENCODERS,
        };
        if self.pools & (1 << pool) == 0 {
            return None;
        }
        let member = member_among(&self.senders, self.limits, pool, key)?;
        if member.memberships(key) == 0 {
            return None;
        }
        if self.shut && self.limits.queue_pools & (1 << pool) != 0 {
            return Some(Err(()));
        }
        let mut word = member.load.over.load(SeqCst) & !NOT_READY;
        if word & UNREPORTED != 0 {
            word &= !self.limits.report_rules;
        }
        Some(Ok((member, pool, word)))
    }

    #[inline(always)]
    fn discounts_decode(&self, pool: usize, key: (WorkerId, u16), member: &Arc<Since>) -> bool {
        pool == 1
            && self.limits.in_flight_pools & (1 << 1) != 0
            && self.discount.is_some_and(|d| d.matches(member, key))
    }

    #[cold]
    #[inline(never)]
    fn discounted_overloaded(&self, member: &Since, word: u64, asked: Option<(u32, u32)>) -> bool {
        if word & UNCOUNTED != 0 {
            return true;
        }
        let lim = self.limits;
        let level = self.level;
        for (at, (rule, stated)) in lim.readings(&member.load).enumerate() {
            if rule.pool != 1
                || lim.counts_nothing(rule)
                || (word & UNREPORTED != 0 && rule.reads_report())
            {
                continue;
            }
            if rule.terms.in_flight == 0.0 {
                if word & over_bit(at, level) != 0
                    || asked
                        .is_some_and(|a| rule.reads_request() && !rule.room_for(level, stated, a))
                {
                    return true;
                }
                continue;
            }
            if self.rule_overloaded_discounted(member, (at, rule, stated), asked) {
                return true;
            }
        }
        false
    }

    fn rule_overloaded_discounted(
        &self,
        member: &Since,
        (at, rule, stated): (usize, &LoadLimitRule, &Stated),
        asked: Option<(u32, u32)>,
    ) -> bool {
        let (lim, entries, level) = (self.limits, &self.limits.hold.entries, self.level);
        let mut spins = 0_u32;
        loop {
            let turn = member.load.restating.load(SeqCst);
            if turn & 1 == 0 {
                let mut word = member.load.over.load(SeqCst) & !NOT_READY;
                if word & UNREPORTED != 0 {
                    word &= !lim.report_rules;
                }
                if word & uncounted_bit(at) != 0 {
                    if member.load.restating.load(SeqCst) == turn {
                        return true;
                    }
                    continue;
                }
                if word & UNREPORTED != 0 && rule.reads_report() {
                    if member.load.restating.load(SeqCst) == turn {
                        return false;
                    }
                    continue;
                }
                let (held, cap) = stated.read();
                if cap.is_infinite() {
                    if member.load.restating.load(SeqCst) == turn {
                        return false;
                    }
                    continue;
                }
                #[cfg(test)]
                super::run_the_discounted_read_step();
                let (held_use, added) = rule.live_with(&member.load, turn, held, stated, None, 1);
                if added == f64::INFINITY && member.load.load_panicked.load(SeqCst) {
                    member.stabilize(false);
                    return true;
                }
                if member.load.restating.load(SeqCst) == turn {
                    let (over, back) = rule.marks(entries, level, cap);
                    let overloaded = if word & over_bit(at, level) != 0 {
                        !lim.is_back((over, back), held_use, added, 0.0)
                    } else {
                        lim.reaches(over, held_use, added)
                    };
                    if overloaded {
                        return true;
                    }
                    if let Some((prompt, output)) = asked {
                        if rule.reads_request() {
                            let fits = rule.request_terms.load_of(prompt, output)
                                < lim.room_of(over, held_use, added);
                            if !fits {
                                return true;
                            }
                        }
                    }
                    return false;
                }
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(64) {
                thread::yield_now();
            } else {
                hint::spin_loop();
            }
        }
    }
}

impl WorkerVerdict for Verdicts<'_> {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool> {
        let Ok((member, pool, word)) = self.member_word(role, key)? else {
            return Some(true);
        };
        if self.discounts_decode(pool, key, member) {
            return Some(self.discounted_overloaded(member, word, None));
        }
        Some(!has_room(word, self.level))
    }
}

impl WorkerVerdict for RequestVerdicts<'_> {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool> {
        let Ok((member, pool, word)) = self.0.member_word(role, key)? else {
            return Some(true);
        };
        if self.0.discounts_decode(pool, key, member) {
            return Some(
                self.0
                    .discounted_overloaded(member, word, Some((self.1, self.2))),
            );
        }
        if !has_room(word, self.0.level) {
            return Some(true);
        }
        let lim = self.0.limits;
        Some(
            lim.request_pools & (1 << pool) != 0
                && lim.readings(&member.load).any(|(rule, st)| {
                    rule.pool == pool
                        && !lim.counts_nothing(rule)
                        && !rule.room_for(self.0.level, st, (self.1, self.2))
                }),
        )
    }
}

pub(super) fn one(part: Part, left: i64) -> (i64, i64, i64) {
    (1, i64::from(part.tokens), left)
}

impl Tally {
    #[inline(always)]
    pub(super) fn add(&self, part: Part, left: i64) {
        self.requests.fetch_add(1, SeqCst);
        self.tokens.fetch_add(i64::from(part.tokens), SeqCst);
        if left != 0 {
            self.left.fetch_add(left, SeqCst);
        }
    }

    pub(super) fn less(&self, (requests, tokens, left): (i64, i64, i64)) {
        self.requests.fetch_sub(requests, SeqCst);
        self.tokens.fetch_sub(tokens, SeqCst);
        if left != 0 {
            self.left.fetch_sub(left, SeqCst);
        }
    }

    /// Apply decreases before increases so an intermediate read cannot count both parts.
    pub(super) fn shift(&self, tokens: i64, left: i64) {
        let mut moves = [(&self.tokens, tokens), (&self.left, left)];
        moves.sort_unstable_by_key(|(_, by)| *by);
        for (count, by) in moves {
            if by != 0 {
                count.fetch_add(by, SeqCst);
            }
            #[cfg(test)]
            super::tests::run_the_set_step();
        }
    }

    pub(super) fn take(&self) -> (i64, i64, i64) {
        let taken = |count: &AtomicI64| count.swap(0, SeqCst);
        (
            taken(&self.requests),
            taken(&self.tokens),
            taken(&self.left),
        )
    }

    #[inline(always)]
    pub(super) fn read(&self) -> (i64, i64, i64) {
        let read = |count: &AtomicI64| count.load(SeqCst);
        (read(&self.requests), read(&self.tokens), read(&self.left))
    }

    pub(super) fn state(&self, (requests, tokens, left): (i64, i64, i64)) {
        self.requests.store(requests, SeqCst);
        self.tokens.store(tokens, SeqCst);
        self.left.store(left, SeqCst);
    }

    #[inline(always)]
    pub(super) fn past(&self, near: &Self) -> bool {
        self.requests.load(SeqCst) >= near.requests.load(SeqCst)
            || self.tokens.load(SeqCst) >= near.tokens.load(SeqCst)
            || self.left.load(SeqCst) >= near.left.load(SeqCst)
    }
}

impl Stated {
    #[inline(always)]
    pub(super) fn read(&self) -> ((f64, f64), f64) {
        let word = |bits: &AtomicU64| f64::from_bits(bits.load(SeqCst));
        ((word(&self.load), word(&self.sends)), word(&self.cap))
    }

    #[inline(always)]
    pub(super) fn reported(&self) -> f64 {
        f64::from_bits(self.reported.load(SeqCst))
    }

    #[inline(always)]
    pub(super) fn room(&self, level: usize) -> f64 {
        let slot = self.room.as_deref().and_then(|r| r.get(level));
        slot.map_or(f64::INFINITY, |r| f64::from_bits(r.load(Acquire)))
    }
}

impl LoadLimits {
    /// For an automatic share of 1/n, both sides are multiplied by n to keep integral boundaries
    /// exact.
    #[inline(always)]
    pub(super) fn sides(
        &self,
        mark: f64,
        (used, sends): (f64, f64),
        added: f64,
    ) -> (f64, f64, f64) {
        if self.hold.share < 1.0 {
            let share = f64::from_bits(self.share.load(Relaxed));
            if share > 1.0 {
                let load = share * added + used + (share - 1.0) * sends;
                (load, mark, 0.0)
            } else {
                let load = added + share * used + (1.0 - share) * sends;
                (load, share * mark, 0.0)
            }
        } else {
            (used + added, mark, 0.0)
        }
    }

    pub(super) fn each(&self) -> f64 {
        let hosts = f64::from_bits(self.share.load(Relaxed));
        if self.hold.share < 1.0 && hosts > 1.0 {
            hosts
        } else {
            1.0
        }
    }

    pub(super) fn report_weight(&self, held: (f64, f64), added: f64) -> f64 {
        if self.hold.share < 1.0 && (added != 0.0 || held.1 != 0.0) {
            let share = f64::from_bits(self.share.load(Relaxed));
            if share <= 1.0 {
                return share;
            }
        }
        1.0
    }

    #[inline(always)]
    pub(super) fn reaches(&self, mark: f64, held: (f64, f64), added: f64) -> bool {
        let (load, bound, beside) = self.own_sides(mark, held, added);
        reaches(load, bound, beside)
    }

    #[inline(always)]
    pub(super) fn own_sides(&self, mark: f64, held: (f64, f64), added: f64) -> (f64, f64, f64) {
        if mark.is_infinite() || (added == 0.0 && held.1 == 0.0) {
            (held.0, mark, 0.0)
        } else {
            self.sides(mark, held, added)
        }
    }

    pub(super) fn room_of(&self, mark: f64, held: (f64, f64), added: f64) -> f64 {
        if mark.is_infinite() {
            return f64::INFINITY;
        }
        let (load, bound, _) = self.own_sides(mark, held, added);
        let w = self.report_weight(held, added);
        if w > 0.0 {
            (bound * UNDER_SLACK - load) / w
        } else {
            (if reaches(load, bound, 0.0) { -1.0 } else { 1.0 }) * f64::INFINITY
        }
    }

    /// The integer thresholds may trigger an early check, never a late one.
    /// Only the full comparison can set a mark.
    pub(super) fn near(&self, mark: f64, held: (f64, f64)) -> f64 {
        if mark.is_infinite() {
            return mark;
        }
        let (load, bound, _) = self.sides(mark, held, 0.0);
        let early = (bound.abs() + load.abs()) * (SLACK - 1.0);
        let near = (bound * UNDER_SLACK - load - early) / self.each();
        if near.is_nan() {
            f64::NEG_INFINITY
        } else {
            near
        }
    }

    #[inline(always)]
    pub(super) fn is_back(
        &self,
        marks: (f64, f64),
        held: (f64, f64),
        added: f64,
        beside: f64,
    ) -> bool {
        let (over, back) = marks;
        let (load, mark, _) = self.own_sides(back, held, added);
        let (at, bound, _) = self.own_sides(over, held, added);
        // Adding a tiny ceiling to a large released part may round back to that part.
        let covered = beside > 0.0 && bound > 0.0 && at <= beside;
        fits(load, mark, beside) && (under(at, bound, beside) || covered)
    }

    /// Apply the transition that actually won the exchange, even if another writer followed.
    /// Returns whether an enforced queue pool gained free room past its turns out.
    pub(super) fn moved(&self, pool: usize, was: u64, is: u64) -> bool {
        let mut gained = false;
        if self.enforced_queue_pools() & (1 << pool) != 0 && (was ^ is) & self.queue_rules != 0 {
            let room = &self.pools[pool];
            let free = room.free.iter().enumerate();
            for (level, free) in free.take(self.hold.entries.levels()) {
                let free_at = |word| has_room(word & self.queue_rules, level);
                let (had, has) = (free_at(was), free_at(is));
                if had != has {
                    let prev = free.fetch_add(i32::from(has) - i32::from(had), SeqCst);
                    if has && i64::from(prev) <= i64::from(room.turns_out.load(SeqCst)) {
                        gained = true;
                    }
                }
            }
        }
        self.moved_counted(pool, was, is);
        gained
    }

    pub(super) fn moved_over(&self, was: u64, is: u64) {
        if !self.takes_ends {
            return;
        }
        let on = |w: u64| i32::from(w & RETIRED == 0 && w & OVER_MASK != 0);
        if on(is) != on(was) {
            self.owes.1.fetch_add(on(is) - on(was), SeqCst);
        }
    }

    fn add_free(&self, pool: usize, level: usize, by: i32) {
        self.pools[pool].free[level].fetch_add(by, SeqCst);
    }

    fn moved_counted(&self, pool: usize, was: u64, is: u64) {
        let turned = |was: bool, is: bool, count: &AtomicU32| {
            if was && !is {
                count.fetch_sub(1, SeqCst);
            } else if is && !was {
                count.fetch_add(1, SeqCst);
            }
        };
        for (at, (rule, counted)) in self.limits().enumerate() {
            if rule.pool == pool {
                let bit = NOT_READY | uncounted_bit(at);
                turned(was & bit == 0, is & bit == 0, counted);
            }
        }
    }
}

/// Defers `+free` deltas produced by clearing CAS transitions in [`Since::stabilize`]
/// until the follow-up re-cross finishes, and absorbs matching `-free` deltas from
/// re-crosses or subsequent set transitions so `PoolRoom::free` never transiently
/// exceeds its true count and a self-canceling re-cross does not spuriously dip
/// `free` or close the latch, while guaranteeing every remaining delta is flushed on
/// drop.
struct PendingFree<'a> {
    load_limits: &'a LoadLimits,
    pool: usize,
    deltas: [i32; BandEntries::LEVELS],
    any: bool,
}

impl<'a> PendingFree<'a> {
    #[inline]
    fn new(load_limits: &'a LoadLimits, pool: usize) -> Self {
        Self {
            load_limits,
            pool,
            deltas: [0; BandEntries::LEVELS],
            any: false,
        }
    }

    fn defer(&mut self, mid: u64, next: u64) {
        let queue_rules = self.load_limits.queue_rules;
        if self.load_limits.enforced_queue_pools() & (1 << self.pool) == 0
            || (mid ^ next) & queue_rules == 0
        {
            return;
        }
        for level in 0..self.load_limits.hold.entries.levels() {
            let had = has_room(mid & queue_rules, level);
            let has = has_room(next & queue_rules, level);
            let delta = i32::from(has) - i32::from(had);
            if delta != 0 {
                self.deltas[level] += delta;
                self.any = true;
            }
        }
    }

    /// Applies a closing transition `(was, is)` (`is = was | added`), cancelling
    /// any `-free` delta against a previously deferred `+free` at the same level
    /// before touching `PoolRoom::free`. Returns whether any level's published
    /// `free` count actually decreased and needs [`LoadLimits::close`].
    fn apply_closing(&mut self, was: u64, is: u64) -> bool {
        let mut decreased = false;
        let queue_rules = self.load_limits.queue_rules;
        if self.load_limits.enforced_queue_pools() & (1 << self.pool) != 0
            && (was ^ is) & queue_rules != 0
        {
            let levels = self.load_limits.hold.entries.levels();
            for (level, deferred) in self.deltas.iter_mut().enumerate().take(levels) {
                let had = has_room(was & queue_rules, level);
                let has = has_room(is & queue_rules, level);
                let delta = i32::from(has) - i32::from(had);
                if delta < 0 {
                    let cancel = (*deferred).min(-delta);
                    *deferred -= cancel;
                    let rem = delta + cancel;
                    if rem != 0 {
                        self.load_limits.add_free(self.pool, level, rem);
                        decreased = true;
                    }
                } else if delta > 0 {
                    *deferred += delta;
                    self.any = true;
                }
            }
        }
        self.load_limits.moved_counted(self.pool, was, is);
        decreased
    }

    fn flush(mut self) -> bool {
        self.apply()
    }

    fn apply(&mut self) -> bool {
        if !self.any {
            return false;
        }
        self.any = false;
        let mut restored = false;
        for (level, delta) in self
            .deltas
            .iter_mut()
            .enumerate()
            .take(self.load_limits.hold.entries.levels())
        {
            let amount = std::mem::replace(delta, 0);
            if amount != 0 {
                self.load_limits.add_free(self.pool, level, amount);
                if amount > 0 {
                    restored = true;
                }
            }
        }
        restored
    }
}

impl Drop for PendingFree<'_> {
    fn drop(&mut self) {
        if self.apply() {
            self.load_limits.latched();
            self.load_limits.owe();
        }
    }
}

/// Result of one lock-free CAS step in [`Since::rejudged_step`].
#[derive(Clone, Copy, Debug)]
struct RecheckStep {
    cleared: u64,
    added: u64,
    deferred: bool,
}

impl Since {
    pub(super) fn memberships(&self, (worker, rank): (WorkerId, u16)) -> usize {
        let (id, first, ranks) = self.worker;
        if id == worker && rank >= first && rank - first < ranks {
            self.memberships.load(SeqCst)
        } else {
            0
        }
    }

    pub(super) fn stands_in(&self, load_limits: &Arc<LoadLimits>, pool: usize) -> bool {
        self.pool == pool && Arc::ptr_eq(&self.load_limits, load_limits)
    }

    #[inline(always)]
    pub(super) fn picked(&self, part: Part, left: i64) {
        if self.is_retired() {
            self.flush_parked_runtime();
        }
        self.load.on.add(part, left);
        if self.load.live_worker.is_some() {
            self.load.add_unsent(1);
        }
        if self.unobservable {
            self.judged_unobservable(part, left, false);
        } else {
            self.judged();
        }
    }

    #[inline(always)]
    pub(super) fn picked_in_flight(&self) {
        if self.load.live_worker.is_some() {
            if self.is_retired() {
                self.flush_parked_runtime();
            }
            self.load.add_unsent(1);
            if self.unobservable {
                self.judged_unobservable(Part::default(), 0, true);
            } else {
                self.judged();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn judged_unobservable(&self, part: Part, left: i64, in_flight_only: bool) {
        struct UndoOnUnwind<'a> {
            since: &'a Since,
            part: Part,
            left: i64,
            in_flight_only: bool,
            armed: bool,
        }
        impl Drop for UndoOnUnwind<'_> {
            fn drop(&mut self) {
                if self.armed && self.in_flight_only {
                    self.since.unpicked_in_flight(true, false);
                } else if self.armed {
                    self.since
                        .unpicked_without_rejudge(self.part, self.left, true);
                }
            }
        }
        let mut rollback = UndoOnUnwind {
            since: self,
            part,
            left,
            in_flight_only,
            armed: true,
        };
        self.judged();
        rollback.armed = false;
    }

    #[inline(always)]
    pub(super) fn sent(&self, part: Part, left: i64) {
        if self.is_retired() {
            self.flush_parked_runtime();
        }
        self.load.on.add(part, left);
        self.load.sent.add(part, left);
        self.judged();
    }

    #[inline(always)]
    pub(super) fn went(&self, booked: (Part, i64), sent: (Part, i64)) {
        if booked.0.tokens != sent.0.tokens || booked.1 != sent.1 {
            self.moved_by(booked, sent);
        } else {
            self.load.sent.add(sent.0, sent.1);
            self.mark_sizing_dirty();
            #[cfg(test)]
            super::tests::run_the_room_step();
            if self.load.room_lock.is_some() && self.load_limits.takes_ends {
                self.refreshed_room();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn refreshed_room(&self) {
        if self.load.over.load(SeqCst) & OVER_MASK != 0 {
            self.rejudged();
        } else {
            let _ = self.publish_request_room();
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn moved_by(&self, booked: (Part, i64), sent: (Part, i64)) {
        if self.is_retired() {
            self.flush_parked_runtime();
        }
        let tokens = i64::from(sent.0.tokens) - i64::from(booked.0.tokens);
        self.load.on.shift(tokens, sent.1 - booked.1);
        self.load.sent.add(sent.0, sent.1);
        self.rejudged();
    }

    #[inline(always)]
    pub(super) fn left_of(&self, part: Part, held: Option<u32>) -> i64 {
        if self.pool == 0 && !self.load_limits.sized() {
            return i64::from(part.tokens);
        }
        let sized = |_: &u32| self.pool == 0 && self.load_limits.sized();
        let left = held.filter(sized);
        i64::from(left.map_or(0, |held| self.load_limits.left(part.tokens, held)))
    }

    pub(super) fn unpicked(&self, part: Part, left: i64, release_in_flight: bool) {
        if self.is_retired() {
            self.flush_parked_runtime();
        }
        self.load.on.less(one(part, left));
        if release_in_flight && self.load.live_worker.is_some() {
            self.load.add_unsent(-1);
        }
        self.rejudged();
    }

    /// Unwind-safe for non-`load()` rollback: uses only atomics and marks unobservable
    /// capacity stale.
    pub(super) fn unpicked_without_rejudge(&self, part: Part, left: i64, release_in_flight: bool) {
        self.load.on.less(one(part, left));
        if release_in_flight && self.load.live_worker.is_some() {
            self.load.add_unsent(-1);
        }
        self.load_limits.mark_unobservable_stale();
        self.mark_sizing_dirty();
    }

    pub(super) fn unpicked_in_flight(&self, release_in_flight: bool, rejudge: bool) {
        if !release_in_flight || self.load.live_worker.is_none() {
            return;
        }
        if rejudge && self.is_retired() {
            self.flush_parked_runtime();
        }
        self.load.add_unsent(-1);
        if rejudge {
            self.rejudged();
        } else {
            self.load_limits.mark_unobservable_stale();
            self.mark_sizing_dirty();
        }
    }

    #[inline(always)]
    pub(super) fn mark_sizing_dirty(&self) {
        let slot = self.sizing_slot.load(Acquire);
        if slot != super::sizing::NO_SLOT {
            if let Some(sizing) = self.load_limits.sizing(self.pool) {
                sizing.mark_dirty(slot);
            }
        }
    }

    /// A pick adds before reading the thresholds. A restate publishes the complete
    /// thresholds before reading the tally. Sequential consistency forces one to see
    /// the other's write.
    ///
    /// On a live `candidate.in_flight` member, newly published overload marks are
    /// revalidated against current live load in [`Self::stabilize`]: `+free`
    /// deltas from clearing CAS transitions are held until the follow-up
    /// re-cross finishes so concurrent increments cannot observe transient free
    /// capacity, newly set CAS marks are also revalidated, and the net bitmask
    /// of cleared bits across iterations determines whether the latch opens and
    /// owes a wake.
    #[inline(always)]
    pub(super) fn judged(&self) -> bool {
        self.judged_with(true)
    }

    #[inline(always)]
    fn judged_with(&self, publish: bool) -> bool {
        if self.is_retired() {
            self.rejudge_retired();
            if self.is_retired() {
                return false;
            }
        }
        if self.load.on.past(&self.load.near) || self.load.in_flight_past_near() {
            let newly_set = self.crossed();
            if newly_set != 0 && (self.load.live_worker.is_some() || self.has_sends()) {
                return self.stabilize(false);
            }
        }
        if publish && self.load.room_lock.is_some() {
            return self.publish_request_room();
        }
        self.mark_sizing_dirty();
        false
    }

    pub(super) fn store_rooms(&self, rooms: &Rooms) -> bool {
        let mut up = false;
        for ((rule, st), src) in self.load_limits.readings(&self.load).zip(rooms) {
            if let (true, Some(dst)) = (rule.pool == self.pool, st.room.as_deref()) {
                dst.iter().zip(src).for_each(|(s, &v)| {
                    up |= v > f64::from_bits(s.load(Relaxed));
                    s.store(v.to_bits(), Release);
                });
            }
        }
        up
    }

    pub(super) fn invalidate_rooms(&self) {
        self.store_rooms(&[[f64::NEG_INFINITY; BandEntries::LEVELS]; super::put_out::RULES]);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn publish_request_room(&self) -> bool {
        let Some(lock) = self.load.room_lock.as_deref() else {
            return false;
        };
        let mut deferred = DeferredPanics::default();
        let guard = lock.lock();
        let (limits, entries) = (&*self.load_limits, &self.load_limits.hold.entries);
        loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                if self.load.leave_to_restate(turn) {
                    self.invalidate_rooms();
                    self.mark_sizing_dirty();
                    return false;
                }
                continue;
            }
            let over = self.load.over.load(SeqCst);
            let mut rooms = [[f64::INFINITY; BandEntries::LEVELS]; super::put_out::RULES];
            let mut reads_full = false;
            for (at, ((rule, stated), row)) in
                limits.readings(&self.load).zip(&mut rooms).enumerate()
            {
                let (held, cap) = stated.read();
                let skip = rule.pool != self.pool
                    || stated.room.is_none()
                    || cap.is_infinite()
                    || over & uncounted_bit(at) != 0;
                if skip || limits.counts_nothing(rule) {
                    continue;
                }
                let live = if rule.reads_sends() {
                    rule.live_with(&self.load, turn, held, stated, Some(&mut deferred), 0)
                } else {
                    (held, 0.0)
                };
                if live.1 == f64::INFINITY {
                    reads_full = true;
                }
                for (lvl, slot) in row[..entries.levels()].iter_mut().enumerate() {
                    *slot = limits.room_of(rule.marks(entries, lvl, cap).0, live.0, live.1);
                }
            }
            if self.load.restating.load(SeqCst) != turn {
                continue;
            }
            if self.load.load_panicked.load(SeqCst) {
                drop(guard);
                return self.stabilize(false);
            }
            let raised = self.store_rooms(&rooms);
            self.mark_sizing_dirty();
            return raised
                && !reads_full
                && over & (NOT_READY | RETIRED) == 0
                && limits.resized(self.pool);
        }
    }

    pub(super) fn has_sends(&self) -> bool {
        self.load.sent.read() != (0, 0, 0)
            || self.load.stated.iter().any(|s| s.sends.load(SeqCst) != 0)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn crossed(&self) -> u64 {
        self.crossed_with_pending(None)
    }

    #[cold]
    #[inline(never)]
    fn crossed_with_pending(&self, pending: Option<&mut PendingFree<'_>>) -> u64 {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut marks = 0;
        let rules = load_limits.readings(&self.load);
        for (at, (rule, stated)) in rules.enumerate() {
            if rule.pool != self.pool || !rule.reads_sends() {
                continue;
            }
            // Read the stated part first. A restate drains the tally before publishing it.
            let turn = self.load.restating.load(SeqCst);
            let (held, cap) = stated.read();
            #[cfg(test)]
            super::tests::run_the_crossing_step();
            let (held, added) = rule.live(&self.load, turn, held, stated);
            for level in 0..entries.levels() {
                if load_limits.reaches(rule.marks(entries, level, cap).0, held, added) {
                    marks |= over_bit(at, level);
                }
            }
        }
        // Rules read before load_panicked latched saw live load, not full: mark every finite limit.
        // Match read_in_flight on expired Weak (no stabilize spin) without dropping worker Arc.
        if self.load.load_panicked.load(SeqCst)
            && observe_liveness(
                self.load
                    .live_worker
                    .as_ref()
                    .is_some_and(|worker| worker.strong_count() != 0),
            )
        {
            for (at, (rule, stated)) in load_limits.readings(&self.load).enumerate() {
                if rule.pool == self.pool
                    && rule.terms.in_flight != 0.0
                    && stated.read().1.is_finite()
                {
                    marks |= entries.every_level() * over_bit(at, 0);
                }
            }
        }
        if self.load.over.load(SeqCst) & marks == marks {
            return 0;
        }
        let was = self.load.over.fetch_or(marks, SeqCst);
        let newly_set = marks & !was;
        if newly_set == 0 {
            return 0;
        }
        load_limits.moved_over(was, was | marks);
        self.mark_sizing_dirty();
        let should_close = match pending {
            Some(pending) => pending.apply_closing(was, was | marks),
            None => {
                load_limits.moved(self.pool, was, was | marks);
                true
            }
        };
        if should_close {
            load_limits.close(self.pool);
        }
        // Full Dekker fence behind `over.fetch_or(SeqCst)` so any subsequent
        // `Acquire` read of `worker.load()` in `Self::stabilize` is totally
        // ordered against a racing `try_decrement_load(SeqCst)` + `over.load(SeqCst)`.
        fence(SeqCst);
        newly_set
    }

    /// A concurrent send may have seen the old mark and skipped its write; returns whether at least
    /// one overload mark was net-cleared or restored capacity flushed.
    #[cold]
    #[inline(never)]
    pub(super) fn rejudged(&self) -> bool {
        self.stabilize(true)
    }

    /// Rechecks an unobservable `candidate.in_flight` member (no `WorkerRuntime`
    /// observer), serialized under `Admitted::kept`. On a sized pool, only owes
    /// a sizing wake when live `in_flight` actually fell below the last observed
    /// value, avoiding per-request wake passes under a steady backlog.
    #[cold]
    #[inline(never)]
    pub(super) fn recheck_unobservable(&self) -> bool {
        let prev = self.last_unobservable_in_flight.load(SeqCst);
        let cleared = self.stabilize(false);
        let after = self.load.in_flight();
        self.last_unobservable_in_flight.store(after, SeqCst);
        if after == i64::MAX {
            return self.stabilize(false);
        }
        if cleared {
            return true;
        }
        if after < prev {
            return self.load_limits.resized(self.pool);
        }
        false
    }

    pub(super) fn is_retired(&self) -> bool {
        self.load.over.load(SeqCst) & RETIRED != 0
    }

    pub(super) fn flush_parked_runtime(&self) {
        if let Some(obs) = &self.runtime_observer {
            obs.flush_parked();
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn rejudge_retired_with_samples(&self, runtime_loads: &[usize]) {
        if runtime_loads.is_empty() {
            return;
        }
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                if self.load.leave_to_restate(turn) {
                    return;
                }
                continue;
            }
            let was = self.load.over.load(SeqCst);
            if was & RETIRED == 0 {
                return;
            }
            let panicked_before = self.load.load_panicked.load(SeqCst);
            let unsent = self.load.unsent_in_flight.load(SeqCst).max(0);
            let mut next = was;
            for &runtime_load in runtime_loads {
                let in_flight = if panicked_before {
                    i64::MAX
                } else {
                    i64::try_from(runtime_load)
                        .unwrap_or(i64::MAX)
                        .saturating_add(unsent)
                };
                for (at, (rule, stated)) in load_limits.readings(&self.load).enumerate() {
                    if rule.pool != self.pool || !rule.reads_sends() {
                        continue;
                    }
                    let (held, cap) = stated.read();
                    if cap.is_infinite() {
                        continue;
                    }
                    let (held, added) =
                        rule.live_with_in_flight(&self.load, turn, held, stated, in_flight);
                    for level in 0..entries.levels() {
                        let (over, back) = rule.marks(entries, level, cap);
                        let bit = over_bit(at, level);
                        let overloaded = if next & bit != 0 {
                            !load_limits.is_back((over, back), held, added, 0.0)
                        } else {
                            load_limits.reaches(over, held, added)
                        };
                        if overloaded {
                            next |= bit;
                        } else {
                            next &= !bit;
                        }
                    }
                }
            }
            if self.load.restating.load(SeqCst) != turn
                || (!panicked_before && self.load.load_panicked.load(SeqCst))
            {
                continue;
            }
            if next == was {
                if self.load.load_panicked.load(SeqCst) && self.load.over.load(SeqCst) != was {
                    continue;
                }
                return;
            }
            if self
                .load
                .over
                .compare_exchange(was, next, SeqCst, SeqCst)
                .is_ok()
            {
                fence(SeqCst);
                return;
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn rejudge_retired(&self) {
        if let Some(rt) = self
            .runtime_observer
            .as_ref()
            .and_then(|obs| obs.runtime.upgrade())
        {
            self.rejudge_retired_with_samples(&[rt.load()]);
            return;
        }
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                if self.load.leave_to_restate(turn) {
                    return;
                }
                continue;
            }
            let was = self.load.over.load(SeqCst);
            if was & RETIRED == 0 {
                return;
            }
            let panicked_before = self.load.load_panicked.load(SeqCst);
            let mut next = was;
            for (at, (rule, stated)) in load_limits.readings(&self.load).enumerate() {
                if rule.pool != self.pool || !rule.reads_sends() {
                    continue;
                }
                let (held, cap) = stated.read();
                if cap.is_infinite() {
                    continue;
                }
                let (held, added) = rule.live_with(&self.load, turn, held, stated, None, 0);
                for level in 0..entries.levels() {
                    let (over, back) = rule.marks(entries, level, cap);
                    let bit = over_bit(at, level);
                    let overloaded = if was & bit != 0 {
                        !load_limits.is_back((over, back), held, added, 0.0)
                    } else {
                        load_limits.reaches(over, held, added)
                    };
                    if overloaded {
                        next |= bit;
                    } else {
                        next &= !bit;
                    }
                }
            }
            if self.load.restating.load(SeqCst) != turn
                || (!panicked_before && self.load.load_panicked.load(SeqCst))
            {
                continue;
            }
            if next == was {
                if self.load.load_panicked.load(SeqCst) && self.load.over.load(SeqCst) != was {
                    continue;
                }
                return;
            }
            if self
                .load
                .over
                .compare_exchange(was, next, SeqCst, SeqCst)
                .is_ok()
            {
                fence(SeqCst);
            }
        }
    }

    /// Reconciles overload marks on this member until both clearing CAS
    /// transitions (re-crossed before publishing `+free`) and newly added CAS
    /// marks (revalidated on live `candidate.in_flight` members) stabilize.
    #[cold]
    #[inline(never)]
    pub(super) fn stabilize(&self, notify_resized: bool) -> bool {
        if self.is_retired() {
            self.rejudge_retired();
            if self.is_retired() {
                return false;
            }
        }
        let mut deferred = DeferredPanics::default();
        let mut pending = PendingFree::new(&self.load_limits, self.pool);
        let mut net_cleared = 0u64;
        let mut notify = notify_resized;
        let live = self.load.live_worker.is_some() || self.has_sends();
        loop {
            let step = self.rejudged_step(notify, &mut pending, &mut deferred);
            notify = false;
            if step.deferred {
                break;
            }
            net_cleared = (net_cleared | step.cleared) & !step.added;
            let mut recrossed = 0u64;
            if step.cleared != 0
                && (self.load.on.past(&self.load.near) || self.load.in_flight_past_near())
            {
                recrossed = self.crossed_with_pending(Some(&mut pending));
                net_cleared &= !recrossed;
            }
            if !live || (recrossed == 0 && step.added == 0) {
                break;
            }
        }
        let flushed = pending.flush();
        if flushed || net_cleared != 0 {
            self.load_limits.latched();
            self.load_limits.owe();
            return true;
        }
        false
    }

    fn rejudged_step(
        &self,
        notify_resized: bool,
        pending: &mut PendingFree<'_>,
        deferred: &mut DeferredPanics,
    ) -> RecheckStep {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        loop {
            #[cfg(test)]
            super::tests::run_the_room_step();
            let room_guard = self.load.room_lock.as_deref().map(|l| l.lock());
            let turn = self.load.restating.load(SeqCst);
            // A restate under way holds its sends in neither the tally nor what it states.
            if turn & 1 != 0 {
                if self.load.leave_to_restate(turn) {
                    if room_guard.is_some() {
                        self.invalidate_rooms();
                    }
                    self.mark_sizing_dirty();
                    return RecheckStep {
                        cleared: 0,
                        added: 0,
                        deferred: true,
                    };
                }
                drop(room_guard);
                continue;
            }
            let panicked_before = self.load.load_panicked.load(SeqCst);
            let was = self.load.over.load(SeqCst);
            if was & RETIRED != 0 {
                drop(room_guard);
                self.rejudge_retired();
                if self.is_retired() {
                    return RecheckStep {
                        cleared: 0,
                        added: 0,
                        deferred: true,
                    };
                }
                continue;
            }
            let mut next = was;
            let mut rooms = [[f64::INFINITY; BandEntries::LEVELS]; super::put_out::RULES];
            let mut reads_full = false;
            let rules = load_limits.readings(&self.load);
            for (at, ((rule, stated), row)) in rules.zip(&mut rooms).enumerate() {
                let counts = was & uncounted_bit(at) == 0;
                let track = stated.room.is_some() && !load_limits.counts_nothing(rule);
                if rule.pool != self.pool || !counts || (!rule.reads_sends() && !track) {
                    continue;
                }
                let (held, cap) = stated.read();
                let (held, added) = if rule.reads_sends() {
                    rule.live_with(
                        &self.load,
                        turn,
                        held,
                        stated,
                        room_guard.is_some().then_some(&mut *deferred),
                        0,
                    )
                } else {
                    (held, 0.0)
                };
                if cap.is_finite() && added == f64::INFINITY {
                    reads_full = true;
                }
                for (level, slot) in row[..entries.levels()].iter_mut().enumerate() {
                    let (over, back) = rule.marks(entries, level, cap);
                    if track && !cap.is_infinite() {
                        *slot = load_limits.room_of(over, held, added);
                    }
                    if !rule.reads_sends() {
                        continue;
                    }
                    let bit = over_bit(at, level);
                    let overloaded = if was & bit != 0 {
                        !load_limits.is_back((over, back), held, added, 0.0)
                    } else {
                        load_limits.reaches(over, held, added)
                    };
                    if overloaded {
                        next |= bit;
                    } else {
                        next &= !bit;
                    }
                }
            }
            if self.load.restating.load(SeqCst) != turn
                || (!panicked_before && self.load.load_panicked.load(SeqCst))
            {
                // A restate began or load_panicked latched inside the reads: judge again.
                drop(room_guard);
                continue;
            }
            if let Some(_guard) = room_guard {
                if self.store_rooms(&rooms) && was & (NOT_READY | RETIRED) == 0 {
                    self.mark_sizing_dirty();
                    if !reads_full {
                        let _ = load_limits.resized(self.pool);
                    }
                }
            }
            if next == was {
                if self.load.load_panicked.load(SeqCst) {
                    let now = self.load.over.load(SeqCst);
                    if now != was {
                        continue;
                    }
                }
                // A smaller part can let a ticket fit without clearing a mark.
                self.mark_sizing_dirty();
                if notify_resized && !reads_full {
                    let _ = load_limits.resized(self.pool);
                }
                return RecheckStep {
                    cleared: 0,
                    added: 0,
                    deferred: false,
                };
            }
            #[cfg(test)]
            super::tests::run_the_rejudge_step();
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    load_limits.moved_over(was, next);
                    self.mark_sizing_dirty();
                    let added = next & !was;
                    let cleared = was & !next;
                    let mid = was | next;
                    if added != 0 && pending.apply_closing(was, mid) {
                        load_limits.close(self.pool);
                    }
                    if cleared != 0 {
                        pending.defer(mid, next);
                    }
                    // Full Dekker fence behind both set and clear CAS transitions so
                    // the follow-up `worker.load()` (`Acquire`) read is totally
                    // ordered against racing `SeqCst` increments and decrements.
                    fence(SeqCst);
                    return RecheckStep {
                        cleared,
                        added,
                        deferred: false,
                    };
                }
                Err(_) => continue,
            }
        }
    }

    /// Keep marks set or cleared since this restate began, then check any mark
    /// we cleared. Answers `(cleared, gained)`: whether this restate cleared an
    /// overload mark and whether it freed queue room past the turns out (`LoadLimits::moved`).
    pub(super) fn restated(&self, read: u64, is: u64) -> (bool, bool) {
        let mut was = read;
        loop {
            let moved = was ^ read;
            let next = ((is & !moved) | (was & moved)) | (was & RETIRED);
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    self.load_limits.moved_over(was, next);
                    let mut cleared = was & !next & !(UNCOUNTED | UNREPORTED) != 0;
                    let mut gained = false;
                    if was != next {
                        gained = self.load_limits.moved(self.pool, was, next);
                        if cleared {
                            // A send may have seen a mark that the restate just cleared.
                            self.judged_with(false);
                        }
                    }
                    if was != read {
                        // The judgment read the tally before a pick or a clear that ran since.
                        cleared |= self.rejudged();
                    }
                    return (cleared, gained);
                }
                Err(now) => was = now,
            }
        }
    }

    pub(super) fn reactivate(&self) {
        let _turn = Turn::begin(&self.load.restating);
        let _room_guard = self.load.room_lock.as_deref().map(|l| l.lock());
        let mut was = self.load.over.load(SeqCst);
        loop {
            let next = (was & OVER_MASK) | UNCOUNTED | UNREPORTED;
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    self.load_limits.moved_over(was, next);
                    break;
                }
                Err(now) => was = now,
            }
        }
        self.load.near.state((i64::MAX, i64::MAX, i64::MAX));
        for stated in &self.load.stated {
            stated.load.store(0.0_f64.to_bits(), SeqCst);
            stated.sends.store(0.0_f64.to_bits(), SeqCst);
            stated.reported.store(0.0_f64.to_bits(), SeqCst);
            stated.cap.store(f64::INFINITY.to_bits(), SeqCst);
            if let Some(room) = stated.room.as_deref() {
                for slot in room {
                    slot.store(f64::INFINITY.to_bits(), Release);
                }
            }
        }
        self.load.report_at.store(0, SeqCst);
        self.load.load_panicked.store(false, SeqCst);
        self.last_unobservable_in_flight.store(0, SeqCst);
        self.memberships.store(2, SeqCst);
    }

    /// A booking can outlive the worker. A retired member does not count unless reactivated.
    pub(super) fn gone(&self) {
        self.memberships.store(0, SeqCst);
        let slot = self.sizing_slot.swap(super::sizing::NO_SLOT, SeqCst);
        if slot != super::sizing::NO_SLOT {
            if let Some(sizing) = self.load_limits.sizing(self.pool) {
                sizing.unregister(slot, &self.load);
            }
        }
        let was = self.load.over.fetch_or(UNCOUNTED | RETIRED, SeqCst);
        self.load_limits.moved_over(was, was | RETIRED);
        self.load_limits.moved(self.pool, was, was | UNCOUNTED);
    }
}

impl LoadLimitRule {
    pub(super) fn unbound(&self, cap: f64) -> bool {
        cap.is_infinite() && matches!(self.capacity, Some(OwnLimit::RunningWindow))
    }
}

/// Ends a restate's turn on [`super::WorkerLoad::restating`] even if the turn unwinds.
pub(super) struct Turn<'a>(&'a AtomicU32);

impl<'a> Turn<'a> {
    pub(super) fn begin(restating: &'a AtomicU32) -> Self {
        restating.fetch_add(1, SeqCst);
        Self(restating)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, SeqCst);
    }
}

/// Holds [`unread`]'s panic payloads until the enclosing scope releases `room_lock`: a payload's
/// destructor can re-enter the engine (for example via `swept()`) and reacquire `room_lock`.
#[derive(Default)]
pub(super) struct DeferredPanics(Vec<Box<dyn Any + Send>>);

impl Drop for DeferredPanics {
    fn drop(&mut self) {
        while let Some(panic) = self.0.pop() {
            defer_or_release(panic);
        }
    }
}

/// Contains a panic from [`Worker::load`]: latches `panicked` (electing the single logger per
/// failure episode), releases the payload (or queues it in `deferred` while `room_lock` is held),
/// and warns once with the worker's masked address.
#[cold]
#[inline(never)]
pub(super) fn unread(
    worker: &dyn Worker,
    panicked: &AtomicBool,
    panic: Box<dyn Any + Send>,
    mut deferred: Option<&mut DeferredPanics>,
) {
    let first = !panicked.swap(true, SeqCst);
    if let Some(deferred) = deferred.as_deref_mut() {
        deferred.0.push(panic);
    } else {
        defer_or_release(panic);
    }
    if first {
        let log = || {
            warn!(
                worker = %worker.redacted_url(),
                "a worker's load read panicked: it reads as full"
            );
        };
        if let Some(deferred) = deferred {
            if let Err(panic) = catch_unwind(AssertUnwindSafe(log)) {
                deferred.0.push(panic);
            }
        } else {
            defer_contained(log);
        }
    }
}

/// Contains a scrape-only [`Worker::load`] panic without latching admission, marking the scrape
/// pass failed and warning once per failure episode with the worker's masked address.
#[cold]
#[inline(never)]
pub(super) fn usage_unread(worker: &dyn Worker, state: &AtomicU8, panic: Box<dyn Any + Send>) {
    let prev = state.fetch_or(USAGE_WARNED | USAGE_FAILED, Relaxed);
    defer_or_release(panic);
    if prev & USAGE_WARNED == 0 {
        defer_contained(|| {
            warn!(
                worker = %worker.redacted_url(),
                "a worker's load read panicked during a usage scrape: it reports ceiling"
            );
        });
    }
}

/// Runs the step before the `&&` operand drops its temporaries, so a test sees any upgraded `Arc`.
#[inline(always)]
fn observe_liveness(live: bool) -> bool {
    #[cfg(test)]
    super::tests::load_panics::run_the_liveness_step();
    live
}

#[cold]
pub(super) fn warn_of_no_window(admission: &str, rule: &LoadLimitRule, worker: &str) {
    let (role, load_limit) = (rule.role, rule.index);
    warn!(
        %admission,
        %role,
        load_limit,
        %worker,
        "a worker states no running window: it always has capacity under this load limit"
    );
}
