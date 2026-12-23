//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    any::Any,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            fence, AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
        Arc,
    },
    time::Instant,
};

use arc_swap::Guard;
use parking_lot::ReentrantMutexGuard;
use smg_worker::identity::basic::Worker;
use tracing::warn;

use super::{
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
pub(crate) struct Verdicts<'a> {
    senders: Guard<Arc<Senders>>,
    limits: &'a Arc<LoadLimits>,
    level: usize,
    pools: u8,
    shut: bool,
}

#[derive(Debug)]
pub(crate) struct RequestVerdicts<'a>(Verdicts<'a>, u32, u32);

type Rooms = [[f64; BandEntries::LEVELS]; super::put_out::RULES];

#[derive(Debug)]
pub(crate) enum WorkerVerdicts<'a> {
    Plain(Verdicts<'a>),
    Sized(RequestVerdicts<'a>),
}

impl WorkerVerdicts<'_> {
    #[inline(always)]
    pub(crate) fn as_dyn(&self) -> &dyn WorkerVerdict {
        match self {
            Self::Plain(v) => v,
            Self::Sized(v) => v,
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
        }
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
    fn standing(&self, role: Role, key: (WorkerId, u16)) -> Option<Result<(&Since, usize), ()>> {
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
        Some(
            has_room(word, self.level)
                .then_some((&**member, pool))
                .ok_or(()),
        )
    }
}

impl WorkerVerdict for Verdicts<'_> {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool> {
        self.standing(role, key).map(|s| s.is_err())
    }
}

impl WorkerVerdict for RequestVerdicts<'_> {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool> {
        let Ok((member, pool)) = self.0.standing(role, key)? else {
            return Some(true);
        };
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
                let bit = NOT_READY
                    | uncounted_bit(at)
                    | if rule.reads_report() { UNREPORTED } else { 0 };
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

pub(super) type JudgingGuard<'a> = ReentrantMutexGuard<'a, ()>;

/// Result of one step in [`Since::rejudged_step`].
#[derive(Clone, Copy, Debug)]
struct RecheckStep {
    cleared: u64,
    added: u64,
    deferred: bool,
    in_flight: i64,
    /// True when a finite rule read full, or when deferred to a restate that owes any wake itself.
    reads_full: bool,
    ended: Option<(u32, [f64; super::put_out::RULES])>,
}

#[derive(Clone, Copy)]
enum Stabilize {
    Fit,
    WakeSized,
    Release,
}

#[derive(Clone, Copy)]
enum RoomPublish {
    Done(bool),
    Deferred,
    Panicked,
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
        self.load.on.add(part, left);
        if self.load.live_worker.is_some() {
            self.load.add_unsent(1);
        }
        if self.unobservable {
            self.judged_unobservable(part, left);
        } else {
            self.judged();
        }
    }

    #[cold]
    #[inline(never)]
    fn judged_unobservable(&self, part: Part, left: i64) {
        struct UndoOnUnwind<'a> {
            since: &'a Since,
            part: Part,
            left: i64,
            armed: bool,
        }
        impl Drop for UndoOnUnwind<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.since
                        .unpicked_without_rejudge(self.part, self.left, true);
                }
            }
        }
        let mut rollback = UndoOnUnwind {
            since: self,
            part,
            left,
            armed: true,
        };
        self.judged();
        rollback.armed = false;
    }

    #[inline(always)]
    pub(super) fn sent(&self, part: Part, left: i64) {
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
            if self.load_limits.reads_request() && self.load_limits.takes_ends {
                self.refreshed_room();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn refreshed_room(&self) {
        if self.load.over.load(SeqCst) & OVER_MASK != 0 {
            let _ = self.stabilize_mode(Stabilize::WakeSized);
        } else {
            let _ = self.publish_request_room(false);
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn moved_by(&self, booked: (Part, i64), sent: (Part, i64)) {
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

    #[inline(always)]
    pub(super) fn mark_sizing_dirty(&self) {
        let slot = self.sizing_slot.load(Acquire);
        if slot != super::sizing::NO_SLOT {
            if let Some(sizing) = self.load_limits.sizing(self.pool) {
                sizing.mark_dirty(slot);
            }
        }
    }

    #[inline(always)]
    pub(super) fn refresh_sizing(&self) {
        let slot = self.sizing_slot.load(Acquire);
        if slot != super::sizing::NO_SLOT {
            if let Some(sizing) = self.load_limits.sizing(self.pool) {
                sizing.refresh_owned_slot(slot, &self.load);
            }
        }
    }

    /// A pick adds before reading the thresholds. A restate publishes the complete
    /// thresholds before reading the tally. Sequential consistency forces one to see
    /// the other's write.
    ///
    /// On a live `candidate.in_flight` member, [`Self::stabilize`] revalidates
    /// overload marks against live load: clearing CAS `+free` deltas wait for
    /// the follow-up re-cross so concurrent increments see no transient free
    /// room, newly set CAS marks are revalidated, and enforced queue pools open
    /// and wake when restored room flushes (or signal a sizing wake on a net
    /// clear when not reading full); unenforced pools wake on any net clear.
    #[inline(always)]
    pub(super) fn judged(&self) -> bool {
        self.judged_with(true)
    }

    #[inline(always)]
    fn judged_with(&self, publish: bool) -> bool {
        if self.load.on.past(&self.load.near) || self.load.in_flight_past_near() {
            let newly_set = self.crossed();
            if newly_set != 0 && (self.load.live_worker.is_some() || self.has_sends()) {
                return self.stabilize(false);
            }
        }
        if publish && self.load_limits.reads_request() {
            return self.publish_request_room(false);
        }
        self.mark_sizing_dirty();
        false
    }

    /// Stores newly computed request rooms under `judging`. Returns `(raised, recovered)`:
    /// `raised` for a genuine rise from non-invalidated slots, `recovered` for restoring finite
    /// rooms after [`Self::invalidate_rooms`].
    pub(super) fn store_rooms(&self, rooms: &Rooms, _judging: &JudgingGuard<'_>) -> (bool, bool) {
        let was_invalid = self.rooms_invalid.swap(false, Relaxed);
        let mut up = false;
        for ((rule, st), src) in self.load_limits.readings(&self.load).zip(rooms) {
            if let (true, Some(dst)) = (rule.pool == self.pool, st.room.as_deref()) {
                dst.iter().zip(src).for_each(|(s, &v)| {
                    up |= v > f64::from_bits(s.load(Relaxed));
                    s.store(v.to_bits(), Release);
                });
            }
        }
        (!was_invalid && up, was_invalid && up)
    }

    pub(super) fn invalidate_rooms(&self, judging: &JudgingGuard<'_>) {
        self.store_rooms(
            &[[f64::NEG_INFINITY; BandEntries::LEVELS]; super::put_out::RULES],
            judging,
        );
        self.rooms_invalid.store(true, Relaxed);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn publish_request_room(&self, release: bool) -> bool {
        if !self.load_limits.reads_request() {
            return false;
        }
        let mut deferred = DeferredPanics::default();
        let judging = self.load.judging.lock();
        match self.publish_request_room_in(release, &judging, &mut deferred) {
            RoomPublish::Done(woke) => woke,
            RoomPublish::Deferred => false,
            RoomPublish::Panicked => {
                drop(judging);
                self.stabilize(false)
            }
        }
    }

    fn publish_request_room_in(
        &self,
        release: bool,
        judging: &JudgingGuard<'_>,
        deferred: &mut DeferredPanics,
    ) -> RoomPublish {
        let (limits, entries) = (&*self.load_limits, &self.load_limits.hold.entries);
        loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                let left = if release {
                    self.load.leave_to_restate(turn)
                } else {
                    self.load.leave_fit_to_restate(turn)
                };
                if left {
                    self.invalidate_rooms(judging);
                    self.mark_sizing_dirty();
                    return RoomPublish::Deferred;
                }
                continue;
            }
            let panicked_before = self.load.load_panicked.load(SeqCst);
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
                    rule.live_with(&self.load, turn, held, stated, Some(&mut *deferred))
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
            if !panicked_before && self.load.load_panicked.load(SeqCst) {
                return RoomPublish::Panicked;
            }
            let (raised, recovered) = self.store_rooms(&rooms, judging);
            self.mark_sizing_dirty();
            if !(raised || recovered) || reads_full || !limits.counts_for_release(over) {
                return RoomPublish::Done(false);
            }
            let woke = if raised || (recovered && release) {
                limits.resized(self.pool)
            } else {
                limits.wake_sized(self.pool)
            };
            return RoomPublish::Done(woke);
        }
    }

    /// Handles a send end on an open member under `judging`, so `Held::restate` cannot take
    /// `handled_sends` between sampling and storing. Returns `false` if the caller must fall
    /// back to [`Self::rejudged`].
    #[cold]
    #[inline(never)]
    pub(super) fn release_ended_open(&self) -> bool {
        let mut deferred = DeferredPanics::default();
        let judging = self.load.judging.lock();
        let over = self.load.over.load(SeqCst);
        if over & OVER_MASK != 0
            || self.load.restating.load(SeqCst) & 1 != 0
            || self.load.load_panicked.load(SeqCst)
        {
            return false;
        }
        let sized =
            self.load_limits.sized_pool(self.pool) && self.load_limits.counts_for_release(over);
        let ended = if sized { self.ended_sends() } else { None };
        if sized && ended.is_none() {
            return false;
        }
        if self.load_limits.reads_request() {
            match self.publish_request_room_in(true, &judging, &mut deferred) {
                RoomPublish::Done(_) => {
                    if self.load.load_panicked.load(SeqCst) {
                        return false;
                    }
                }
                RoomPublish::Deferred => return true,
                RoomPublish::Panicked => return false,
            }
        }
        if self.load_limits.counts_for_release(over) {
            self.mark_sizing_dirty();
            self.load_limits.resized(self.pool);
            // Stored behind the release under `judging`: a failed refresh above leaves ends unsaid.
            if let Some(ended) = ended {
                self.store_handled_sends(ended, &judging);
            }
        }
        true
    }

    /// The restate turn and what each rule's ended sends weigh in it. `None` while a restate
    /// is under way, and on a pool that sizes no ticket.
    pub(super) fn ended_sends(&self) -> Option<(u32, [f64; super::put_out::RULES])> {
        let turn = self.load.restating.load(SeqCst);
        if turn & 1 != 0 || !self.load_limits.sized_pool(self.pool) {
            return None;
        }
        let mut ended = [0.0; super::put_out::RULES];
        for (slot, (rule, stated)) in ended.iter_mut().zip(self.load_limits.readings(&self.load)) {
            if rule.pool == self.pool {
                let ((_, sends), _) = stated.read();
                *slot = rule.ended_sends(&self.load, turn, sends).unwrap_or(0.0);
            }
        }
        (self.load.restating.load(SeqCst) == turn).then_some((turn, ended))
    }

    /// Call behind the release that announces `ended`, read ahead of it under `judging`: the
    /// next restate then releases none of these ends again. A sample of an earlier turn is dropped.
    pub(super) fn store_handled_sends(
        &self,
        (turn, ended): (u32, [f64; super::put_out::RULES]),
        _judging: &JudgingGuard<'_>,
    ) {
        if self.handled_sends_turn.load(Relaxed) == turn {
            for (slot, ended) in self.handled_sends.iter().zip(ended) {
                let most = f64::from_bits(slot.load(Relaxed)).max(ended);
                slot.store(most.to_bits(), Relaxed);
            }
        }
    }

    /// What `turn`, the restate turn that just ended, announced; the next turn starts at zero.
    pub(super) fn take_handled_sends(
        &self,
        turn: u32,
        _judging: &JudgingGuard<'_>,
    ) -> [f64; super::put_out::RULES] {
        let mut out = [0.0; super::put_out::RULES];
        let same = self.handled_sends_turn.load(Relaxed) == turn;
        for (dst, slot) in out.iter_mut().zip(&self.handled_sends) {
            let v = f64::from_bits(slot.swap(0, Relaxed));
            if same {
                *dst = v;
            }
        }
        self.handled_sends_turn.store(turn.wrapping_add(2), Relaxed);
        out
    }

    pub(super) fn has_sends(&self) -> bool {
        self.load.sent.read() != (0, 0, 0)
            || self.load.stated.iter().any(|s| s.sends.load(SeqCst) != 0)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn crossed(&self) -> u64 {
        #[cfg(test)]
        super::tests::run_the_wait_step(
            self.load.judging.is_locked() && !self.load.judging.is_owned_by_current_thread(),
        );
        let mut deferred = DeferredPanics::default();
        let _judging = self.load.judging.lock();
        self.crossed_in(None, None, &mut deferred)
    }

    #[cold]
    #[inline(never)]
    fn crossed_in(
        &self,
        pending: Option<&mut PendingFree<'_>>,
        mut sampled: Option<&mut i64>,
        defer: &mut DeferredPanics,
    ) -> u64 {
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
            let sample = rule.live_sampled(&self.load, turn, held, stated, Some(&mut *defer));
            let (held, added) = (sample.held, sample.added);
            if let (Some(out), Some(s)) = (sampled.as_deref_mut(), sample.in_flight) {
                *out = s;
            }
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

    /// A concurrent send may have seen the old mark and skipped its write; returns whether
    /// restored capacity flushed, an unenforced pool net-cleared a mark, or a non-full sized pool
    /// signaled a sizing wake on a net clear.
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
        let prev = prev.min(self.handled_in_flight.swap(i64::MAX, SeqCst));
        let cleared = self.stabilize(false);
        let after = self.load.in_flight();
        self.last_unobservable_in_flight.store(after, SeqCst);
        self.handled_in_flight.fetch_min(after, SeqCst);
        if after == i64::MAX {
            return self.stabilize(false);
        }
        if cleared {
            return true;
        }
        if after < prev
            && self
                .load_limits
                .counts_for_release(self.load.over.load(SeqCst))
        {
            return self.load_limits.resized(self.pool);
        }
        false
    }

    /// Reconciles overload marks on this member until both clearing CAS
    /// transitions (re-crossed before publishing `+free`) and newly added CAS
    /// marks (revalidated on live `candidate.in_flight` members) stabilize.
    #[cold]
    #[inline(never)]
    pub(super) fn stabilize(&self, notify_resized: bool) -> bool {
        let mode = if notify_resized {
            Stabilize::Release
        } else {
            Stabilize::Fit
        };
        self.stabilize_mode(mode)
    }

    #[cold]
    #[inline(never)]
    fn stabilize_mode(&self, mode: Stabilize) -> bool {
        let is_release = matches!(mode, Stabilize::Release);
        #[cfg(test)]
        super::tests::run_the_wait_step(
            self.load.judging.is_locked() && !self.load.judging.is_owned_by_current_thread(),
        );
        let mut panics = DeferredPanics::default();
        let judging = self.load.judging.lock();
        let mut pending = PendingFree::new(&self.load_limits, self.pool);
        let mut net_cleared = 0u64;
        let mut deferred = false;
        let mut sampled = i64::MAX;
        let mut last_ended = None;
        let live = self.load.live_worker.is_some() || self.has_sends();
        let reads_full = loop {
            // Every step keeps the mode: the one that moves no mark tells the waiters, and
            // it ends the loop, so a step that only sets a mark does not use the word up.
            let step = self.rejudged_step(mode, &judging, &mut pending, &mut panics);
            if step.deferred {
                deferred = true;
                break step.reads_full;
            }
            sampled = step.in_flight;
            last_ended = if step.reads_full { None } else { step.ended };
            net_cleared = (net_cleared | step.cleared) & !step.added;
            let mut recrossed = 0u64;
            let mut recheck_panicked = false;
            if step.cleared != 0
                && (self.load.on.past(&self.load.near)
                    || self
                        .load
                        .in_flight_past_near_deferred(&mut panics, &mut sampled))
            {
                recrossed = self.crossed_in(Some(&mut pending), Some(&mut sampled), &mut panics);
                net_cleared &= !recrossed;
                recheck_panicked = !step.reads_full && self.load.load_panicked.load(SeqCst);
            }
            if !live || (recrossed == 0 && step.added == 0 && !recheck_panicked) {
                break step.reads_full;
            }
        };
        let flushed = pending.flush();
        let counts = self
            .load_limits
            .counts_for_release(self.load.over.load(SeqCst));
        if is_release && !deferred && sampled != i64::MAX {
            self.handled_in_flight.fetch_min(sampled, SeqCst);
        }
        let enforced = self.load_limits.enforced_queue_pools() & (1 << self.pool) != 0;
        if flushed || (net_cleared != 0 && !enforced && counts) {
            self.load_limits.latched();
            self.load_limits.owe();
            if is_release {
                if let Some(ended) = last_ended {
                    self.store_handled_sends(ended, &judging);
                }
            }
            return true;
        }
        // A net clear that reopened no level can still let a smaller sized ticket fit.
        if net_cleared != 0 && !reads_full && counts {
            let woke = self.load_limits.resized(self.pool);
            if is_release {
                if let Some(ended) = last_ended {
                    self.store_handled_sends(ended, &judging);
                }
            }
            return woke;
        }
        false
    }

    fn rejudged_step(
        &self,
        mode: Stabilize,
        judging: &JudgingGuard<'_>,
        pending: &mut PendingFree<'_>,
        deferred: &mut DeferredPanics,
    ) -> RecheckStep {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let defer_as_release = matches!(mode, Stabilize::Release);
        let sized_pool = load_limits.sized_pool(self.pool);
        loop {
            #[cfg(test)]
            super::tests::run_the_room_step();
            let turn = self.load.restating.load(SeqCst);
            // A restate under way holds its sends in neither the tally nor what it states.
            if turn & 1 != 0 {
                let left = if defer_as_release {
                    self.load.leave_to_restate(turn)
                } else {
                    self.load.leave_fit_to_restate(turn)
                };
                if left {
                    if load_limits.reads_request() {
                        self.invalidate_rooms(judging);
                    }
                    self.mark_sizing_dirty();
                    return RecheckStep {
                        cleared: 0,
                        added: 0,
                        deferred: true,
                        in_flight: i64::MAX,
                        reads_full: true,
                        ended: None,
                    };
                }
                continue;
            }
            let panicked_before = self.load.load_panicked.load(SeqCst);
            let was = self.load.over.load(SeqCst);
            let mut next = was;
            let mut in_flight = i64::MAX;
            let mut ended = [0.0; super::put_out::RULES];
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
                    let sample =
                        rule.live_sampled(&self.load, turn, held, stated, Some(&mut *deferred));
                    if let Some(s) = sample.in_flight {
                        in_flight = s;
                    }
                    if defer_as_release && sized_pool {
                        ended[at] = sample.ended;
                    }
                    (sample.held, sample.added)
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
                continue;
            }
            let counts = load_limits.counts_for_release(was);
            if load_limits.reads_request() {
                let (raised, recovered) = self.store_rooms(&rooms, judging);
                if (raised || recovered) && counts {
                    self.mark_sizing_dirty();
                    if !reads_full {
                        if raised || (recovered && defer_as_release) {
                            let _ = load_limits.resized(self.pool);
                        } else {
                            let _ = load_limits.wake_sized(self.pool);
                        }
                    }
                }
            }
            let ended =
                (defer_as_release && sized_pool && !reads_full && counts).then_some((turn, ended));
            if next == was {
                if self.load.load_panicked.load(SeqCst)
                    && (!panicked_before || self.load.over.load(SeqCst) != was)
                {
                    continue;
                }
                // A smaller part can let a ticket fit without clearing a mark.
                self.mark_sizing_dirty();
                if !reads_full && counts {
                    match mode {
                        Stabilize::Release => {
                            let _ = load_limits.resized(self.pool);
                            if let Some(ended) = ended {
                                self.store_handled_sends(ended, judging);
                            }
                        }
                        Stabilize::WakeSized => {
                            let _ = load_limits.wake_sized(self.pool);
                        }
                        Stabilize::Fit => {}
                    }
                }
                return RecheckStep {
                    cleared: 0,
                    added: 0,
                    deferred: false,
                    in_flight,
                    reads_full,
                    ended,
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
                        in_flight,
                        reads_full,
                        ended,
                    };
                }
                Err(_) => continue,
            }
        }
    }

    /// Keep marks set or cleared since this restate began, then check any mark
    /// we cleared. Returns `(released, gained)`: whether a cleared overload mark
    /// released room ([`LoadLimits::counts_for_release`]) and whether an enforced
    /// queue level gained room past its turns out (`LoadLimits::moved`).
    pub(super) fn restated(&self, read: u64, is: u64) -> (bool, bool) {
        let mut was = read;
        let l = &*self.load_limits;
        let en = l.enforced_queue_pools() & (1 << self.pool) != 0;
        let queue_over = if en {
            l.queue_rules & OVER_MASK
        } else {
            OVER_MASK
        };
        loop {
            let moved = was ^ read;
            let next = ((is & !moved) | (was & moved)) | (was & RETIRED);
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    self.load_limits.moved_over(was, next);
                    let cleared_over = was & !next & queue_over != 0;
                    let mut cleared = cleared_over && l.counts_for_release(next);
                    let mut gained = false;
                    if was != next {
                        gained = self.load_limits.moved(self.pool, was, next)
                            && l.counts_for_release(next);
                        if was & !next & OVER_MASK != 0 {
                            // A send may have seen a mark that the restate just cleared.
                            self.judged_with(false);
                        }
                    }
                    if was != read {
                        // The judgment read the tally before a pick or a clear that ran since.
                        cleared |= self.stabilize(read & !was != 0);
                    }
                    return (cleared, gained);
                }
                Err(now) => was = now,
            }
        }
    }

    pub(super) fn reactivate(&self) {
        let _judging = self.load.judging.lock();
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
        self.rooms_invalid.store(false, Relaxed);
        self.load.report_at.store(0, SeqCst);
        self.load.load_panicked.store(false, SeqCst);
        self.load.rejudge_release.store(false, SeqCst);
        self.last_unobservable_in_flight.store(0, SeqCst);
        self.handled_in_flight.store(i64::MAX, SeqCst);
        self.handled_sends_turn
            .store(self.load.restating.load(SeqCst), Relaxed);
        for slot in &self.handled_sends {
            slot.store(0, Relaxed);
        }
        self.load.over.store(UNCOUNTED | UNREPORTED, SeqCst);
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

/// Holds [`unread`]'s panic payloads until `judging` is released so a destructor can re-enter.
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
/// failure episode), releases the payload (or queues it in `deferred` while `judging` is held),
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
