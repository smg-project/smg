//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    any::Any,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            fence, AtomicI64, AtomicU32, AtomicU64,
            Ordering::{Acquire, Relaxed, SeqCst},
        },
        Arc,
    },
    thread,
    time::Instant,
};

use arc_swap::Guard;
use tracing::warn;

use super::{
    fits, has_room, member_among, over_bit, reaches, uncounted_bit, under, Admitted, BandEntries,
    Held, Key, LoadLimitRule, LoadLimits, OwnLimit, Part, Senders, Since, Stated, Tally, Update,
    WorkerLoad, NOT_READY, SLACK, UNCOUNTED, UNDER_SLACK, UNREAD, UNREPORTED,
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
        }
    }

    pub(crate) fn refresh(&self, clock: &DecisionClock, now: Instant) -> bool {
        let at = clock.micros(now);
        let due = |through| through == 0 || at > through;
        if due(self.valid_through.load(Acquire)) {
            let mut kept = self.kept.lock();
            if due(self.valid_through.load(Relaxed)) {
                return self.restated(&mut kept, Update::Refresh, clock, now);
            }
        }
        false
    }
}

impl Held {
    pub(super) fn refresh_until(
        &mut self,
        key: Key,
        now: u64,
        age: u64,
        columns: &[SignalColumn],
        changed: bool,
    ) -> (u64, bool) {
        if !changed && self.valid_through != 0 && now <= self.valid_through {
            return (self.valid_through, false);
        }
        let reopened = self.restate(key, now, age, true);
        let report = self.report.map(|(_, sampled)| sampled.saturating_add(age));
        let signals = ReportSignals::new(self.cells.row(0).unwrap_or_default());
        let ends = columns.iter().filter_map(|column| {
            let cell = column.told(signals)?;
            Some(
                cell.sampled_at_micros
                    .saturating_add(column.max_age_micros()?),
            )
        });
        self.valid_through = ends
            .chain(report)
            .filter(|&end| end >= now)
            .min()
            .unwrap_or(u64::MAX);
        (self.valid_through, reopened)
    }
}

impl WorkerVerdict for Verdicts<'_> {
    fn overloaded(&self, role: Role, key: (WorkerId, u16)) -> Option<bool> {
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
        let mut word = member.load.over.load(SeqCst) & !NOT_READY;
        if word & UNREPORTED != 0 {
            word &= !self.limits.report_rules;
        }
        Some(!has_room(word, self.level))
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
}

impl LoadLimits {
    /// Count local sends at full weight and the rest at the host's share.
    /// For an automatic share of 1/n, multiply both sides by n to keep integral
    /// boundaries exact. No subtraction of nearly equal loads enters the test.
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

    /// Weight of the `reported` term inside [`Self::own_sides`]: `share` under
    /// an explicit fractional share when local sends stand beside the report,
    /// and `1.0` otherwise (whole share, auto-share, or no local sends).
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

    /// An empty local share can take the request that reaches it. Apply the
    /// worker's own ceiling until the host has work there.
    #[inline(always)]
    fn own_sides(&self, mark: f64, held: (f64, f64), added: f64) -> (f64, f64, f64) {
        if mark.is_infinite() || (added == 0.0 && held.1 == 0.0) {
            (held.0, mark, 0.0)
        } else {
            self.sides(mark, held, added)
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

    /// A marked worker must be below the ceiling and at or below the reopen
    /// mark. An eviction puts the released part on the bound's side, without slack.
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
    pub(super) fn moved(&self, pool: usize, was: u64, is: u64) {
        if self.enforced_queue_pools() & (1 << pool) != 0 && (was ^ is) & self.queue_rules != 0 {
            let free = self.pools[pool].free.iter().enumerate();
            for (level, free) in free.take(self.hold.entries.levels()) {
                let free_at = |word| has_room(word & self.queue_rules, level);
                let (had, has) = (free_at(was), free_at(is));
                if had != has {
                    free.fetch_add(i32::from(has) - i32::from(had), SeqCst);
                }
            }
        }
        self.moved_counted(pool, was, is);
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
                let bit = NOT_READY | UNREAD | uncounted_bit(at);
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

impl WorkerLoad {
    /// [`Self::in_flight`], with a panic of the worker's load read caught and returned.
    pub(super) fn try_in_flight(&self) -> thread::Result<i64> {
        catch_unwind(AssertUnwindSafe(|| self.in_flight()))
    }
}

/// A member's live in-flight count for the passes of one restate or recheck. A pass reads it
/// once, so it judges every rule that weighs it by one count. Once a read panics, no pass
/// reads again: each marks the worker [`UNREAD`] and leaves those rules' marks as they are.
pub(super) struct Sampled<'a> {
    load: &'a WorkerLoad,
    count: Option<i64>,
    caught: Option<Box<dyn Any + Send>>,
}

impl<'a> Sampled<'a> {
    pub(super) fn of(load: &'a WorkerLoad) -> Self {
        Self {
            load,
            count: None,
            caught: None,
        }
    }

    /// Begins a pass: its first use reads the count again.
    pub(super) fn begin(&mut self) -> &mut Self {
        self.count = None;
        self
    }

    /// The pass's count, or `None` once a read panicked.
    pub(super) fn get(&mut self) -> Option<i64> {
        if self.count.is_none() && self.caught.is_none() {
            match self.load.try_in_flight() {
                Ok(count) => self.count = Some(count),
                Err(payload) => self.caught = Some(payload),
            }
        }
        self.count
    }

    /// [`Self::get`] as `rule` weighs it: zero under a rule that reads no live count.
    fn weighed_by(&mut self, rule: &LoadLimitRule) -> Option<i64> {
        if rule.terms.in_flight == 0.0 {
            Some(0)
        } else {
            self.get()
        }
    }

    pub(super) fn panicked(&self) -> bool {
        self.caught.is_some()
    }
}

/// A restate's turn on [`WorkerLoad::restating`]: odd from [`Self::begin`] to the drop, which
/// a restate that unwinds reaches too.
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

/// Result of one lock-free CAS step in [`Since::rejudged_step`].
#[derive(Clone, Copy, Debug)]
struct RecheckStep {
    /// Overload bits cleared by this step (their `+free` deltas are held in
    /// `PendingFree` until stabilization completes).
    cleared: u64,
    /// Overload bits newly set by this step (already applied through
    /// `PendingFree::apply_closing`).
    added: u64,
    /// True when an active restate (`restating` odd) was in flight and took over.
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
        self.load.on.add(part, left);
        if self.load.live_worker.is_some() {
            self.load.add_unsent(1);
        }
        if self.unobservable {
            struct UndoOnUnwind<F: FnMut()> {
                undo: F,
                armed: bool,
            }
            impl<F: FnMut()> Drop for UndoOnUnwind<F> {
                fn drop(&mut self) {
                    if self.armed {
                        (self.undo)();
                    }
                }
            }
            let mut rollback = UndoOnUnwind {
                undo: || self.unpicked_without_rejudge(part, left, true),
                armed: true,
            };
            self.judged();
            rollback.armed = false;
        } else {
            self.judged();
        }
    }

    #[inline(always)]
    pub(super) fn sent(&self, part: Part, left: i64) {
        self.load.on.add(part, left);
        self.load.sent.add(part, left);
        self.judged();
    }

    /// Transfer the pick to the send tally. The worker already holds the estimate.
    /// Only a difference in size can change its marks.
    #[inline(always)]
    pub(super) fn went(&self, booked: (Part, i64), sent: (Part, i64)) {
        if booked.0.tokens != sent.0.tokens || booked.1 != sent.1 {
            self.moved_by(booked, sent);
        }
        self.load.sent.add(sent.0, sent.1);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn moved_by(&self, booked: (Part, i64), sent: (Part, i64)) {
        let tokens = i64::from(sent.0.tokens) - i64::from(booked.0.tokens);
        self.load.on.shift(tokens, sent.1 - booked.1);
        self.rejudged();
    }

    #[inline(always)]
    pub(super) fn left_of(&self, part: Part, held: Option<u32>) -> i64 {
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

    /// Unwind-safe variant of [`Self::unpicked`] used during panic rollback:
    /// decrements local tallies using only atomics without calling custom
    /// `Worker::load()`, and marks unobservable capacity stale so the next
    /// successful recheck or restate recomputes marks cleanly.
    pub(super) fn unpicked_without_rejudge(&self, part: Part, left: i64, release_in_flight: bool) {
        self.load.on.less(one(part, left));
        if release_in_flight && self.load.live_worker.is_some() {
            self.load.add_unsent(-1);
        }
        self.load_limits.mark_unobservable_stale();
    }

    /// A pick adds before reading the thresholds. A restate publishes the complete
    /// thresholds before reading the tally. Sequential consistency forces one to see
    /// the other's write.
    ///
    /// On a live `sent.in_flight` member, newly published overload marks are
    /// revalidated against current live load in [`Self::stabilize`]: `+free`
    /// deltas from clearing CAS transitions are held until the follow-up
    /// re-cross finishes so concurrent increments cannot observe transient free
    /// capacity, newly set CAS marks are also revalidated, and the net bitmask
    /// of cleared bits across iterations determines whether the latch opens and
    /// owes a wake.
    #[inline(always)]
    pub(super) fn judged(&self) -> bool {
        if self.load.on.past(&self.load.near) || self.load.in_flight_past_near() {
            let newly_set = self.crossed();
            if newly_set != 0 && self.load.live_worker.is_some() {
                return self.stabilize(false);
            }
        }
        false
    }

    #[cold]
    #[inline(never)]
    pub(super) fn crossed(&self) -> u64 {
        let mut sampled = Sampled::of(&self.load);
        let newly_set = self.crossed_with_pending(None, &mut sampled);
        if sampled.panicked() {
            // The marks stand: judge again without the live count, then resume the unwind.
            self.stabilized(false, sampled);
        }
        newly_set
    }

    #[cold]
    #[inline(never)]
    fn crossed_with_pending(
        &self,
        pending: Option<&mut PendingFree<'_>>,
        sampled: &mut Sampled<'_>,
    ) -> u64 {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut marks = 0;
        sampled.begin();
        let rules = load_limits.readings(&self.load);
        for (at, (rule, stated)) in rules.enumerate() {
            if rule.pool != self.pool || !rule.reads_sends() {
                continue;
            }
            // Read the stated part first. A restate drains the tally before publishing it.
            let (held, cap) = stated.read();
            #[cfg(test)]
            super::tests::run_the_crossing_step();
            let on = self.load.on.read();
            let Some(in_flight) = sampled.weighed_by(rule) else {
                marks |= UNREAD;
                continue;
            };
            let added = rule.added_with(on, in_flight);
            for level in 0..entries.levels() {
                if load_limits.reaches(rule.marks(entries, level, cap).0, held, added) {
                    marks |= over_bit(at, level);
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

    /// Recheck after clearing a mark. A concurrent send may have observed the
    /// old mark and skipped its own write. Answers whether this recheck left at
    /// least one overload mark net-cleared or flushed restored capacity.
    ///
    /// A restate under way holds its sends in neither the tally nor what it
    /// states, so the recheck reads only a worker no restate is moving: it
    /// leaves one under way to recheck the worker at its end
    /// ([`Self::leave_to_restate`]).
    #[cold]
    #[inline(never)]
    pub(super) fn rejudged(&self) -> bool {
        self.stabilized(true, Sampled::of(&self.load))
    }

    /// Rechecks an unobservable `sent.in_flight` member (no `WorkerRuntime`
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
        if cleared {
            return true;
        }
        if after < prev {
            return self.load_limits.resized(self.pool);
        }
        false
    }

    /// Reconciles overload marks on this member until both clearing CAS
    /// transitions (re-crossed before publishing `+free`) and newly added CAS
    /// marks (revalidated on live `sent.in_flight` members) stabilize.
    #[cold]
    #[inline(never)]
    fn stabilize(&self, notify_resized: bool) -> bool {
        self.stabilized(notify_resized, Sampled::of(&self.load))
    }

    /// [`Self::stabilize`] by `sampled`, which the caller's passes may have read. Once a read
    /// panicked, it finishes without the live count and resumes the unwind behind the latch.
    #[cold]
    #[inline(never)]
    pub(super) fn stabilized(&self, notify_resized: bool, mut sampled: Sampled<'_>) -> bool {
        let mut pending = PendingFree::new(&self.load_limits, self.pool);
        let mut net_cleared = 0u64;
        let mut notify = notify_resized;
        let live = self.load.live_worker.is_some();
        loop {
            let step = self.rejudged_step(notify, &mut pending, &mut sampled);
            notify = false;
            if step.deferred {
                break;
            }
            net_cleared = (net_cleared | step.cleared) & !step.added;
            let mut recrossed = 0u64;
            if step.cleared != 0 && self.past_near(&mut sampled) {
                recrossed = self.crossed_with_pending(Some(&mut pending), &mut sampled);
                net_cleared &= !recrossed;
            }
            if !live || (recrossed == 0 && step.added == 0) {
                break;
            }
        }
        let flushed = pending.flush();
        let reopened = flushed || net_cleared != 0;
        if reopened || sampled.panicked() {
            self.load_limits.latched();
            self.load_limits.owe();
        }
        if let Some(payload) = sampled.caught {
            resume_unwind(payload);
        }
        reopened
    }

    /// Whether the tally or a new reading of the live count is past the thresholds: a read
    /// that panicked is.
    fn past_near(&self, sampled: &mut Sampled<'_>) -> bool {
        let near = &self.load.near;
        let live_past = |live| live >= near.requests.load(SeqCst);
        self.load.on.past(near)
            || (self.load.live_worker.is_some() && sampled.begin().get().is_none_or(live_past))
    }

    fn rejudged_step(
        &self,
        notify_resized: bool,
        pending: &mut PendingFree<'_>,
        sampled: &mut Sampled<'_>,
    ) -> RecheckStep {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut was = self.load.over.load(SeqCst);
        loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                if self.leave_to_restate(turn) {
                    return RecheckStep {
                        cleared: 0,
                        added: 0,
                        deferred: true,
                    };
                }
                was = self.load.over.load(SeqCst);
                continue;
            }
            let mut next = was;
            sampled.begin();
            let rules = load_limits.readings(&self.load);
            for (at, (rule, stated)) in rules.enumerate() {
                let counts = was & uncounted_bit(at) == 0;
                if rule.pool != self.pool || !rule.reads_sends() || !counts {
                    continue;
                }
                let (held, cap) = stated.read();
                let on = self.load.on.read();
                let Some(in_flight) = sampled.weighed_by(rule) else {
                    next |= UNREAD;
                    continue;
                };
                let added = rule.added_with(on, in_flight);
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
            if sampled.count.is_some() {
                next &= !UNREAD;
            }
            if self.load.restating.load(SeqCst) != turn {
                // A restate began inside the reads: judge again.
                was = self.load.over.load(SeqCst);
                continue;
            }
            if next == was {
                // A smaller part can let a ticket fit without clearing a mark.
                if notify_resized {
                    let _ = load_limits.resized(self.pool);
                }
                return RecheckStep {
                    cleared: 0,
                    added: 0,
                    deferred: false,
                };
            }
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    let added = next & !was;
                    let cleared = was & !next;
                    let mid = was | next;
                    if added != 0 && pending.apply_closing(was, mid) {
                        load_limits.close(self.pool);
                    }
                    if cleared != 0 {
                        pending.defer(mid, next);
                        if cleared & UNREAD != 0 {
                            load_limits.moved_counted(self.pool, mid, next);
                        }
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
                Err(now) => was = now,
            }
        }
    }

    /// Asks the restate of `turn` to recheck the worker at its end: true
    /// where that restate is still under way, so it will. The ask is
    /// stored ahead of the second read, and the restate takes it behind
    /// its own end.
    fn leave_to_restate(&self, turn: u32) -> bool {
        self.load.rejudge.store(true, SeqCst);
        self.load.restating.load(SeqCst) == turn
    }

    /// Keep marks set or cleared since this restate began, then check any mark
    /// we cleared, by `sampled`. Answers whether this restate cleared an overload or
    /// not-ready mark.
    pub(super) fn restated(&self, read: u64, is: u64, sampled: &mut Sampled<'_>) -> bool {
        let mut was = read;
        loop {
            let moved = was ^ read;
            let next = (is & !moved) | (was & moved);
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    let mut cleared = was & !next & !(UNCOUNTED | UNREPORTED) != 0;
                    if was != next {
                        self.load_limits.moved(self.pool, was, next);
                        // A send may have seen a mark that the restate just cleared.
                        if cleared
                            && self.past_near(sampled)
                            && self.crossed_with_pending(None, sampled) != 0
                            && self.load.live_worker.is_some()
                        {
                            self.stabilize(false);
                        }
                    }
                    if was != read {
                        // The judgment read the tally before a pick or a clear that ran since.
                        cleared |= self.rejudged();
                    }
                    return cleared;
                }
                Err(now) => was = now,
            }
        }
    }

    /// A booking can outlive the worker. A retired member never counts again.
    pub(super) fn gone(&self) {
        self.memberships.store(0, SeqCst);
        let (id, first, _) = self.worker;
        self.load_limits.size_on(self.pool, (id, first), None);
        let was = self.load.over.fetch_or(UNCOUNTED, SeqCst);
        self.load_limits.moved(self.pool, was, was | UNCOUNTED);
    }
}

impl LoadLimitRule {
    pub(super) fn unbound(&self, cap: f64) -> bool {
        cap.is_infinite() && matches!(self.capacity, Some(OwnLimit::RunningWindow))
    }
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
