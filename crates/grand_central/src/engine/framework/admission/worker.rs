//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    any::Any,
    hint,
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
use parking_lot::MutexGuard;
use smg_worker::identity::basic::Worker;
use tracing::warn;

use super::{
    defer_contained, defer_or_release, fits, has_room, member_among, over_bit, reaches,
    uncounted_bit, under, Admitted, BandEntries, CreditWindow, DeferredPayloads, Held, Key,
    LiveReading, LoadDefer, LoadLimitRule, LoadLimits, OwnLimit, Part, Senders, SentTally, Since,
    SlotOwner, Stated, Tally, Update, NOT_READY, OVER, OVER_MASK, RETIRED, SLACK, UNCOUNTED,
    UNDER_SLACK, UNREPORTED, USAGE_FAILED, USAGE_WARNED,
};
use crate::{
    engine::{
        records::{DecisionClock, WorkerVerdict},
        view::{Role, WorkerId},
    },
    load::{ReportSignals, SignalColumn},
    tracking::DispatchCredit,
};

#[derive(Debug)]
pub(crate) struct Verdicts<'a> {
    senders: Guard<Arc<Senders>>,
    limits: &'a Arc<LoadLimits>,
    blocked: u64,
    level: u8,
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
        let (level, blocked) = match band {
            None => (0_u8, (UNCOUNTED & !NOT_READY) | OVER),
            Some(band) => {
                let level = limits.hold.entries.level_of(band);
                (level as u8, (UNCOUNTED & !NOT_READY) | (OVER << level))
            }
        };
        Verdicts {
            senders: self.senders.load(),
            limits,
            blocked,
            level,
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
        let member = &**member_among(&self.senders, self.limits, pool, key)?;
        if member.memberships.load(SeqCst) == 0 {
            return None;
        }
        if self.shut && self.limits.queue_pools & (1 << pool) != 0 {
            return Some(Err(()));
        }
        let mut word = member.load.over.load(SeqCst);
        if word & UNREPORTED != 0 {
            word &= !self.limits.report_rules;
        }
        Some(
            (word & self.blocked == 0)
                .then_some((member, pool))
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
                        && !rule.room_for(usize::from(self.0.level), st, (self.1, self.2))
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

    #[inline(always)]
    pub(super) fn add_past(&self, part: Part, left: i64, near: &Self) -> bool {
        self.requests.fetch_add(1, SeqCst);
        #[cfg(test)]
        super::tests::run_the_tally_add_step();
        if part.tokens != 0 {
            self.tokens.fetch_add(i64::from(part.tokens), SeqCst);
        }
        if left != 0 {
            self.left.fetch_add(left, SeqCst);
        }
        self.past(near)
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

impl SentTally {
    #[inline(always)]
    pub(super) fn add_locked(
        &self,
        _owner: &MutexGuard<'_, Option<SlotOwner>>,
        part: Part,
        left: i64,
    ) {
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        self.requests
            .store(self.requests.load(Relaxed) + 1, Relaxed);
        self.tokens
            .store(self.tokens.load(Relaxed) + i64::from(part.tokens), Relaxed);
        self.left.store(self.left.load(Relaxed) + left, Relaxed);
        #[cfg(test)]
        super::tests::run_the_sent_tally_step();
        self.seq.store(s.wrapping_add(2), SeqCst);
    }

    pub(super) fn take_locked(
        &self,
        _owner: &MutexGuard<'_, Option<SlotOwner>>,
    ) -> (i64, i64, i64) {
        let r = self.requests.load(Relaxed);
        let t = self.tokens.load(Relaxed);
        let l = self.left.load(Relaxed);
        if r == 0 && t == 0 && l == 0 {
            return (0, 0, 0);
        }
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        self.requests.store(0, Relaxed);
        self.tokens.store(0, Relaxed);
        self.left.store(0, Relaxed);
        self.seq.store(s.wrapping_add(2), SeqCst);
        (r, t, l)
    }

    #[inline(always)]
    pub(super) fn read(&self) -> (i64, i64, i64) {
        loop {
            let s = self.seq.load(SeqCst);
            if s & 1 != 0 {
                hint::spin_loop();
                continue;
            }
            let r = self.requests.load(Relaxed);
            let t = self.tokens.load(Relaxed);
            let l = self.left.load(Relaxed);
            fence(Acquire);
            if self.seq.load(Relaxed) == s {
                return (r, t, l);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn request_count(&self) -> i64 {
        self.read().0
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
    #[inline(always)]
    pub(super) fn owns_slot(&self) -> bool {
        self.load.generation.load(Acquire) == self.load_limits.generation
    }

    #[cold]
    #[inline(never)]
    pub(super) fn owner_slow(&self) -> Option<Arc<Self>> {
        self.load
            .owner
            .lock()
            .as_ref()
            .and_then(|(w, _)| w.upgrade())
    }

    #[cold]
    #[inline(never)]
    fn rejudge_owner(&self, allow_new_marks: bool) {
        if let Some(owner) = self.owner_slow() {
            owner.stabilize(true, allow_new_marks);
        }
    }

    #[inline(always)]
    pub(super) fn recheck_owner(&self) {
        if self.load.generation.load(SeqCst) != self.load_limits.generation {
            self.rejudge_owner(true);
        }
    }

    #[inline(always)]
    pub(super) fn recheck_owner_marks(&self) {
        if self.load.generation.load(SeqCst) != self.load_limits.generation {
            self.rejudge_owner(false);
        }
    }

    pub(super) fn rejudge_slot(&self) {
        self.rejudge_slot_with(true);
    }

    pub(super) fn recheck_slot(&self) {
        self.rejudge_slot_with(false);
    }

    fn rejudge_slot_with(&self, allow_new_marks: bool) {
        if self.owns_slot() {
            self.stabilize(true, allow_new_marks);
            if self.load.generation.load(SeqCst) != self.load_limits.generation {
                self.rejudge_owner(allow_new_marks);
            }
        } else if let Some(owner) = self.owner_slow() {
            owner.stabilize(true, allow_new_marks);
            if owner.load.generation.load(SeqCst) != owner.load_limits.generation {
                owner.rejudge_owner(allow_new_marks);
            }
        }
    }

    #[inline(always)]
    pub(super) fn covers(&self, (worker, rank): (WorkerId, u16)) -> bool {
        let (id, first, ranks) = self.worker;
        id == worker && rank >= first && rank - first < ranks
    }

    pub(super) fn memberships(&self, target: (WorkerId, u16)) -> usize {
        if self.covers(target) {
            self.memberships.load(SeqCst)
        } else {
            0
        }
    }

    pub(super) fn stands_in(&self, load_limits: &Arc<LoadLimits>, pool: usize) -> bool {
        self.pool == pool && Arc::ptr_eq(&self.load_limits, load_limits)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn picked_slow(&self, part: Part, left: i64) -> Option<Option<Arc<Self>>> {
        let owner = {
            let guard = self.load.owner.lock();
            let (weak, _) = guard.as_ref()?;
            let Some(owner) = weak.upgrade() else {
                self.load.on.add(part, left);
                if self.pool == 0 {
                    self.load.add_unsent(1);
                }
                return Some(None);
            };
            owner
        };
        if owner.pool == 0 {
            owner.picked_as_owner::<0>(part, left);
        } else {
            owner.picked_as_owner::<1>(part, left);
        }
        Some(Some(owner))
    }

    #[inline(always)]
    pub(super) fn picked_as_owner<const POOL: usize>(&self, part: Part, left: i64) {
        let load = &*self.load;
        let slot = &*load.slot;
        let past = slot.on.add_past(part, left, &load.near);
        if POOL == 0 {
            load.add_unsent(1);
        }
        if load.live_worker.is_some() {
            self.judged_or_undone(part, left);
        } else {
            if past {
                self.judged_past();
            } else if load.room_lock.is_some() {
                let _ = self.publish_request_room();
            } else {
                self.mark_sizing_dirty();
            }
            if slot.generation.load(SeqCst) != self.load_limits.generation {
                self.rejudge_owner(true);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn judged_past(&self) {
        let newly_set = self.crossed();
        let has_prov = self.load.provisional.load(SeqCst) != 0;
        if (newly_set != 0 && self.has_sends()) || has_prov {
            let _ = self.stabilize(false, true);
            return;
        }
        if self.load.room_lock.is_some() {
            let _ = self.publish_request_room();
            return;
        }
        self.mark_sizing_dirty();
    }

    #[inline(never)]
    fn judged_or_undone(&self, part: Part, left: i64) {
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
        self.recheck_owner();
        rollback.armed = false;
    }

    #[inline(always)]
    pub(super) fn sent_since(
        &self,
        rank: u16,
        part: Part,
        held: Option<u32>,
        window: CreditWindow<'_>,
    ) {
        if !self.owns_slot() {
            return self.sent_slow(rank, part, held, window);
        }
        self.sent_as_owner(rank, part, held, window);
    }

    #[inline(always)]
    fn sent_as_owner(&self, rank: u16, part: Part, held: Option<u32>, window: CreditWindow<'_>) {
        let left = self.left_of(part, held);
        let covered = {
            let owner = self.load.owner.lock();
            if self.load.generation.load(SeqCst) != self.load_limits.generation {
                drop(owner);
                return self.sent_slow(rank, part, held, window);
            }
            if self.all_dispatch_credits_covered(rank, window) {
                true
            } else {
                let overlap = self.send_may_overlap(rank, window);
                if overlap {
                    self.load.dup_epoch.fetch_add(1, SeqCst);
                    self.load.overlapped.add(part, left);
                    self.load.on.add(part, left);
                    self.load.dup_epoch.fetch_add(1, SeqCst);
                } else {
                    self.load.on.add(part, left);
                }
                #[cfg(test)]
                super::tests::run_the_sent_add_step();
                self.load.sent.add_locked(&owner, part, left);
                false
            }
        };
        if covered {
            self.finish_covered_send();
            return;
        }
        self.judged();
        self.recheck_owner();
    }

    #[cold]
    #[inline(never)]
    fn sent_slow(&self, rank: u16, part: Part, held: Option<u32>, window: CreditWindow<'_>) {
        if let Some(owner) = self.owner_slow() {
            owner.sent_as_owner(rank, part, held, window);
        }
    }

    #[cold]
    #[inline(never)]
    fn finish_covered_send(&self) {
        if self.load.load_panicked.load(SeqCst) {
            self.recheck_marks();
        }
        self.load_limits.close(self.pool);
        if self.load.generation.load(SeqCst) != self.load_limits.generation {
            self.rejudge_owner(false);
        }
    }

    #[inline(always)]
    fn send_may_overlap(&self, rank: u16, window: CreditWindow<'_>) -> bool {
        if !window.wrote_any() {
            return false;
        }
        let drained = self.load.restate_drained.load(SeqCst);
        let read = self.load.restate_read.load(SeqCst);
        let reading_credits = self.load.restating.load(SeqCst) & 1 != 0 && drained > read;
        let after_writes = window.after != 0 && drained > window.after;
        let key = (self.worker.0, rank);
        let direct = self.any_dispatch_credit_written(window);
        let copied = !direct && self.any_dispatch_credit_copied(key, window);
        if direct || copied {
            reading_credits || after_writes || self.stated_may_include(rank, window)
        } else {
            false
        }
    }

    fn stated_may_include(&self, rank: u16, window: CreditWindow<'_>) -> bool {
        let offset = rank
            .checked_sub(self.worker.1)
            .filter(|&d| d < self.worker.2)
            .map(usize::from);
        let key = (self.worker.0, rank);
        for (rule, stated) in self.load_limits.readings(&self.load) {
            if rule.pool != self.pool || !rule.reads_dispatch_credits() {
                continue;
            }
            if f64::from_bits(stated.cap.load(SeqCst)).is_infinite() {
                continue;
            }
            let credits = [&rule.sent, &rule.left, &rule.untold];
            for (slot, credit) in credits.into_iter().enumerate() {
                let Some(credit) = credit.as_ref() else {
                    continue;
                };
                if let Some((row_id, seq)) = window.seq_of(credit) {
                    if row_id != 0
                        && offset.is_some_and(|off| {
                            let (read_row, read_seq) = stated.credit_seq.load(off, slot);
                            read_row > row_id || (read_row == row_id && read_seq >= seq)
                        })
                    {
                        return true;
                    }
                } else if window.copied_covers(credit, key) {
                    return true;
                }
            }
        }
        false
    }

    fn any_dispatch_credit_written(&self, window: CreditWindow<'_>) -> bool {
        for (rule, _) in self.load_limits.limits() {
            if rule.pool != self.pool || !rule.reads_dispatch_credits() {
                continue;
            }
            let credits = [&rule.sent, &rule.left, &rule.untold];
            if credits
                .into_iter()
                .any(|credit| credit.as_ref().is_some_and(|c| window.seq_of(c).is_some()))
            {
                return true;
            }
        }
        false
    }

    fn any_dispatch_credit_copied(&self, rank: (WorkerId, u16), window: CreditWindow<'_>) -> bool {
        for (rule, _) in self.load_limits.limits() {
            if rule.pool != self.pool || !rule.reads_dispatch_credits() {
                continue;
            }
            let credits = [&rule.sent, &rule.left, &rule.untold];
            if credits.into_iter().any(|credit| {
                credit
                    .as_ref()
                    .is_some_and(|c| window.copied_covers(c, rank))
            }) {
                return true;
            }
        }
        false
    }

    fn all_dispatch_credits_covered(&self, rank: u16, window: CreditWindow<'_>) -> bool {
        let published = self.load.restate_published.load(SeqCst);
        if published == 0 || !window.wrote_any() {
            return false;
        }
        let after_published = window.after != 0 && published > window.after;
        let settled = published == self.load.restate_drained.load(SeqCst);
        let offset = rank
            .checked_sub(self.worker.1)
            .filter(|&d| d < self.worker.2)
            .map(usize::from);
        let key = (self.worker.0, rank);
        let covers = |credit: &Option<Arc<DispatchCredit>>, stated: &Stated, slot: usize| {
            credit.as_ref().is_some_and(|c| {
                if let Some((row_id, seq)) = window.seq_of(c) {
                    after_published
                        || (row_id != 0
                            && offset.is_some_and(|off| {
                                let (read_row, read_seq) = stated.credit_seq.load(off, slot);
                                read_row > row_id
                                    || (settled && read_row == row_id && read_seq >= seq)
                            }))
                } else {
                    window.copied_covers(c, key)
                }
            })
        };
        let mut any = false;
        for (rule, stated) in self.load_limits.readings(&self.load) {
            if rule.pool != self.pool || !rule.reads_dispatch_credits() {
                continue;
            }
            any = true;
            let whole = rule.terms.sent_requests == 0.0 && rule.terms.sent_tokens == 0.0
                || covers(&rule.sent, stated, 0);
            let left = rule.uncached == 0.0 || covers(&rule.left, stated, 1);
            let untold = covers(&rule.untold, stated, 2);
            if !((whole && left) || untold) {
                return false;
            }
        }
        any
    }

    #[inline(always)]
    pub(super) fn went(
        &self,
        rank: u16,
        booked: (Part, i64),
        sent: (Part, i64),
        (turn_before, window): (Option<u32>, CreditWindow<'_>),
        done: impl FnOnce(),
    ) {
        let restate_moved =
            turn_before.is_some_and(|t| t & 1 != 0 || self.load.restating.load(SeqCst) != t);
        if restate_moved || booked.0.tokens != sent.0.tokens || booked.1 != sent.1 {
            self.went_slow(rank, booked, sent, (turn_before, window), done);
        } else {
            let owner_guard = self.load.owner.lock();
            if turn_before.is_some_and(|t| self.load.restating.load(SeqCst) != t)
                || self.load.generation.load(Relaxed) != self.load_limits.generation
            {
                self.went_moved_locked(owner_guard, rank, booked, sent, window, done);
                return;
            }
            self.load.sent.add_locked(&owner_guard, sent.0, sent.1);
            done();
            drop(owner_guard);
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
    fn went_moved_locked(
        &self,
        owner_guard: MutexGuard<'_, Option<SlotOwner>>,
        rank: u16,
        booked: (Part, i64),
        sent: (Part, i64),
        window: CreditWindow<'_>,
        done: impl FnOnce(),
    ) {
        let retired = self.went_under_owner(owner_guard, rank, booked, sent, (true, window), done);
        if retired {
            self.recheck_slot();
        } else {
            self.mark_sizing_dirty();
            #[cfg(test)]
            super::tests::run_the_room_step();
            if self.load.room_lock.is_some() && self.load_limits.takes_ends {
                self.refreshed_room();
            }
        }
    }

    fn went_under_owner(
        &self,
        owner_guard: MutexGuard<'_, Option<SlotOwner>>,
        rank: u16,
        booked: (Part, i64),
        sent: (Part, i64),
        (restate_moved, window): (bool, CreditWindow<'_>),
        done: impl FnOnce(),
    ) -> bool {
        let shifted = booked.0.tokens != sent.0.tokens || booked.1 != sent.1;
        let mut retired = false;
        let current = if restate_moved && window.wrote_any() {
            let current = (self.load.generation.load(SeqCst) != self.load_limits.generation)
                .then(|| owner_guard.as_ref().and_then(|(w, _)| w.upgrade()))
                .flatten();
            let target = current.as_deref().unwrap_or(self);
            let same_gen = target.load.generation.load(SeqCst) == target.load_limits.generation;
            if same_gen && target.all_dispatch_credits_covered(rank, window) {
                self.load.dup_epoch.fetch_add(1, SeqCst);
                self.load.on.less(one(booked.0, booked.1));
                done();
                self.load.dup_epoch.fetch_add(1, SeqCst);
                retired = true;
            } else {
                let overlap = same_gen && target.send_may_overlap(rank, window);
                if overlap {
                    self.load.dup_epoch.fetch_add(1, SeqCst);
                }
                if shifted {
                    let tokens = i64::from(sent.0.tokens) - i64::from(booked.0.tokens);
                    self.load.on.shift(tokens, sent.1 - booked.1);
                }
                self.load.sent.add_locked(&owner_guard, sent.0, sent.1);
                if overlap {
                    self.load.overlapped.add(sent.0, sent.1);
                }
                done();
                if overlap {
                    self.load.dup_epoch.fetch_add(1, SeqCst);
                }
            }
            current
        } else {
            if shifted {
                let tokens = i64::from(sent.0.tokens) - i64::from(booked.0.tokens);
                self.load.on.shift(tokens, sent.1 - booked.1);
            }
            self.load.sent.add_locked(&owner_guard, sent.0, sent.1);
            done();
            None
        };
        drop(owner_guard);
        drop(current);
        retired
    }

    #[cold]
    #[inline(never)]
    fn went_slow(
        &self,
        rank: u16,
        booked: (Part, i64),
        sent: (Part, i64),
        (turn_before, window): (Option<u32>, CreditWindow<'_>),
        done: impl FnOnce(),
    ) {
        let shifted = booked.0.tokens != sent.0.tokens || booked.1 != sent.1;
        let owner_guard = self.load.owner.lock();
        let restate_moved = turn_before
            .is_some_and(|t| t & 1 != 0 || self.load.restating.load(SeqCst) != t)
            || self.load.generation.load(Relaxed) != self.load_limits.generation;
        let retired = self.went_under_owner(
            owner_guard,
            rank,
            booked,
            sent,
            (restate_moved, window),
            done,
        );
        if retired {
            self.recheck_slot();
        } else if shifted {
            self.rejudged();
            self.recheck_owner();
        } else {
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
    pub(super) fn went_slow_locked(
        &self,
        owner_guard: MutexGuard<'_, Option<SlotOwner>>,
        rank: u16,
        booked: (Part, i64),
        sent: (Part, i64),
        (restate_moved, window): (bool, CreditWindow<'_>),
        (release_in_flight, converting): (bool, bool),
    ) {
        let shifted = booked.0.tokens != sent.0.tokens || booked.1 != sent.1;
        let same_owner = self.load.generation.load(Relaxed) == self.load_limits.generation;
        let retired = self.went_under_owner(
            owner_guard,
            rank,
            booked,
            sent,
            (restate_moved, window),
            || {
                if release_in_flight && self.pool == 0 {
                    self.load.add_unsent(-1);
                }
                if converting {
                    self.load.convert_exited.add(booked.0, booked.1);
                }
            },
        );
        if retired {
            self.recheck_slot();
        } else if shifted {
            self.rejudged();
            self.recheck_owner();
        } else {
            self.mark_sizing_dirty();
            #[cfg(test)]
            super::tests::run_the_room_step();
            if self.load.room_lock.is_some() && self.load_limits.takes_ends {
                self.refreshed_room();
            }
            if !same_owner {
                self.recheck_owner_marks();
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn refreshed_room(&self) {
        if self.load.over.load(SeqCst) & OVER_MASK != 0 {
            self.rejudged();
        } else {
            let _ = self.publish_request_room();
        }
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
        if release_in_flight && self.pool == 0 {
            self.load.add_unsent(-1);
        }
        self.rejudge_slot();
    }

    /// Unwind-safe for non-`load()` rollback: uses only atomics and marks unobservable
    /// capacity stale.
    pub(super) fn unpicked_without_rejudge(&self, part: Part, left: i64, release_in_flight: bool) {
        self.load.on.less(one(part, left));
        if release_in_flight && self.pool == 0 {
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
        if self.load.on.past(&self.load.near) || self.load.in_flight_past_near() {
            let newly_set = self.crossed();
            let has_prov = self.load.provisional.load(SeqCst) != 0;
            if (newly_set != 0 && (self.load.live_worker.is_some() || self.has_sends())) || has_prov
            {
                return self.stabilize(false, true);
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
        let mut panicked = false;
        let reopened = loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                if self.load.leave_to_restate(turn) {
                    self.invalidate_rooms();
                    self.mark_sizing_dirty();
                    break false;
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
                    rule.live_with(&self.load, turn, held, stated, Some(&mut deferred))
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
            if !panicked_before && self.load.load_panicked.load(SeqCst) {
                panicked = true;
            }
            if self.load.restating.load(SeqCst) != turn {
                continue;
            }
            if panicked || self.load.load_panicked.load(SeqCst) {
                drop(guard);
                let cleared = self.stabilize(false, false);
                drop(deferred);
                return cleared;
            }
            let raised = self.store_rooms(&rooms);
            self.mark_sizing_dirty();
            break raised
                && !reads_full
                && over & (NOT_READY | RETIRED) == 0
                && limits.resized(self.pool);
        };
        drop(guard);
        drop(deferred);
        reopened
    }

    pub(super) fn has_sends(&self) -> bool {
        self.load.sent.read() != (0, 0, 0)
            || self.load.stated.iter().any(|s| s.sends.load(SeqCst) != 0)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn crossed(&self) -> u64 {
        self.crossed_with_pending(None, u64::MAX)
    }

    #[cold]
    #[inline(never)]
    fn crossed_with_pending(&self, pending: Option<&mut PendingFree<'_>>, mask: u64) -> u64 {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut marks;
        let mut prov_marks;
        loop {
            let was_panicked = self.load.load_panicked.load(SeqCst);
            marks = 0;
            prov_marks = 0_u64;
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
                let reading = rule.live_reading(&self.load, turn, held, stated);
                for level in 0..entries.levels() {
                    let bit = over_bit(at, level);
                    let over = rule.marks(entries, level, cap).0;
                    if (mask & bit != 0 || reading.added.is_infinite())
                        && load_limits.reaches(over, reading.held, reading.added)
                    {
                        marks |= bit;
                        if !reading.added.is_infinite()
                            && !load_limits.reaches(over, reading.held, reading.certain)
                        {
                            prov_marks |= bit;
                        }
                    }
                }
            }
            if was_panicked || !self.load.load_panicked.load(SeqCst) {
                break;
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
        if newly_set & prov_marks != 0 {
            self.load
                .provisional
                .fetch_or(newly_set & prov_marks, SeqCst);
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
        self.stabilize(true, true)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn recheck_marks(&self) -> bool {
        self.stabilize(true, false)
    }

    /// Rechecks an unobservable `candidate.in_flight` member (no `WorkerRuntime`
    /// observer), serialized under `Admitted::kept`. On a sized pool, only owes
    /// a sizing wake when live `in_flight` actually fell below the last observed
    /// value, avoiding per-request wake passes under a steady backlog.
    #[cold]
    #[inline(never)]
    pub(super) fn recheck_unobservable(&self) -> bool {
        let prev = self.last_unobservable_in_flight.load(SeqCst);
        let cleared = self.stabilize(false, true);
        let after = self.load.in_flight();
        self.last_unobservable_in_flight.store(after, SeqCst);
        if after == i64::MAX {
            return self.stabilize(false, true);
        }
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
    /// marks (revalidated on live `candidate.in_flight` members) stabilize.
    #[cold]
    #[inline(never)]
    pub(super) fn stabilize(&self, notify_resized: bool, allow_new_marks: bool) -> bool {
        let mut deferred = DeferredPanics::default();
        let mut pending = PendingFree::new(&self.load_limits, self.pool);
        let mut net_cleared = 0u64;
        let mut notify = notify_resized;
        let live = self.load.live_worker.is_some()
            || self.has_sends()
            || self.load.provisional.load(SeqCst) != 0;
        loop {
            let step = self.rejudged_step(notify, allow_new_marks, &mut pending, &mut deferred);
            notify = false;
            if step.deferred {
                break;
            }
            net_cleared = (net_cleared | step.cleared) & !step.added;
            let mut recrossed = 0u64;
            if step.cleared != 0
                && (self.load.on.past(&self.load.near) || self.load.in_flight_past_near())
            {
                let mask = if allow_new_marks {
                    u64::MAX
                } else {
                    step.cleared
                };
                recrossed = self.crossed_with_pending(Some(&mut pending), mask);
                net_cleared &= !recrossed;
            }
            if !(live || self.load.provisional.load(SeqCst) != 0)
                || (recrossed == 0 && step.added == 0)
            {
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
        allow_new_marks: bool,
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
            let prov = self.load.provisional.load(SeqCst);
            let mut next = was;
            let mut add_prov = 0_u64;
            let mut confirm_prov = 0_u64;
            let mut rooms = [[f64::INFINITY; BandEntries::LEVELS]; super::put_out::RULES];
            let mut reads_full = false;
            let rules = load_limits
                .readings(&self.load)
                .zip(&mut rooms)
                .enumerate()
                .take_while(|_| {
                    allow_new_marks
                        || room_guard.is_some()
                        || was & OVER_MASK != 0
                        || self.load.load_panicked.load(SeqCst)
                });
            for (at, ((rule, stated), row)) in rules {
                let counts = was & uncounted_bit(at) == 0;
                let track = stated.room.is_some() && !load_limits.counts_nothing(rule);
                if rule.pool != self.pool || !counts || (!rule.reads_sends() && !track) {
                    continue;
                }
                let (held, cap) = stated.read();
                let reading = if rule.reads_sends() {
                    rule.live_reading_with(
                        &self.load,
                        turn,
                        held,
                        stated,
                        room_guard.is_some().then_some(&mut *deferred),
                    )
                } else {
                    LiveReading {
                        held,
                        added: 0.0,
                        certain: 0.0,
                    }
                };
                let mark_new = allow_new_marks || reading.added.is_infinite();
                if cap.is_finite() && reading.added == f64::INFINITY {
                    reads_full = true;
                }
                for (level, slot) in row[..entries.levels()].iter_mut().enumerate() {
                    let (over, back) = rule.marks(entries, level, cap);
                    if track && !cap.is_infinite() {
                        *slot = load_limits.room_of(over, reading.held, reading.added);
                    }
                    if !rule.reads_sends() {
                        continue;
                    }
                    let bit = over_bit(at, level);
                    let latched = was & bit != 0 && prov & bit == 0;
                    let overloaded = if latched {
                        !load_limits.is_back((over, back), reading.held, reading.added, 0.0)
                    } else if was & bit != 0 {
                        load_limits.reaches(over, reading.held, reading.added)
                    } else {
                        mark_new && load_limits.reaches(over, reading.held, reading.added)
                    };
                    if overloaded {
                        next |= bit;
                        let definite = reading.added.is_infinite()
                            || load_limits.reaches(over, reading.held, reading.certain);
                        if was & bit == 0 {
                            if !definite {
                                add_prov |= bit;
                            }
                        } else if prov & bit != 0 && definite {
                            confirm_prov |= bit;
                        }
                    } else {
                        next &= !bit;
                        if prov & bit != 0 {
                            confirm_prov |= bit;
                        }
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
                if confirm_prov != 0 {
                    let now = self.load.over.load(SeqCst);
                    if now != was {
                        continue;
                    }
                    self.load.provisional.fetch_and(!confirm_prov, SeqCst);
                }
                if self.load.load_panicked.load(SeqCst) {
                    let now = self.load.over.load(SeqCst);
                    if !panicked_before || now != was {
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
                    if added & add_prov != 0 {
                        self.load.provisional.fetch_or(added & add_prov, SeqCst);
                    }
                    let drop_prov = cleared | confirm_prov;
                    if drop_prov != 0 {
                        self.load.provisional.fetch_and(!drop_prov, SeqCst);
                    }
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
    pub(super) fn restated(
        &self,
        read: u64,
        is: u64,
        (add_prov, drop_prov): (u64, u64),
    ) -> (bool, bool) {
        let mut was = read;
        loop {
            let moved = was ^ read;
            let next = ((is & !moved) | (was & moved)) | (was & RETIRED);
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    let add = add_prov & !moved;
                    if add != 0 {
                        self.load.provisional.fetch_or(add, SeqCst);
                    }
                    let drop = (drop_prov | (was & !next)) & !moved;
                    if drop != 0 {
                        self.load.provisional.fetch_and(!drop, SeqCst);
                    }
                    self.load_limits.moved_over(was, next);
                    let mut cleared = was & !next & !(UNCOUNTED | UNREPORTED) != 0;
                    let mut gained = false;
                    if was != next {
                        gained = self.load_limits.moved(self.pool, was, next);
                        if next & !was & self.load_limits.queue_rules != 0 {
                            self.load_limits.close(self.pool);
                        }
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
        let _room_guard = self.load.room_lock.as_deref().map(|l| l.lock());
        self.load.near.state((i64::MAX, i64::MAX, i64::MAX));
        self.load.provisional.store(0, SeqCst);
        for stated in &self.load.stated {
            stated.load.store(0.0_f64.to_bits(), SeqCst);
            stated.sends.store(0.0_f64.to_bits(), SeqCst);
            stated.reported.store(0.0_f64.to_bits(), SeqCst);
            stated.cap.store(f64::INFINITY.to_bits(), SeqCst);
            stated.credit_seq.clear();
            if let Some(room) = stated.room.as_deref() {
                for slot in room {
                    slot.store(f64::INFINITY.to_bits(), Release);
                }
            }
        }
        self.load.rejudge.store(false, SeqCst);
        self.load.report_at.store(0, SeqCst);
        self.load.load_panicked.store(false, SeqCst);
        self.load.restate_drained.store(0, SeqCst);
        self.load.restate_read.store(0, SeqCst);
        self.load.restate_published.store(0, SeqCst);
        self.last_unobservable_in_flight.store(0, SeqCst);
        self.load.over.store(UNCOUNTED | UNREPORTED, SeqCst);
        self.memberships.store(2, SeqCst);
    }

    /// A booking can outlive the worker. A retired member does not count unless reactivated.
    pub(super) fn gone(&self, keep_parked: bool) {
        if let Some(slots) = self.load.slot.slots.upgrade() {
            slots.retire(&self.load.slot, self.load_limits.generation, keep_parked);
        }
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
