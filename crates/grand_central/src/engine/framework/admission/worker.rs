//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            fence, AtomicI64, AtomicU32, AtomicU64,
            Ordering::{Acquire, Relaxed, SeqCst},
        },
        Arc, Weak,
    },
    time::Instant,
};

use arc_swap::Guard;
use rustc_hash::FxHashSet;
use tracing::warn;

use super::{
    fits, has_room, member_among, over_bit, reaches, uncounted_bit, under, Admitted, BandEntries,
    Held, Key, LoadLimitRule, LoadLimits, OwnLimit, Part, RefusedLinks, Senders, Since, Stated,
    Tally, Update, NOT_READY, SLACK, UNCOUNTED, UNDER_SLACK, UNREPORTED,
};
use crate::{
    engine::{
        framework::release,
        records::{DecisionClock, WorkerVerdict},
        refused_places::RefusedSet,
        view::{Role, WorkerId},
    },
    load::{ReportSignals, SignalColumn},
};

/// Per-level refusal bitmaps for one ordered worker list under a load limit.
#[derive(Debug)]
pub(crate) struct ListRefused {
    levels: Box<[RefusedSet]>,
}

impl ListRefused {
    pub(super) fn new(places: usize, levels: usize) -> Self {
        Self {
            levels: (0..levels).map(|_| RefusedSet::new(places)).collect(),
        }
    }

    pub(super) fn set(&self, level: usize, place: usize, refused: bool) {
        if let Some(set) = self.levels.get(level) {
            let _ = if refused {
                set.refuse(place)
            } else {
                set.open(place)
            };
        }
    }

    #[cfg(test)]
    pub(crate) fn level_set(&self, level: usize) -> Option<&RefusedSet> {
        self.levels.get(level)
    }
}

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
        Some(member.is_overloaded_word(member.load.over.load(SeqCst), self.level))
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

    pub(super) fn more(&self, (requests, tokens, left): (i64, i64, i64)) {
        self.requests.fetch_add(requests, SeqCst);
        self.tokens.fetch_add(tokens, SeqCst);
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
                let bit = NOT_READY | uncounted_bit(at);
                turned(was & bit == 0, is & bit == 0, counted);
            }
        }
    }
}

/// Defers `+free` deltas from clearing transitions in [`Since::stabilize`] and
/// [`Since::commit_restate`] until revalidation finishes, absorbing matching `-free`
/// deltas so `PoolRoom::free` never transiently exceeds its true count. On unwind,
/// restores unverified cleared marks, fails closed with rechecked non-live crossings
/// when armed, and flushes remaining deltas.
struct PendingFree<'a> {
    since: &'a Since,
    load_limits: &'a LoadLimits,
    pool: usize,
    deltas: [i32; BandEntries::LEVELS],
    unverified: u64,
    staged: u64,
    staged_turn: Option<u32>,
    fail_closed: bool,
    armed: bool,
    any: bool,
}

impl<'a> PendingFree<'a> {
    #[inline]
    fn new(since: &'a Since, fail_closed: bool) -> Self {
        Self {
            since,
            load_limits: &since.load_limits,
            pool: since.pool,
            deltas: [0; BandEntries::LEVELS],
            unverified: 0,
            staged: 0,
            staged_turn: None,
            fail_closed,
            armed: true,
            any: false,
        }
    }

    fn defer(&mut self, mid: u64, next: u64) {
        self.unverified |= mid & !next;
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

    /// Applies `(was, is)`, deferring `+free` gains and cancelling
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
        self.armed = false;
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
        if !self.armed {
            return;
        }
        let mut marks = self.unverified;
        if self.fail_closed {
            marks |= self.since.unwind_marks(self.staged, self.staged_turn);
        }
        if marks != 0 {
            let was = self.since.load.over.fetch_or(marks, SeqCst);
            let closed = self.apply_closing(was, was | marks);
            if closed
                || (self.fail_closed
                    && self.load_limits.enforced_queue_pools() & (1 << self.pool) != 0)
            {
                self.load_limits.close(self.pool);
            }
        }
        if self.apply() {
            self.load_limits.latched();
            self.load_limits.owe();
        }
        if marks != 0 {
            self.since.sync_refused(false);
        }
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
    pub(super) fn is_overloaded_word(&self, raw: u64, level: usize) -> bool {
        let mut word = raw & !NOT_READY;
        if word & UNREPORTED != 0 {
            word &= !self.load_limits.report_rules;
        }
        !has_room(word, level)
    }

    #[inline(always)]
    fn refused_level_mask(&self, raw: u64) -> u16 {
        if raw & !(NOT_READY | UNREPORTED) == 0 {
            return 0;
        }
        let levels = self.load_limits.hold.entries.levels();
        let mut mask = 0u16;
        for level in 0..levels {
            if self.is_overloaded_word(raw, level) {
                mask |= 1 << level;
            }
        }
        mask
    }

    pub(super) fn live_refused(&self) -> RefusedLinks {
        self.refused
            .load()
            .iter()
            .filter(|(w, _)| w.strong_count() != 0)
            .cloned()
            .collect()
    }

    pub(super) fn set_refused(&self, entries: RefusedLinks) {
        if entries.is_empty() && self.refused.load().is_empty() {
            return;
        }
        self.refused.store(Arc::new(entries));
        fence(SeqCst);
    }

    pub(super) fn add_refused(
        &self,
        weak: Weak<ListRefused>,
        places: impl IntoIterator<Item = u32>,
    ) {
        let mut next: Vec<_> = self
            .refused
            .load()
            .iter()
            .filter(|(w, _)| w.strong_count() != 0 && !w.ptr_eq(&weak))
            .cloned()
            .collect();
        next.extend(places.into_iter().map(|place| (Weak::clone(&weak), place)));
        self.set_refused(next.into_boxed_slice());
    }

    pub(super) fn prune_refused(&self, dropped: &FxHashSet<*const ListRefused>) {
        #[cfg(test)]
        super::tests::refused_step(3, self);
        let current = self.refused.load();
        let keep = |(w, _): &&(Weak<ListRefused>, u32)| {
            w.strong_count() != 0 && !dropped.contains(&w.as_ptr())
        };
        if current.iter().all(|e| keep(&e)) {
            return;
        }
        self.set_refused(current.iter().filter(keep).cloned().collect());
    }

    #[inline(always)]
    pub(super) fn sync_refused(&self, force: bool) {
        if self.pool != 0 {
            return;
        }
        if !force {
            let mask = if self.memberships.load(SeqCst) != 0 {
                self.refused_level_mask(self.load.over.load(SeqCst))
            } else {
                0
            };
            if mask == 0 && self.refused_levels.load(SeqCst) == 0 {
                return;
            }
        }
        self.sync_refused_slow(force);
    }

    /// Serializes per-worker bitmap updates, looping until observed `over` and
    /// `memberships` stabilize.
    #[cold]
    #[inline(never)]
    fn sync_refused_slow(&self, mut force: bool) {
        #[cfg(test)]
        super::tests::refused_step(0, self);
        let mut synced = self.refused_state.lock();
        loop {
            let entries = self.refused.load();
            let active = self.memberships.load(SeqCst) != 0;
            let word = self.load.over.load(SeqCst);
            let next_mask = if active {
                self.refused_level_mask(word)
            } else {
                0
            };
            let touch = (next_mask ^ *synced) | if force { next_mask } else { 0 };
            if touch != 0 {
                for (weak, place) in entries.iter() {
                    if let Some(list) = weak.upgrade() {
                        let mut bits = touch;
                        while bits != 0 {
                            let level = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            list.set(level, *place as usize, (next_mask & (1 << level)) != 0);
                        }
                    }
                }
                *synced = next_mask;
            }
            force = false;
            #[cfg(test)]
            super::tests::refused_step(1, self);
            self.refused_levels.store(next_mask, SeqCst);
            #[cfg(test)]
            super::tests::refused_step(2, self);
            if self.load.over.load(SeqCst) == word && (self.memberships.load(SeqCst) != 0) == active
            {
                return;
            }
        }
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
        self.crossed_with_pending(None)
    }

    #[cold]
    #[inline(never)]
    fn crossed_with_pending(&self, mut pending: Option<&mut PendingFree<'_>>) -> u64 {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut marks = 0;
        if let Some(pending) = pending.as_deref_mut().filter(|p| p.fail_closed) {
            pending.staged = 0;
            let turn = self.load.restating.load(SeqCst);
            pending.staged_turn = (turn & 1 == 0).then_some(turn);
        }
        let rules = load_limits.readings(&self.load);
        for (at, (rule, stated)) in rules.enumerate() {
            if rule.pool != self.pool || !rule.reads_sends() {
                continue;
            }
            // Read the stated part first. A restate drains the tally before publishing it.
            let (held, cap) = stated.read();
            #[cfg(test)]
            super::tests::run_the_crossing_step();
            let added = rule.added_on(&self.load);
            for level in 0..entries.levels() {
                if load_limits.reaches(rule.marks(entries, level, cap).0, held, added) {
                    let bit = over_bit(at, level);
                    marks |= bit;
                    if rule.terms.in_flight == 0.0 {
                        if let Some(pending) = pending.as_deref_mut().filter(|p| p.fail_closed) {
                            pending.staged |= bit;
                        }
                    }
                }
            }
        }
        if let Some(pending) = pending.as_deref_mut() {
            pending.staged = 0;
            pending.staged_turn = None;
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
        self.sync_refused(false);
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
        self.stabilize(true)
    }

    fn unwind_marks(&self, staged: u64, staged_turn: Option<u32>) -> u64 {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let counted_mask = self.load.over.load(SeqCst);
        let turn = self.load.restating.load(SeqCst);
        let consistent = turn & 1 == 0;
        let staged_valid = staged != 0 && consistent && staged_turn == Some(turn);
        let mut marks = 0u64;
        for (at, (rule, stated)) in load_limits.readings(&self.load).enumerate() {
            if rule.pool != self.pool || !rule.reads_sends() {
                continue;
            }
            marks |= uncounted_bit(at);
            if consistent && rule.terms.in_flight == 0.0 && counted_mask & uncounted_bit(at) == 0 {
                let (held, cap) = stated.read();
                let added = rule.added_on(&self.load);
                if self.load.restating.load(SeqCst) == turn {
                    for level in 0..entries.levels() {
                        let bit = over_bit(at, level);
                        let (over, back) = rule.marks(entries, level, cap);
                        let keep_staged = staged_valid
                            && staged & bit != 0
                            && !load_limits.is_back((over, back), held, added, 0.0);
                        if keep_staged || load_limits.reaches(over, held, added) {
                            marks |= bit;
                        }
                    }
                }
            }
        }
        marks
    }

    /// Rechecks marks on unwind; if that check panics, [`PendingFree`] marks
    /// send-reading rules on this pool uncounted while preserving rechecked
    /// staged and non-`in_flight` crossings.
    #[cold]
    #[inline(never)]
    pub(super) fn recheck_unwind(&self, notify_resized: bool) {
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
            let pending = PendingFree::new(self, true);
            let _ = self.stabilize_with_pending(notify_resized, pending);
        })) {
            release(payload);
        }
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
    /// marks stabilize.
    #[cold]
    #[inline(never)]
    fn stabilize(&self, notify_resized: bool) -> bool {
        self.stabilize_with_pending(notify_resized, PendingFree::new(self, false))
    }

    #[cold]
    #[inline(never)]
    fn stabilize_with_pending(&self, notify_resized: bool, mut pending: PendingFree<'_>) -> bool {
        let mut net_cleared = 0u64;
        let mut notify = notify_resized;
        loop {
            let step = self.rejudged_step(notify, &mut pending);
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
            pending.unverified = 0;
            if recrossed == 0 && step.added == 0 {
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

    fn rejudged_step(&self, notify_resized: bool, pending: &mut PendingFree<'_>) -> RecheckStep {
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
            if pending.fail_closed {
                pending.staged = 0;
                pending.staged_turn = Some(turn);
            }
            let mut next = was;
            let rules = load_limits.readings(&self.load);
            for (at, (rule, stated)) in rules.enumerate() {
                let counts = was & uncounted_bit(at) == 0;
                if rule.pool != self.pool || !rule.reads_sends() || !counts {
                    continue;
                }
                let (held, cap) = stated.read();
                let added = rule.added_on(&self.load);
                for level in 0..entries.levels() {
                    let (over, back) = rule.marks(entries, level, cap);
                    let bit = over_bit(at, level);
                    let overloaded = if was & bit != 0 {
                        !load_limits.is_back((over, back), held, added, 0.0)
                    } else {
                        let crossed = load_limits.reaches(over, held, added);
                        if crossed && pending.fail_closed && rule.terms.in_flight == 0.0 {
                            pending.staged |= bit;
                        }
                        crossed
                    };
                    if overloaded {
                        next |= bit;
                    } else {
                        next &= !bit;
                    }
                }
            }
            pending.staged = 0;
            pending.staged_turn = None;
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
            #[cfg(test)]
            super::tests::run_the_rejudge_step();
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
                    }
                    self.sync_refused(false);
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
    /// or uncounted state we cleared. Answers whether this restate cleared an
    /// overload or not-ready mark or restored room.
    #[cfg(test)]
    pub(super) fn restated(&self, read: u64, is: u64) -> bool {
        self.commit_restate(read, is, false)
    }

    /// Commits a restate's verdict transition, ends the restate turn when
    /// `ends_turn` is set, and holds `+free` deltas in [`PendingFree`] through
    /// racing-send and deferred-`rejudge` revalidation.
    pub(super) fn commit_restate(&self, read: u64, is: u64, ends_turn: bool) -> bool {
        let mut was = read;
        loop {
            let moved = was ^ read;
            let next = (is & !moved) | (was & moved);
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    let cleared_bits = was & !next & !UNREPORTED;
                    let mut cleared = was & !next & !(UNCOUNTED | UNREPORTED) != 0;
                    let _sync = SyncRefused((was != next).then_some(self));
                    let mut pending = PendingFree::new(self, true);
                    if was != next {
                        if pending.apply_closing(was, next) {
                            self.load_limits.close(self.pool);
                        }
                        pending.unverified = cleared_bits;
                    }
                    if ends_turn {
                        self.load.restating.fetch_add(1, SeqCst);
                    }
                    let flagged = self.load.rejudge.swap(false, SeqCst);
                    // A send or resize may have seen a mark or uncounted state that the restate just cleared.
                    let recrossed = cleared_bits != 0
                        && (self.load.on.past(&self.load.near) || self.load.in_flight_past_near())
                        && self.crossed_with_pending(Some(&mut pending)) != 0;
                    let rejudge = was != read || flagged;
                    if rejudge || recrossed {
                        cleared |= self.stabilize_with_pending(rejudge, pending);
                    } else {
                        cleared |= pending.flush();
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
        if self.load_limits.enforced_queue_pools() & (1 << self.pool) != 0 {
            self.load_limits.close(self.pool);
        }
        if self.pool == 0 {
            self.sync_refused_slow(false);
        }
        self.set_refused(Box::default());
    }
}

struct SyncRefused<'a>(Option<&'a Since>);

impl Drop for SyncRefused<'_> {
    fn drop(&mut self) {
        if let Some(since) = self.0.take() {
            since.sync_refused(false);
        }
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
