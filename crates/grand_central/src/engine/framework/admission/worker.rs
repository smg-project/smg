//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    sync::{
        atomic::{
            AtomicI64, AtomicU32, AtomicU64,
            Ordering::{Acquire, Relaxed, SeqCst},
        },
        Arc,
    },
    time::Instant,
};

use arc_swap::Guard;
use tracing::warn;

use super::{
    fits, has_room, member_among, over_bit, reaches, uncounted_bit, under, Admitted, Held, Key,
    LoadLimitRule, LoadLimits, OwnLimit, Part, Senders, Since, Stated, Tally, Update, NOT_READY,
    SLACK, UNCOUNTED, UNDER_SLACK,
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

    pub(crate) fn refresh(&self, clock: &DecisionClock, now: Instant) {
        let at = clock.micros(now);
        let due = |through| through == 0 || at > through;
        if due(self.valid_through.load(Acquire)) {
            let mut kept = self.kept.lock();
            if due(self.valid_through.load(Relaxed)) {
                self.restated(&mut kept, Update::Refresh, clock, now);
            }
        }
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
    ) -> u64 {
        if !changed && self.valid_through != 0 && now <= self.valid_through {
            return self.valid_through;
        }
        self.restate(key, now, age);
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
        self.valid_through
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
        let word = member.load.over.load(SeqCst);
        Some(word & (super::REJECTED_REPORT | super::OVER << self.level) != 0)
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
        let at = |count: &AtomicI64, most: &AtomicI64| count.load(SeqCst) >= most.load(SeqCst);
        at(&self.requests, &near.requests)
            || at(&self.tokens, &near.tokens)
            || at(&self.left, &near.left)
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
        let turned = |was: bool, is: bool, count: &AtomicU32| {
            if was && !is {
                count.fetch_sub(1, SeqCst);
            } else if is && !was {
                count.fetch_add(1, SeqCst);
            }
        };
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
        for (at, (rule, counted)) in self.limits().enumerate() {
            if rule.pool == pool {
                let bit = NOT_READY | uncounted_bit(at);
                turned(was & bit == 0, is & bit == 0, counted);
            }
        }
    }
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
        self.judged();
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

    pub(super) fn unpicked(&self, part: Part, left: i64) {
        self.load.on.less(one(part, left));
        self.rejudged();
    }

    /// A pick adds before reading the thresholds. A restate publishes the complete
    /// thresholds before reading the tally. Sequential consistency forces one to see
    /// the other's write.
    #[inline(always)]
    pub(super) fn judged(&self) {
        if self.load.on.past(&self.load.near) {
            self.crossed();
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn crossed(&self) {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut marks = 0;
        let rules = load_limits.readings(&self.load);
        for (at, (rule, stated)) in rules.enumerate() {
            if rule.pool != self.pool || !rule.reads_sends() {
                continue;
            }
            // Read the stated part first. A restate drains the tally before publishing it.
            let (held, cap) = stated.read();
            #[cfg(test)]
            super::tests::run_the_crossing_step();
            let added = rule.added(self.load.on.read());
            for level in 0..entries.levels() {
                if load_limits.reaches(rule.marks(entries, level, cap).0, held, added) {
                    marks |= over_bit(at, level);
                }
            }
        }
        if self.load.over.load(SeqCst) & marks == marks {
            return;
        }
        let was = self.load.over.fetch_or(marks, SeqCst);
        load_limits.moved(self.pool, was, was | marks);
        load_limits.close(self.pool);
    }

    /// Recheck after clearing a mark. A concurrent send may have observed the
    /// old mark and skipped its own write.
    ///
    /// A restate under way holds its sends in neither the tally nor what it
    /// states, so the recheck reads only a worker no restate is moving: it
    /// leaves one under way to recheck the worker at its end
    /// ([`Self::leave_to_restate`]).
    #[cold]
    #[inline(never)]
    pub(super) fn rejudged(&self) {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut was = self.load.over.load(SeqCst);
        loop {
            let turn = self.load.restating.load(SeqCst);
            if turn & 1 != 0 {
                if self.leave_to_restate(turn) {
                    return;
                }
                was = self.load.over.load(SeqCst);
                continue;
            }
            let mut next = was;
            let rules = load_limits.readings(&self.load);
            for (at, (rule, stated)) in rules.enumerate() {
                let counts = was & uncounted_bit(at) == 0;
                if rule.pool != self.pool || !rule.reads_sends() || !counts {
                    continue;
                }
                let (held, cap) = stated.read();
                let added = rule.added(self.load.on.read());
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
            if self.load.restating.load(SeqCst) != turn {
                // A restate began inside the reads: judge again.
                was = self.load.over.load(SeqCst);
                continue;
            }
            if next == was {
                // A smaller part can let a ticket fit without clearing a mark.
                load_limits.resized(self.pool);
                return;
            }
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    load_limits.moved(self.pool, was, next);
                    if next & !was != 0 {
                        load_limits.close(self.pool);
                    }
                    if was & !next != 0 {
                        self.judged();
                        load_limits.latched();
                        load_limits.owe();
                    }
                    return;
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

    /// Keep marks set or cleared since this restate began, then check any mark we cleared.
    pub(super) fn restated(&self, read: u64, is: u64) {
        let mut was = read;
        loop {
            let moved = was ^ read;
            let next = (is & !moved) | (was & moved);
            match self.load.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    if was != next {
                        self.load_limits.moved(self.pool, was, next);
                        if was & !next & !UNCOUNTED != 0 {
                            // A send may have seen a mark that the restate just cleared.
                            self.judged();
                        }
                    }
                    if was != read {
                        // The judgment read the tally before a pick or a clear that ran since.
                        self.rejudged();
                    }
                    return;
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
