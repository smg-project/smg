//! Each membership tracks its own load, overload marks and remaining room.

use std::{
    any::Any,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            fence, AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst},
        },
        Arc,
    },
    time::Instant,
};

use arc_swap::Guard;
use rustc_hash::FxHashMap;
use smg_worker::identity::basic::Worker;
use tracing::warn;

use super::{
    defer_contained, defer_or_release, fits, has_room, member_among, over_bit, reaches,
    uncounted_bit, under, Admitted, BandEntries, DeferredPayloads, Held, Key, LoadDefer,
    LoadLimitRule, LoadLimits, OwnLimit, Part, Senders, Since, Stated, Tally, Update, WorkerLoad,
    NOT_READY, OVER, OVER_MASK, RETIRED, SLACK, UNCOUNTED, UNDER_SLACK, UNREPORTED, USAGE_FAILED,
    USAGE_WARNED,
};
use crate::{
    engine::{
        records::{DecisionClock, WorkerVerdict},
        view::{Role, WorkerId},
    },
    load::{ReportSignals, SignalColumn},
};

type ReopenTrack = (u64, u64, u64, u64);

const fn is_narrow([c, f, p]: [i32; 3], use_prov: bool, extra: i32) -> bool {
    let open = f + if use_prov { p } else { 0 } + extra;
    c > 1 && (open <= 1 || open * 2 < c)
}

fn bit_diff(pp: u8, np: u8, l: usize) -> i32 {
    if l == 0 {
        0
    } else {
        i32::from((np >> (l - 1)) & 1) - i32::from((pp >> (l - 1)) & 1)
    }
}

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
        #[cfg(test)]
        super::tests::due_refresh::count_visit();
        if !changed && !self.due(now) {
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
        let word = self.limits.verdict_word(member.load.over.load(SeqCst));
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

    pub(super) fn end_wide(&self, workers: Option<&FxHashMap<Key, Held>>) -> bool {
        if !self.hold.entries.lowers() {
            return false;
        }
        let (levels, enf) = (self.hold.entries.levels(), self.enforced_queue_pools());
        let (mut settled, mut keys) = ([[0u64; BandEntries::MOST]; super::POOLS], Vec::new());
        for (p, r) in self.pools.iter().enumerate() {
            let mut g = r.narrow.lock();
            for s in 0..if enf & (1 << p) == 0 { 0 } else { levels - 1 } {
                g.wide_gen[s] += u64::from(g.counts[s][0] > 0 && !is_narrow(g.counts[s], true, 0));
                settled[p][s] = g.wide_gen[s];
            }
            g.publishing = false;
            if workers.is_some() {
                keys.extend(g.settling.drain(..).map(|k| (p, k)));
            }
        }
        let Some(w) = workers else { return false };
        #[cfg(test)]
        super::tests::run_the_settle_step();
        keys.sort_unstable();
        keys.dedup();
        let mut woke = false;
        for (p, k) in keys {
            for m in w.get(&k).into_iter().flat_map(|h| &h.of) {
                woke |= m.pool == p
                    && std::ptr::eq(&*m.load_limits, self)
                    && m.since.stabilize_with(false, Some(&settled[p]));
            }
        }
        woke
    }

    /// Apply the transition that actually won the exchange, even if another writer followed.
    /// Closes the latch where an enforced queue level lost room (which [`Since::crossed_in`]
    /// relies on), and returns whether an enforced queue pool gained free room past its turns out.
    pub(super) fn moved(&self, pool: usize, was: u64, is: u64, (pp, np): (u8, u8)) -> bool {
        let mut gained = false;
        let mut lost = false;
        if self.enforced_queue_pools() & (1 << pool) != 0
            && ((was ^ is) & self.queue_rules != 0 || pp != np)
        {
            let room = &self.pools[pool];
            let free = room.free.iter().enumerate();
            for (level, free) in free.take(self.hold.entries.levels()) {
                let free_at = |word| has_room(word & self.queue_rules, level);
                let (had, has) = (free_at(was), free_at(is));
                if had != has {
                    let prev = free.fetch_add(i32::from(has) - i32::from(had), SeqCst);
                    if has {
                        if i64::from(prev) <= i64::from(room.turns_out.load(SeqCst)) {
                            gained = true;
                        }
                    } else {
                        lost = true;
                    }
                }
            }
            if self.hold.entries.lowers() {
                let (q, unc) = (self.queue_rules, self.queue_rules & UNCOUNTED);
                let dc = i32::from(is & unc == 0) - i32::from(was & unc == 0);
                let (mut g, mut min_p, mut low_lost) = (room.narrow.lock(), None::<i32>, false);
                for l in 1..self.hold.entries.levels() {
                    let df = i32::from(has_room(is & q, l)) - i32::from(has_room(was & q, l));
                    let dp = bit_diff(pp, np, l);
                    if dc | df | dp != 0 {
                        let c = &mut g.counts[l - 1];
                        let prev = c[1];
                        *c = [c[0] + dc, prev + df, c[2] + dp];
                        if df > 0 {
                            min_p = Some(min_p.map_or(prev, |m| m.min(prev)));
                        }
                        low_lost |= df < 0;
                    }
                }
                drop(g);
                gained |=
                    min_p.is_some_and(|p| i64::from(p) <= i64::from(room.turns_out.load(SeqCst)));
                lost |= low_lost;
                #[cfg(test)]
                super::tests::run_the_debit_step(low_lost);
            }
        }
        if lost {
            self.close(pool);
        }
        self.moved_counted(pool, was, is);
        gained
    }

    /// The marks of `over` that a verdict reads: not readiness, and no report-only rule's on a
    /// worker with no report.
    #[inline(always)]
    const fn verdict_word(&self, over: u64) -> u64 {
        let reported = over & UNREPORTED == 0;
        over & !NOT_READY & if reported { !0 } else { !self.report_rules }
    }

    pub(super) fn moved_over(&self, pool: usize, was: u64, is: u64) {
        if self.request_rules != 0 {
            let has = |w: u64, level| w & RETIRED == 0 && has_room(self.usable_word(w), level);
            for (level, usable) in self.pools[pool].usable.iter().enumerate() {
                let by = i32::from(has(is, level)) - i32::from(has(was, level));
                if by != 0 {
                    usable.fetch_add(by, SeqCst);
                }
            }
        }
        let vetoes = UNCOUNTED | OVER_MASK;
        let refused = |w: u64| w & RETIRED == 0 && self.verdict_word(w) & vetoes != 0;
        let by = i32::from(refused(is)) - i32::from(refused(was));
        if by != 0 {
            self.refused.fetch_add(by, SeqCst);
        }
        if !self.takes_ends {
            return;
        }
        let on = |w: u64| i32::from(w & RETIRED == 0 && w & OVER_MASK != 0);
        if on(is) != on(was) {
            self.owes.1.fetch_add(on(is) - on(was), SeqCst);
        }
    }

    #[inline]
    fn mark_load(&self, load: &WorkerLoad, pool: usize, marks: u64) -> u64 {
        let was = load.over.fetch_or(marks, SeqCst);
        #[cfg(test)]
        super::tests::load_panics::run_the_mark_step(load, marks);
        self.moved_over(pool, was, was | marks);
        was
    }

    /// Marks for finite `candidate.in_flight` rules on `pool` (skipping bits in `skip`) when
    /// `load_panicked` is latched on a live worker; `clear` also sets mixed request rooms to `-inf`.
    fn panicked_marks(&self, load: &WorkerLoad, pool: usize, skip: u64, clear: bool) -> u64 {
        let w = &load.live_worker;
        let live = w.as_ref().is_some_and(|w| w.strong_count() != 0);
        if !load.load_panicked.load(SeqCst) || !observe_liveness(live) {
            return 0;
        }
        let (every, mut marks) = (self.hold.entries.every_level(), 0);
        for (at, (rule, stated)) in self.readings(load).enumerate() {
            if skip & uncounted_bit(at) == 0
                && rule.pool == pool
                && rule.terms.in_flight != 0.0
                && stated.read().1.is_finite()
            {
                marks |= every * over_bit(at, 0);
                for slot in stated
                    .room
                    .as_deref()
                    .filter(|_| clear)
                    .into_iter()
                    .flatten()
                {
                    slot.store(f64::NEG_INFINITY.to_bits(), Release);
                }
            }
        }
        marks
    }

    /// True where a latched `Worker::load` panic closed or retired `load` on `pool`.
    #[inline(always)]
    pub(super) fn closed_by_panic(&self, load: &WorkerLoad, pool: usize) -> bool {
        load.live_worker.is_some()
            && load.load_panicked.load(SeqCst)
            && self.close_panicked_in_flight(load, pool)
    }

    /// Closes counted finite `candidate.in_flight` rules on `pool` after a panic; true refuses.
    #[cold]
    #[inline(never)]
    fn close_panicked_in_flight(&self, load: &WorkerLoad, pool: usize) -> bool {
        let _judging = load.judging.lock();
        let over = load.over.load(SeqCst);
        if over & RETIRED != 0 {
            return true;
        }
        let marks = self.panicked_marks(load, pool, over, self.reads_request());
        if marks == 0 {
            return false;
        }
        let pr = (0..self.rules.len().min(8))
            .fold(0u8, |a, i| a | (u8::from(marks & over_bit(i, 0) != 0) << i));
        load.panic_closed.fetch_or(pr, SeqCst);
        let was = if over & marks == marks {
            over
        } else {
            self.mark_load(load, pool, marks)
        };
        let p = if marks & self.queue_rules == 0 {
            0
        } else {
            load.prov_levels.swap(0, SeqCst)
        };
        if marks & !was != 0 || p != 0 {
            self.moved(pool, was, was | marks, (p, 0));
            fence(SeqCst);
        }
        true
    }

    fn add_free(&self, pool: usize, level: usize, by: i32, dp: i32) {
        if level == 0 {
            self.pools[pool].free[0].fetch_add(by, SeqCst);
            return;
        }
        let (s, mut g) = (level - 1, self.pools[pool].narrow.lock());
        let c = &mut g.counts[s];
        (c[1], c[2]) = (c[1] + by, c[2] + dp);
        g.wide_gen[s] += u64::from(by > 0 && c[0] > 0 && !is_narrow(*c, g.publishing, 0));
        drop(g);
        #[cfg(test)]
        super::tests::run_the_free_step(by > 0);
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
/// re-crosses or subsequent set transitions so published free counts never transiently
/// exceed their true count and a self-canceling re-cross does not spuriously dip
/// `free` or close the latch, while guaranteeing every remaining delta is flushed on
/// drop.
struct PendingFree<'a> {
    load_limits: &'a LoadLimits,
    pool: usize,
    deltas: [i32; BandEntries::LEVELS],
    prov_rel: u8,
    any: bool,
}

impl<'a> PendingFree<'a> {
    #[inline]
    fn new(load_limits: &'a LoadLimits, pool: usize) -> Self {
        Self {
            load_limits,
            pool,
            deltas: [0; BandEntries::LEVELS],
            prov_rel: 0,
            any: false,
        }
    }

    #[inline]
    fn projected(&self, level: usize) -> (i32, i32) {
        (self.deltas[level], bit_diff(0, self.prov_rel, level))
    }

    fn defer_prov(&mut self, dropped: u8) -> u8 {
        let rel = (1..self.load_limits.hold.entries.levels())
            .filter(|&l| self.deltas[l] > 0)
            .fold(0u8, |m, l| m | (dropped & (1 << (l - 1))));
        self.prov_rel |= rel;
        rel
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
    /// before touching room free counts. Returns whether any level's published
    /// `free` count actually decreased and needs [`LoadLimits::close`].
    fn apply_closing(&mut self, was: u64, is: u64, (pp, np): (u8, u8)) -> bool {
        let mut decreased = false;
        let queue_rules = self.load_limits.queue_rules;
        if self.load_limits.enforced_queue_pools() & (1 << self.pool) != 0
            && ((was ^ is) & queue_rules != 0 || pp != np)
        {
            let levels = self.load_limits.hold.entries.levels();
            for (level, deferred) in self.deltas[..levels].iter_mut().enumerate().rev() {
                let had = has_room(was & queue_rules, level);
                let has = has_room(is & queue_rules, level);
                let delta = i32::from(has) - i32::from(had);
                let mut dp = bit_diff(pp, np, level);
                if delta < 0 {
                    let cancel = (*deferred).min(-delta);
                    *deferred -= cancel;
                    let rem = delta + cancel;
                    if *deferred == 0 && bit_diff(0, self.prov_rel, level) != 0 {
                        self.prov_rel &= !(1 << (level - 1));
                        dp -= 1;
                    }
                    if rem | dp != 0 {
                        self.load_limits.add_free(self.pool, level, rem, dp);
                        decreased |= rem < 0;
                    }
                } else if delta > 0 {
                    *deferred += delta;
                    self.any = true;
                } else if dp != 0 {
                    self.load_limits.add_free(self.pool, level, 0, dp);
                }
            }
        }
        self.load_limits.moved_counted(self.pool, was, is);
        #[cfg(test)]
        super::tests::run_the_closing_step(was ^ is != 0);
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
            let dp = -bit_diff(0, self.prov_rel, level);
            if amount | dp != 0 {
                self.prov_rel &= !(u8::from(dp != 0) << level.saturating_sub(1));
                self.load_limits.add_free(self.pool, level, amount, dp);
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
    /// True when a finite rule read full, or when deferred to a restate that owes any wake itself.
    reads_full: bool,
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
            self.rejudged();
        } else {
            let _ = self.publish_request_room();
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

    /// Clears narrow state and returns old `prov_levels`; pass `(old, 0)` to `moved`
    /// (`reactivate` discards it because `gone` already zeroed it).
    pub(super) fn clear_narrow(&self) -> u8 {
        self.reopened.store(0, SeqCst);
        self.narrow_closed.store(0, SeqCst);
        self.load.panic_closed.store(0, SeqCst);
        self.load.prov_levels.swap(0, SeqCst)
    }

    pub(super) fn drain_panic(&self) {
        let pr = self.load.panic_closed.swap(0, SeqCst);
        if pr == 0 {
            return;
        }
        let ev = self.load_limits.hold.entries.every_level();
        let m = (0..self.load_limits.rules.len())
            .filter(|&i| (pr >> i) & 1 != 0)
            .fold(0u64, |a, i| a | (ev * over_bit(i, 0)));
        self.narrow_closed.fetch_and(!m, SeqCst);
        self.reopened.fetch_and(!m, SeqCst);
    }

    fn expired_in(&self, wide: &[u64; BandEntries::MOST]) -> u64 {
        (1..self.load_limits.hold.entries.levels())
            .filter(|&l| self.reopen_gen[l - 1].load(Acquire) != wide[l - 1])
            .fold(0, |a, l| a | (OVER << l))
    }

    pub(super) fn refresh_near(&self, force: u64, can_raise: bool) {
        let (lim, e) = (&*self.load_limits, &self.load_limits.hold.entries);
        let reop = self.reopened.load(Relaxed);
        let active = force
            | if reop == 0 {
                0
            } else {
                reop & !self.expired_in(&lim.pools[self.pool].narrow.lock().wide_gen)
            };
        let mut near = (i64::MAX, i64::MAX, i64::MAX);
        for (at, (r, st)) in lim.readings(&self.load).enumerate() {
            let (h, cap) = st.read();
            if r.pool == self.pool && r.reads_sends() && cap.is_finite() {
                let low = (1..e.levels())
                    .filter(|&l| active & over_bit(at, l) != 0)
                    .fold(r.marks(e, e.levels() - 1, cap).0, |m, l| {
                        m.min(r.marks(e, l, cap).1)
                    });
                r.nears(lim.near(low, h), &mut near);
            }
        }
        let n = &self.load.near;
        if can_raise {
            n.state(near);
        } else {
            n.requests.fetch_min(near.0, SeqCst);
            n.tokens.fetch_min(near.1, SeqCst);
            n.left.fetch_min(near.2, SeqCst);
        }
    }

    fn lower_reopen(&self, was: u64, next: u64, newly: u64, lowered: &mut bool) -> u64 {
        let (lim, q) = (&*self.load_limits, self.load_limits.queue_rules);
        let ok =
            next & (NOT_READY | RETIRED) == 0 && (lim.enforced_queue_pools() >> self.pool) & 1 != 0;
        let g = u64::from(ok).wrapping_neg() & newly & was & !next;
        let lvls = if g == 0 { 1 } else { lim.hold.entries.levels() };
        let bits = (1..lvls).fold(0, |a, l| {
            let add = !has_room(was & q, l) && has_room(next & q, l);
            a | (u64::from(add).wrapping_neg() & g & (OVER << l))
        });
        if bits != 0 {
            self.refresh_near(bits, false);
            *lowered = true;
        }
        bits
    }

    /// Validates narrow caps against `wide_gen`: `Some(true)` during publication (queues for
    /// `end_wide`), `Some(false)` if active, or `None` after clearing expired bits so callers
    /// rerun judgment (`crossed_in` recurses, `rejudged_step` continues).
    fn lock_narrow(&self, narrow: u64, clear: u64) -> Option<bool> {
        if narrow == 0 {
            return Some(false);
        }
        let mut g = self.load_limits.pools[self.pool].narrow.lock();
        if g.publishing {
            g.settling.push((self.worker.0, self.worker.1));
            return Some(true);
        }
        let exp = self.expired_in(&g.wide_gen);
        drop(g);
        let clearable = exp & !self.narrow_closed.load(Relaxed);
        if narrow & !clear & self.reopened.load(Relaxed) & clearable == 0 {
            return Some(false);
        }
        self.reopened.fetch_and(!clearable, SeqCst);
        self.refresh_near(0, !self.load_limits.hold.follows());
        None
    }

    /// Updates narrow state and `load.near`; callers must forward `(old, new)` `prov_levels` to
    /// [`LoadLimits::moved`] or `PendingFree` (even when marks are unchanged) so `prov` never drifts.
    fn sync_reopened(
        &self,
        (was, next): (u64, u64),
        (newly, clear, narrow, ceil): ReopenTrack,
        (mut gained, prov, in_restate, lowered): (u64, bool, bool, bool),
    ) -> (u8, u8) {
        let (lim, prev) = (&*self.load_limits, self.reopened.load(Relaxed));
        let (q, lvls) = (lim.queue_rules, lim.hold.entries.levels());
        let keep = u64::from(next & (NOT_READY | RETIRED) == 0).wrapping_neg();
        let ev = lim.hold.entries.every_level();
        let n_unc = usize::from(keep != 0 && next & UNCOUNTED != 0) * lim.rules.len();
        let unc = (0..n_unc).fold(0, |a, i| {
            a | (u64::from(next & uncounted_bit(i) != 0) * (ev * over_bit(i, 0)))
        });
        let old_nc = self.narrow_closed.load(Relaxed);
        let add = u64::from(prov).wrapping_neg() & narrow & !was;
        let nc = (old_nc | add) & next & !ceil & !unc & keep;
        let drop_r = clear | (((next | old_nc) & !nc) & OVER_MASK) | unc;
        let mut reop = prev & !drop_r & keep;
        if nc != 0 && (lim.enforced_queue_pools() >> self.pool) & 1 != 0 {
            let g = keep & newly & was & !next;
            for l in 1..if g == 0 { 1 } else { lvls } {
                if !has_room(was & q, l) && has_room((next & !nc) & q, l) {
                    gained |= g & (OVER << l);
                }
            }
        }
        let mut gen_ch = false;
        if gained != 0 || (in_restate && nc != 0) {
            let mut g = lim.pools[self.pool].narrow.lock();
            for l in (1..lvls).filter(|&l| gained & (OVER << l) != 0) {
                let (b, gen) = (OVER << l, g.wide_gen[l - 1]);
                if self.reopen_gen[l - 1].swap(gen, AcqRel) != gen {
                    (reop, gen_ch) = (reop & !b, true);
                }
                reop |= gained & b;
            }
            if in_restate && g.publishing && (gained != 0 || nc != 0) {
                g.settling.push((self.worker.0, self.worker.1));
            }
        }
        self.reopened.store(reop, SeqCst);
        self.narrow_closed.store(nc, SeqCst);
        if reop != prev || gen_ch || lowered {
            self.refresh_near(0, in_restate || !lim.hold.follows());
        }
        let enf = nc != 0 && lim.enforced_queue_pools() & (1 << self.pool) != 0;
        let np = (1..if enf { lvls } else { 1 }).fold(0, |m, l| {
            m | (u8::from(!has_room(next & q, l) && has_room((next & !nc) & q, l)) << (l - 1))
        });
        (self.load.prov_levels.swap(np, SeqCst), np)
    }

    pub(super) fn judge_level(
        &self,
        (was, at, level): (u64, usize, usize),
        (rule, marks, held, added): (&LoadLimitRule, (f64, f64), (f64, f64), f64),
        pending: (i32, i32),
        (rule_over, (newly, clear, narrow, ceil)): (&mut u8, &mut ReopenTrack),
    ) -> bool {
        let (bit, lim) = (over_bit(at, level), &*self.load_limits);
        let at_ceil = lim.reaches(marks.0, held, added);
        let hard = u8::from(at_ceil) * 2;
        let still = || !lim.is_back(marks, held, added, 0.0);
        let nc_bit = || self.narrow_closed.load(Relaxed) & bit != 0;
        let reop = level > 0 && self.reopened.load(Relaxed) & bit != 0 && !nc_bit();
        *ceil |= u64::from(at_ceil) * bit;
        if *rule_over != 0 {
            let hw = was & bit != 0 && still() && !nc_bit();
            *rule_over = (*rule_over).max(hard).max(u8::from(hw) * 2);
            if *rule_over == 2 {
                *ceil |= bit;
            } else {
                let gen = || lim.pools[self.pool].narrow.lock().wide_gen[level - 1];
                if reop && self.reopen_gen[level - 1].load(Acquire) != gen() {
                    *clear |= bit;
                }
                *narrow |= bit;
            }
            return true;
        }
        *rule_over = if was & bit != 0 {
            let s = still();
            let track = level > 0 && rule.reads_sends() && marks.1 < marks.0 && marks.0.is_finite();
            let arm = !s && track && was & (NOT_READY | RETIRED | uncounted_bit(at)) == 0;
            *newly |= u64::from(arm) * bit;
            let nc = s && !at_ceil && nc_bit();
            *ceil |= u64::from(s && !nc) * bit;
            u8::from(s) + u8::from(s && !nc)
        } else if reop {
            let g = lim.pools[self.pool].narrow.lock();
            let (wg, c, pub_) = (g.wide_gen[level - 1], g.counts[level - 1], g.publishing);
            drop(g);
            let same = self.reopen_gen[level - 1].load(Acquire) == wg;
            *clear |= u64::from(!same) * bit;
            let enf = lim.enforced_queue_pools() & (1 << self.pool) != 0;
            let extra = pending.0 - if pub_ { pending.1 } else { 0 };
            let open = pending.0 <= 0 || (enf && is_narrow(c, pub_, extra));
            let over = same && marks.0.is_finite() && open && still();
            *narrow |= u64::from(over && !at_ceil) * bit;
            hard.max(u8::from(over))
        } else {
            hard
        };
        *rule_over != 0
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
        if !self.load_limits.reads_request() {
            return false;
        }
        let mut deferred = DeferredPanics::default();
        let guard = self.load.judging.lock();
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
            if self.load.restating.load(SeqCst) != turn {
                continue;
            }
            if !panicked_before && self.load.load_panicked.load(SeqCst) {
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

    /// Every write of a member's marks after its join goes through [`LoadLimits::mark_load`] or
    /// [`Self::remark`], so that [`LoadLimits::moved_over`] moves with it. Answers the marks before.
    #[inline]
    pub(super) fn mark(&self, marks: u64) -> u64 {
        self.load_limits.mark_load(&self.load, self.pool, marks)
    }

    /// Fails with the marks that stand where another write came first.
    #[inline]
    fn remark(&self, was: u64, next: u64) -> Result<u64, u64> {
        let over = &self.load.over;
        over.compare_exchange(was, next, SeqCst, SeqCst)
            .inspect(|_| self.load_limits.moved_over(self.pool, was, next))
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
        self.crossed_in(None, &mut deferred)
    }

    #[cold]
    #[inline(never)]
    fn crossed_in(&self, pending: Option<&mut PendingFree<'_>>, defer: &mut DeferredPanics) -> u64 {
        self.drain_panic();
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let (mut marks, mut track) = (0, (0, 0, 0, 0));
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
            let (held, added) = rule.live_with(&self.load, turn, held, stated, Some(defer));
            let mut rule_over = 0_u8;
            for level in 0..entries.levels() {
                let d = pending.as_deref().map_or((0, 0), |p| p.projected(level));
                let m = (rule, rule.marks(entries, level, cap), held, added);
                if self.judge_level((0, at, level), m, d, (&mut rule_over, &mut track)) {
                    marks |= over_bit(at, level);
                }
            }
        }
        // Rules read before load_panicked latched saw live load, not full: mark every finite limit.
        let pan = load_limits.panicked_marks(&self.load, self.pool, 0, false);
        (marks, track.2, track.3) = (marks | pan, track.2 & !pan, track.3 | pan);
        let Some(prov) = self.lock_narrow(track.2, track.1) else {
            return self.crossed_in(pending, defer);
        };
        let mut was = self.load.over.load(SeqCst);
        if was & marks != marks {
            was = self.mark(marks);
        }
        let p = self.sync_reopened((was, was | marks), track, (0, prov, false, false));
        let newly_set = marks & !was;
        if newly_set == 0 {
            load_limits.moved(self.pool, was, was, p);
            return 0;
        }
        self.mark_sizing_dirty();
        match pending {
            Some(pending) => {
                if pending.apply_closing(was, was | marks, p) {
                    load_limits.close(self.pool);
                }
            }
            None => {
                #[cfg(test)]
                super::tests::run_the_moved_step();
                load_limits.moved(self.pool, was, was | marks, p);
            }
        }
        // Full Dekker fence behind `Self::mark` (`SeqCst`) so any subsequent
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

    /// Reconciles overload marks on this member until both clearing CAS
    /// transitions (re-crossed before publishing `+free`) and newly added CAS
    /// marks (revalidated on live `candidate.in_flight` members) stabilize.
    #[cold]
    #[inline(never)]
    pub(super) fn stabilize(&self, notify_resized: bool) -> bool {
        self.stabilize_with(notify_resized, None)
    }

    /// When `settled` is `Some`, runs under `Admitted::kept` after `end_wide` so `load.near`
    /// serializes with `new_share` and only caps older than `settled` reopen.
    pub(super) fn stabilize_with(&self, notify_resized: bool, settled: Option<&[u64]>) -> bool {
        #[cfg(test)]
        super::tests::run_the_wait_step(
            self.load.judging.is_locked() && !self.load.judging.is_owned_by_current_thread(),
        );
        let mut deferred = DeferredPanics::default();
        let _judging = self.load.judging.lock();
        let mut reopen = 0;
        if let Some(settled) = settled {
            self.drain_panic();
            let (levels, q) = (
                self.load_limits.hold.entries.levels(),
                self.load_limits.queue_rules,
            );
            let exp = (1..levels)
                .filter(|&l| self.reopen_gen[l - 1].load(Acquire) < settled[l - 1])
                .fold(0, |a, l| a | (OVER << l));
            let nc = self.narrow_closed.swap(0, SeqCst);
            let reop = self.reopened.load(Relaxed);
            let over = self.load.over.load(SeqCst);
            for at in 0..usize::from(nc != 0) * self.load_limits.rules.len() {
                let mut held = over & over_bit(at, 0) != 0;
                for l in 1..levels {
                    let b = over_bit(at, l);
                    if nc & b == 0 {
                        held |= over & b != 0;
                    } else {
                        held |= reop & b != 0 && exp & b == 0;
                        reopen |= u64::from(!held) * b;
                    }
                }
            }
            let closed = (1..levels)
                .filter(|&l| !has_room((over & !reopen) & q, l))
                .fold(0, |a, l| a | (OVER << l));
            let drop_r = exp | nc | closed;
            if self.reopened.fetch_and(!drop_r, SeqCst) & drop_r != 0 || reopen != 0 {
                self.refresh_near(0, true);
            }
            self.load_limits
                .moved(self.pool, 0, 0, (self.load.prov_levels.swap(0, SeqCst), 0));
            if reopen == 0 || over & (NOT_READY | RETIRED) != 0 {
                return false;
            }
        }
        let mut pending = PendingFree::new(&self.load_limits, self.pool);
        let mut net_cleared = 0u64;
        let mut notify = notify_resized;
        let live = self.load.live_worker.is_some() || self.has_sends();
        let reads_full = loop {
            let step = self.rejudged_step(notify, reopen, &mut pending, &mut deferred);
            notify = false;
            reopen = 0;
            if step.deferred {
                break step.reads_full;
            }
            net_cleared = (net_cleared | step.cleared) & !step.added;
            let mut recrossed = 0u64;
            let mut recheck_panicked = false;
            if step.cleared != 0
                && (self.load.on.past(&self.load.near)
                    || self.load.in_flight_past_near_deferred(&mut deferred))
            {
                recrossed = self.crossed_in(Some(&mut pending), &mut deferred);
                net_cleared &= !recrossed;
                recheck_panicked = !step.reads_full && self.load.load_panicked.load(SeqCst);
            }
            if !live || (recrossed == 0 && step.added == 0 && !recheck_panicked) {
                break step.reads_full;
            }
        };
        #[cfg(test)]
        super::tests::run_the_flush_step();
        let flushed = pending.flush();
        if flushed
            && self.reopened.load(SeqCst) != 0
            && (self.load.on.past(&self.load.near)
                || self.load.in_flight_past_near_deferred(&mut deferred))
        {
            let _ = self.crossed_in(None, &mut deferred);
        }
        let enforced = self.load_limits.enforced_queue_pools() & (1 << self.pool) != 0;
        if flushed || (net_cleared != 0 && !enforced) {
            self.load_limits.latched();
            self.load_limits.owe();
            return true;
        }
        // A net clear that reopened no level can still let a smaller sized ticket fit.
        net_cleared != 0 && !reads_full && self.load_limits.resized(self.pool)
    }

    fn rejudged_step(
        &self,
        notify_resized: bool,
        reopen: u64,
        pending: &mut PendingFree<'_>,
        deferred: &mut DeferredPanics,
    ) -> RecheckStep {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut lowered = false;
        loop {
            #[cfg(test)]
            super::tests::run_the_room_step();
            let turn = self.load.restating.load(SeqCst);
            // A restate under way holds its sends in neither the tally nor what it states.
            if turn & 1 != 0 {
                if self.load.leave_to_restate(turn) {
                    if load_limits.reads_request() {
                        self.invalidate_rooms();
                    }
                    self.mark_sizing_dirty();
                    return RecheckStep {
                        cleared: 0,
                        added: 0,
                        deferred: true,
                        reads_full: true,
                    };
                }
                continue;
            }
            let panicked_before = self.load.load_panicked.load(SeqCst);
            self.drain_panic();
            let was = self.load.over.load(SeqCst);
            let (mut next, mut rtrack) = (was, (0, 0, 0, 0));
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
                    rule.live_with(&self.load, turn, held, stated, Some(&mut *deferred))
                } else {
                    (held, 0.0)
                };
                if cap.is_finite() && added == f64::INFINITY {
                    reads_full = true;
                }
                let mut rule_over = 0_u8;
                for (level, slot) in row[..entries.levels()].iter_mut().enumerate() {
                    let (over, back) = rule.marks(entries, level, cap);
                    if track && !cap.is_infinite() {
                        *slot = load_limits.room_of(over, held, added);
                    }
                    if !rule.reads_sends() {
                        continue;
                    }
                    let bit = over_bit(at, level);
                    let m = (rule, (over, back), held, added);
                    let (j, d) = ((was & !reopen, at, level), pending.projected(level));
                    if self.judge_level(j, m, d, (&mut rule_over, &mut rtrack)) {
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
            if load_limits.reads_request()
                && self.store_rooms(&rooms)
                && was & (NOT_READY | RETIRED) == 0
            {
                self.mark_sizing_dirty();
                if !reads_full {
                    let _ = load_limits.resized(self.pool);
                }
            }
            if next == was {
                if self.load.load_panicked.load(SeqCst)
                    && (!panicked_before || self.load.over.load(SeqCst) != was)
                {
                    continue;
                }
                let p = self.sync_reopened((was, next), rtrack, (0, false, false, lowered));
                load_limits.moved(self.pool, was, was, p);
                // A smaller part can let a ticket fit without clearing a mark.
                self.mark_sizing_dirty();
                if notify_resized && !reads_full {
                    let _ = load_limits.resized(self.pool);
                }
                return RecheckStep {
                    cleared: 0,
                    added: 0,
                    deferred: false,
                    reads_full,
                };
            }
            let Some(prov) = self.lock_narrow(rtrack.2, rtrack.1) else {
                continue;
            };
            let gained = self.lower_reopen(was, next, rtrack.0, &mut lowered);
            #[cfg(test)]
            super::tests::run_the_rejudge_step();
            match self.remark(was, next) {
                Ok(_) => {
                    self.mark_sizing_dirty();
                    let p = self.sync_reopened((was, next), rtrack, (gained, prov, false, lowered));
                    let added = next & !was;
                    let cleared = was & !next;
                    let mid = was | next;
                    if cleared != 0 {
                        pending.defer(mid, next);
                    }
                    let rel = pending.defer_prov(p.0 & !p.1);
                    let pp = p.0 & !rel;
                    if (added != 0 || pp != p.1) && pending.apply_closing(was, mid, (pp, p.1)) {
                        load_limits.close(self.pool);
                    }
                    // Full Dekker fence behind both set and clear CAS transitions so
                    // the follow-up `worker.load()` (`Acquire`) read is totally
                    // ordered against racing `SeqCst` increments and decrements.
                    fence(SeqCst);
                    return RecheckStep {
                        cleared,
                        added,
                        deferred: false,
                        reads_full,
                    };
                }
                Err(_) => continue,
            }
        }
    }

    /// Keep marks set or cleared since this restate began, then check any mark
    /// we cleared. Answers `(cleared, gained)`: whether this restate cleared an
    /// overload mark and whether it freed queue room past the turns out (`LoadLimits::moved`).
    pub(super) fn restated(&self, read: u64, is: u64, track: ReopenTrack) -> (bool, bool) {
        let mut was = read;
        let mut lowered = false;
        loop {
            let moved = was ^ read;
            let next = ((is & !moved) | (was & moved)) | (was & RETIRED);
            let gained = self.lower_reopen(was, next, track.0, &mut lowered);
            match self.remark(was, next) {
                Ok(_) => {
                    #[cfg(test)]
                    super::tests::run_the_reopen_cas_step(was & !next & OVER_MASK != 0);
                    let p = self.sync_reopened((was, next), track, (gained, true, true, lowered));
                    let mut cleared = was & !next & !(UNCOUNTED | UNREPORTED) != 0;
                    let mut gained = false;
                    if was != next || p.0 != p.1 {
                        gained = self.load_limits.moved(self.pool, was, next, p);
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
        let _judging = self.load.judging.lock();
        let _ = self.clear_narrow();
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
        // A pick that finds these bits set moves no count, so it must find the count moved too.
        let _judging = self.load.judging.lock();
        let p = (self.clear_narrow(), 0);
        let _turn = Turn::begin(&self.load.restating);
        let was = self.mark(UNCOUNTED | RETIRED);
        drop(_turn);
        self.load_limits.moved(self.pool, was, was | UNCOUNTED, p);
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
