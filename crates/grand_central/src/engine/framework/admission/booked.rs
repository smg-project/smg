//! Each waiting ticket reserves a turn on its pools; arrivals take none, and a booking puts the
//! part on the picked workers before any turn is given back.

use std::{
    collections::hash_map::{Entry, OccupiedEntry},
    sync::{
        atomic::{
            AtomicBool, AtomicI64, AtomicU32, AtomicU64,
            Ordering::{Relaxed, SeqCst},
        },
        Arc, OnceLock, Weak,
    },
};

use arc_swap::{ArcSwapOption, Guard};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use smg_worker::identity::basic::Worker;

pub(crate) use self::{DECODE_POOL as DECODES, FIRST_POOL as FIRST};
#[cfg(feature = "controller")]
use super::put_out::OfLease;
use super::{
    crossed_for, fits, has_room,
    limits::{self, Charged},
    member_among, reaches,
    worker::one,
    Admitted, BookedSlot, CreditWindow, DeferredPayloads, Engine, Hold, LoadDefer, LoadLimitRule,
    LoadLimits, Part, Senders, Since, WorkerLoad, BEFORE_COUNT, OVER_MASK, REVISION, UNLISTED,
    WAITS,
};
use crate::{
    engine::{
        decision::{Decision, Target},
        decision_engine::HeldDecision,
        view::{Phase, WorkerId},
    },
    tracking::lease::{Lease, Outcome, Side, TransportClass},
};

pub(crate) const ENCODERS: u8 = 1 << LoadLimits::ENCODERS;

/// Shared across the gateway's documents. Zero is available, a room number
/// reserves the pass for a turn, and the maximum marks a request that passed.
#[derive(Clone, Debug, Default)]
pub(crate) struct FirstPass(Arc<AtomicU64>);

impl FirstPass {
    const USED: u64 = u64::MAX;

    #[cold]
    fn take(&self, by: u64) -> bool {
        self.0.compare_exchange(0, by, SeqCst, SeqCst).is_ok()
    }

    pub(crate) fn finish(&self, by: u64, taken: bool) {
        let next = if taken { Self::USED } else { 0 };
        let _ = self.0.compare_exchange(by, next, SeqCst, SeqCst);
    }
}

impl LoadLimits {
    pub(crate) const fn hold(&self) -> &Hold {
        &self.hold
    }

    #[inline(always)]
    pub(crate) fn open(&self) -> bool {
        self.passes(REVISION - 1)
    }

    pub(crate) fn open_at(&self, level: usize) -> bool {
        self.passes(WAITS | crossed_for(level) | BEFORE_COUNT)
    }

    #[inline(always)]
    fn passes(&self, mask: u64) -> bool {
        match self.latch.load(Relaxed) & mask {
            0 => true,
            BEFORE_COUNT => self.first.take(FirstPass::USED),
            _ => false,
        }
    }

    pub(crate) fn before_count(&self) -> bool {
        self.hold.follows() && self.latch.load(Relaxed) & BEFORE_COUNT != 0
    }

    pub(super) fn waiting_for_count(&self) -> bool {
        self.before_count() && self.first.0.load(SeqCst) != 0
    }

    pub(crate) fn pass_first(&self) -> bool {
        !self.before_count() || self.first.take(FirstPass::USED)
    }

    pub(crate) fn took_first_turn(&self) {
        if self.before_count() {
            self.first.finish(self.number, true);
        }
    }

    /// Says whether a ticket of the admission waits for the model: the
    /// word a request of a held band reads first ([`Self::open`]).
    pub(crate) fn waits(&self, any: bool) {
        if any {
            self.latch.fetch_or(WAITS, SeqCst);
        } else {
            self.latch.fetch_and(!WAITS, SeqCst);
        }
    }

    pub(crate) fn unstaffed(&self) -> bool {
        self.unstaffed_on(FIRST | DECODES)
    }

    pub(crate) fn unstaffed_on(&self, road: u8) -> bool {
        let required = road & self.filtered_pools;
        self.members.iter().enumerate().any(|(pool, members)| {
            required & (1 << pool) != 0 && members.load(Relaxed) & !UNLISTED == 1
        })
    }

    /// Whether no list of a pool the load limits read stands, said once: the
    /// host dropped the list that was asked, and no request was judged
    /// over the next one yet. So it is where no request asked the load limits
    /// at all: a ticket that waits across a pushed document stands on
    /// the later document's load limits, which no request was judged over.
    /// Such a pool's load limits count no worker, and a request alone asks a
    /// list. The word is taken at its read, and the next whole pass of
    /// the load limits says it again while it holds: the file of tickets gives
    /// one ticket its turn by it, whose request has the list asked.
    ///
    /// The word is a pair's two pools': a load limit of the encoders
    /// counts no sends, so their pool says it to nobody.
    pub(crate) fn unlisted(&self) -> bool {
        let mut said = false;
        for (pool, members) in self.members.iter().enumerate() {
            if self.queue_pools & (1 << pool) == 0 {
                continue;
            }
            if members.load(Relaxed) & UNLISTED != 0 {
                said |= members.fetch_and(!UNLISTED, Relaxed) & UNLISTED != 0;
            }
        }
        said
    }

    pub(crate) const fn number(&self) -> u64 {
        self.number
    }

    pub(crate) const fn prices_sends(&self) -> bool {
        self.queue_pools != 0
    }

    /// The turn is counted before it is judged, so two tickets woken together never take the one
    /// worker with room; a failed turn sets the latch from the counts as they stand, never blind.
    pub(crate) fn book(&self, part: impl Booked, pools: u8) -> bool {
        let level = part.level();
        let enforced = self.enforced_queue_pools();
        let on = pools & enforced & (FIRST | DECODES);
        let mut stands = true;
        for (pool, room) in self.pools.iter().enumerate() {
            let bit = 1 << pool;
            if enforced & bit == 0 {
                continue;
            }
            let out = if on & bit == 0 {
                room.turns_out.load(SeqCst)
            } else {
                room.turns_out.fetch_add(1, SeqCst)
            };
            #[cfg(test)]
            super::tests::run_the_set_step();
            let unbooking = self.unbooking_closed();
            let free = room.free.get(level).map_or(0, |free| free.load(SeqCst));
            stands &= !unbooking && i64::from(free) > i64::from(out);
        }
        if stands && self.before_count() {
            stands = self.first.take(self.number);
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) == 0 {
                continue;
            }
            if stands {
                self.close(pool);
            } else {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if !stands {
            self.latched();
        }
        stands
    }

    #[inline(never)]
    pub(crate) fn candidate(&self, part: impl Booked) -> bool {
        if self.waiting_for_count() {
            return false;
        }
        let level = part.level();
        let enforced = self.enforced_queue_pools();
        self.pools.iter().enumerate().all(|(pool, room)| {
            if enforced & (1 << pool) == 0 {
                return true;
            }
            let out = room.turns_out.load(SeqCst);
            if self.unbooking_closed() {
                return false;
            }
            let free = room.free.get(level).map_or(0, |free| free.load(SeqCst));
            i64::from(free) > i64::from(out)
        })
    }

    /// Ends a turn on the pools of `pools`: the request's placing call
    /// picked its workers, or gave the request up. Where a level stands
    /// closed the latch is set by the counts again ([`Self::latched`]),
    /// and an order that waits is owed a wake ([`Self::owe`]): its next
    /// ticket may take the turn.
    pub(crate) fn unbook(&self, pools: u8) {
        if self.unbook_quiet(pools) {
            self.owe();
        }
    }

    /// [`Self::unbook`] without setting the shared `owes` flag. Returns whether a turn was released.
    pub(crate) fn unbook_quiet(&self, pools: u8) -> bool {
        if self.before_count() {
            self.first.finish(self.number, false);
        }
        let on = pools & self.enforced_queue_pools() & (FIRST | DECODES);
        if on == 0 {
            return false;
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) != 0 {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if self.latch.load(SeqCst) & self.hold.entries.every_level() != 0 {
            self.latched();
        }
        true
    }

    #[inline(always)]
    pub(crate) fn has_waiters(&self) -> bool {
        self.latch.load(SeqCst) & WAITS != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Measure {
    pub(crate) room: f64,
    pub(crate) request_room: f64,
    pub(crate) whole: f64,
    pub(crate) request: f64,
    pub(crate) token: f64,
    pub(crate) uncached: f64,
    pub(crate) request_terms: super::RequestTerms,
    pub(crate) pool: u8,
}

impl Measure {
    pub(crate) const NONE: Self = Self {
        room: 0.0,
        request_room: f64::INFINITY,
        whole: 0.0,
        request: 0.0,
        token: 0.0,
        uncached: 0.0,
        request_terms: super::RequestTerms {
            prompt: 0.0,
            output: 0.0,
        },
        pool: 0,
    };

    pub(crate) const FULL: Self = Self {
        pool: u8::MAX,
        ..Self::NONE
    };

    /// What a sum of the judgment may be off by, as a share of the whole ceiling and the part: far
    /// over what its additions round by, far under any part.
    const ROUNDING: f64 = 1e-9;

    #[inline(always)]
    pub(crate) fn full(&self) -> bool {
        self.pool != 0 && (self.room <= 0.0 || self.request_room <= 0.0)
    }

    /// None where the part cannot fit there; a part within a rounding of either bound leaves none
    /// where it fits.
    #[inline(always)]
    pub(crate) fn left_by(&self, part: Part, pools: u8) -> Option<f64> {
        let mut req_left = f64::INFINITY;
        let asked = if pools & self.pool == 0 {
            req_left = self.request_room;
            0.0
        } else {
            let p = Left(part).whole();
            let req = self.request_terms.load_of(part.tokens, p.output);
            if req >= self.request_room {
                return None;
            }
            if req > 0.0 {
                req_left = self.request_room - req;
            }
            let whole = self.request + f64::from(p.tokens) * self.token;
            whole + f64::from(p.uncached) * self.uncached
        };
        if self.room.is_infinite() {
            return Some(req_left.min(self.request_room));
        }
        let left = self.room - asked;
        if left >= 0.0 && asked <= self.whole {
            return Some(left.min(req_left));
        }
        let rounding = Self::ROUNDING * (self.whole + asked);
        (-left <= rounding || asked > self.whole - rounding).then_some(0.0)
    }
}

pub(crate) trait Booked: Copy {
    fn whole(self) -> Part;

    #[inline(always)]
    fn level(self) -> usize {
        0
    }
}

impl LoadLimits {
    /// Checks `part` against `load` on a steady restate turn; where `rejudge`, asks an in-flight
    /// restate to recheck on exit and retries if it already finished.
    fn takes(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        rejudge: bool,
    ) -> bool {
        let turn = load.restating.load(SeqCst);
        if !has_room(load.over.load(SeqCst) & self.queue_rules, level) {
            return false;
        }
        if turn & 1 != 0 {
            return rejudge && self.takes_after_restate(load, pool, (level, part), turn);
        }
        let takes = self.takes_rules(load, pool, (level, part), turn);
        let next = load.restating.load(SeqCst);
        if next == turn {
            return takes;
        }
        rejudge && self.takes_after_restate(load, pool, (level, part), next)
    }

    #[inline(always)]
    fn takes_rules(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        turn: u32,
    ) -> bool {
        let counted = self.counted(pool, part);
        let mut rules = self.readings(load);
        rules.all(|(rule, stated)| {
            if rule.pool != pool {
                return true;
            }
            let counts_request = rule.reads_request() && !self.counts_nothing(rule);
            if counts_request && !rule.room_for(level, stated, (part.tokens, part.output)) {
                return false;
            }
            if !rule.reads_sends() {
                return true;
            }
            let (held, cap) = stated.read();
            let (held, added) = rule.live(load, turn, held, stated);
            let marks = rule.marks(&self.hold.entries, level, cap);
            if counts_request
                && rule.request_terms.load_of(part.tokens, part.output)
                    >= self.room_of(marks.0, held, added)
            {
                return false;
            }
            let asked = rule.added(counted);
            if fits(asked, cap, 0.0) {
                fits(held.0 + added + asked, marks.0, 0.0)
            } else {
                self.is_back(marks, held, added, 0.0)
            }
        })
    }

    #[cold]
    #[inline(never)]
    fn takes_after_restate(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        mut turn: u32,
    ) -> bool {
        loop {
            if !has_room(load.over.load(SeqCst) & self.queue_rules, level) {
                return false;
            }
            if turn & 1 != 0 {
                if load.leave_to_restate(turn) {
                    return false;
                }
                turn = load.restating.load(SeqCst);
                continue;
            }
            let takes = self.takes_rules(load, pool, (level, part), turn);
            let next = load.restating.load(SeqCst);
            if next == turn {
                return takes;
            }
            turn = next;
        }
    }

    pub(super) fn counted(&self, pool: usize, part: Part) -> (i64, i64, i64) {
        let left = if pool == 0 && self.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            0
        };
        one(part, left)
    }

    fn room_on(&self, level: usize, at: usize, rule: &LoadLimitRule) -> Option<(f64, Measure)> {
        let members = self.pools.get(rule.pool)?.sizing.as_ref()?.members();
        let mut whole = f64::INFINITY;
        let mut best: Option<(f64, f64, f64, f64)> = None;
        let mut keep = |s: f64, q: f64, m: f64| {
            let t = s.min(q);
            best = Some(best.map_or((s, q, t, m), |(a, b, most, at)| {
                let (most, at) = if t > most { (t, m) } else { (most, at) };
                (a.max(s), b.max(q), most, at)
            }));
        };
        for member in members.iter() {
            if !has_room(member.over.load(SeqCst) & self.queue_rules, level) {
                continue;
            }
            let turn = member.restating.load(SeqCst);
            let stated = member.stated.get(at)?;
            let (held, cap) = stated.read();
            if cap.is_infinite() {
                return None;
            }
            let mark = self.hold.entries.ceiling_of(level, cap);
            let req = if rule.reads_request() {
                stated.room(level)
            } else {
                f64::INFINITY
            };
            if !rule.reads_sends() {
                if req == f64::INFINITY {
                    return None;
                }
                whole = whole.min(cap);
                keep(f64::INFINITY, req, mark);
                continue;
            }
            let ((used, _), added) = rule.live(member, turn, held, stated);
            let load = used + added;
            let room = if reaches(load, mark, 0.0) {
                (mark - load).min(0.0)
            } else {
                mark - load
            };
            whole = whole.min(cap);
            keep(room, req, mark);
        }
        let (room, request_room, most, mark) = best?;
        let measure = Measure {
            room,
            request_room,
            whole,
            request: rule.terms.sent_requests + rule.terms.in_flight,
            token: rule.terms.sent_tokens,
            uncached: rule.uncached,
            request_terms: rule.request_terms,
            pool: 1 << rule.pool,
        };
        Some((most / mark, measure))
    }

    #[inline(never)]
    pub(crate) fn measure(&self, level: usize) -> Measure {
        if self.waiting_for_count() || self.closed() & crossed_for(level) != 0 {
            return Measure::FULL;
        }
        let enforced = self.enforced_queue_pools();
        let rules = self.rules.iter().enumerate().filter(|(_, rule)| {
            enforced & (1 << rule.pool) != 0
                && !self.counts_nothing(rule)
                && (rule.reads_sends() || rule.reads_request())
        });
        let measures = rules.filter_map(|(at, rule)| self.room_on(level, at, rule));
        let tightest = measures.min_by(|a, b| a.0.total_cmp(&b.0));
        tightest.map_or(Measure::NONE, |(_, measure)| measure)
    }

    #[inline(never)]
    pub(crate) fn fits(&self, part: impl Booked, pools: u8) -> bool {
        let on = pools & self.enforced_queue_pools();
        self.candidate(part)
            && (0..self.pools.len())
                .filter(|pool| on & (1 << pool) != 0)
                .all(|pool| self.taken_on(pool, (part.level(), part.whole()), true))
    }

    pub(super) fn taken_on(&self, pool: usize, asked: (usize, Part), rejudge: bool) -> bool {
        let Some(sizing) = self.pools.get(pool).and_then(|room| room.sizing.as_deref()) else {
            return true;
        };
        sizing
            .members()
            .iter()
            .any(|member| self.takes(member, pool, asked, rejudge))
    }
}

impl Booked for Part {
    #[inline(always)]
    fn whole(self) -> Part {
        self
    }
}

/// A part that states zero tokens left to prefill counts at its whole prompt here, as a request
/// with no estimate does.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Left(pub(crate) Part);

impl Booked for Left {
    #[inline(always)]
    fn whole(self) -> Part {
        let mut p = self.0;
        if p.uncached == 0 {
            p.uncached = p.tokens;
        }
        p
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Under<B> {
    pub(crate) part: B,
    pub(crate) level: usize,
}

impl<B: Booked> Booked for Under<B> {
    #[inline(always)]
    fn whole(self) -> Part {
        self.part.whole()
    }

    #[inline(always)]
    fn level(self) -> usize {
        self.level
    }
}

const SHARDS: usize = 16;

/// One request whose part stands on the workers that its placing call
/// picked: the member it stands on in each pool, the pools where it still
/// stands, and whether its decodes' part stands on to the decode's send
/// ([`Admitted::books_to_send`]).
#[derive(Debug)]
struct Booking {
    /// `None` where no load limit counts the picked worker there, and where the part was never put
    /// on that pool.
    on: [Option<Arc<Since>>; 2],
    part: Part,
    /// The tokens of the part left to prefill, as the first pool's member counts them;
    /// the whole prompt under unsized limits, so a later sized document counts the booking.
    left: i64,
    pools: u8,
    to_send: bool,
    /// State of this single booking's `candidate.in_flight` unsent unit once a
    /// primary `Placed::guard` or `Placed::ahead` transfers it to `worker.load()`.
    in_flight: Option<super::UnsentInFlight>,
}

impl Booking {
    const fn left_in(&self, pool: usize) -> i64 {
        if pool == 0 {
            self.left
        } else {
            0
        }
    }

    #[inline(always)]
    fn put<const POOL: usize>(
        &mut self,
        senders: &Senders,
        load_limits: &Arc<LoadLimits>,
        named: (WorkerId, u16),
    ) {
        let Some(member) = member_among(senders, load_limits, POOL, named) else {
            return;
        };
        let left = if POOL == 0 { self.left } else { 0 };
        let kept = if member.owns_slot() {
            member.picked_as_owner::<POOL>(self.part, left);
            Arc::clone(member)
        } else if let Some(owner) = member.picked_slow(self.part, left) {
            owner.unwrap_or_else(|| Arc::clone(member))
        } else {
            return;
        };
        self.on[POOL] = Some(kept);
    }

    fn take_pools(&mut self, pools: u8) -> (u8, bool) {
        let ending = self.pools & pools;
        self.pools &= !pools;
        let release_first_in_flight = ending & FIRST_POOL != 0
            && match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(true),
            };
        (ending, release_first_in_flight)
    }

    fn ends(&mut self, pools: u8) {
        let (ending, release_first_in_flight) = self.take_pools(pools);
        for (pool, member) in self.on.iter().enumerate() {
            if ending & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.unpicked(
                        self.part,
                        self.left_in(pool),
                        pool == 0 && release_first_in_flight,
                    );
                }
            }
        }
    }

    fn take_ending(&mut self, pools: u8) -> Ending {
        let (ending, release_first_in_flight) = self.take_pools(pools);
        let on = std::array::from_fn(|pool| {
            (ending & (1 << pool) != 0)
                .then(|| {
                    self.on[pool]
                        .as_ref()
                        .map(|member| (Arc::clone(member), self.left_in(pool)))
                })
                .flatten()
        });
        Ending {
            on,
            part: self.part,
            release_first_in_flight,
        }
    }

    fn ends_without_rejudge(&mut self, pools: u8) {
        let (ending, release_first_in_flight) = self.take_pools(pools);
        for (pool, member) in self.on.iter().enumerate() {
            if ending & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.unpicked_without_rejudge(
                        self.part,
                        self.left_in(pool),
                        pool == 0 && release_first_in_flight,
                    );
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn split_pool(&mut self, pool: u8) -> Self {
        let (mut on, at) = ([None, None], usize::from(pool == DECODES));
        let pools = self.pools & pool;
        self.pools &= !pool;
        on[at].clone_from(&self.on[at]);
        let in_flight = self.in_flight.take_if(|_| pools & FIRST_POOL != 0);
        Self {
            on,
            pools,
            part: self.part,
            left: self.left,
            to_send: false,
            in_flight,
        }
    }

    /// Converts on the slot's owner if it matches `went` and belongs to `generation` or newer.
    #[inline(always)]
    fn sent(
        &mut self,
        admitted: &Admitted,
        (pool, at): (u8, usize),
        went: (WorkerId, u16),
        (part, held): (Part, Option<u32>),
        (turn_before, after, writes): (Option<u32>, Option<u64>, &super::CreditWrites),
        converting: bool,
    ) -> bool {
        let release_in_flight = if pool == FIRST_POOL {
            match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(false),
            }
        } else {
            false
        };
        let member = self.on[at].take();
        if self.on[1 - at].is_some() {
            drop(self.on[1 - at].take());
        }
        let Some(member) = member else {
            return false;
        };
        let booked_part = self.part;
        let left = if at == 0 { self.left } else { 0 };
        let generation = admitted.generation;
        let superseded = admitted.is_superseded();
        if member.load_limits.generation != generation {
            let window = writes.window(after.unwrap_or_else(|| admitted.restate_epoch()));
            return Self::sent_taken_over(
                admitted,
                &member,
                (booked_part, left, release_in_flight, converting),
                (generation, superseded, went),
                (part, held),
                window,
            );
        }
        let load = &*member.load;
        let slot = &*load.slot;
        let owner_guard = slot.owner.lock();
        if slot.generation.load(Relaxed) != generation {
            drop(owner_guard);
            let window = writes.window(after.unwrap_or_else(|| admitted.restate_epoch()));
            return Self::sent_taken_over(
                admitted,
                &member,
                (booked_part, left, release_in_flight, converting),
                (generation, superseded, went),
                (part, held),
                window,
            );
        }
        let memberships = member.memberships(went);
        if memberships == 0 {
            drop(owner_guard);
            return Self::sent_missed(&member, booked_part, left, release_in_flight, converting);
        }
        let sent_left = member.left_of(part, held);
        let shifted = booked_part.tokens != part.tokens || left != sent_left;
        let restate_moved =
            turn_before.is_some_and(|t| t & 1 != 0 || load.restating.load(SeqCst) != t);
        if !restate_moved && !shifted {
            slot.sent.add_locked(&owner_guard, part, sent_left);
            if release_in_flight && member.pool == 0 {
                load.add_unsent(-1);
            }
            if converting {
                slot.convert_exited.add(booked_part, left);
            }
            drop(owner_guard);
            member.mark_sizing_dirty();
            #[cfg(test)]
            super::tests::run_the_room_step();
            if load.room_lock.is_some() && member.load_limits.takes_ends {
                member.refreshed_room();
            }
        } else {
            let window = writes.window(after.unwrap_or_else(|| admitted.restate_epoch()));
            member.went_slow_locked(
                owner_guard,
                went.1,
                (booked_part, left),
                (part, sent_left),
                (restate_moved, window),
                (release_in_flight, converting),
            );
        }
        if (release_in_flight && load.live_worker.is_some())
            || load.over.load(SeqCst) & OVER_MASK != 0
        {
            member.recheck_marks();
            member.recheck_owner_marks();
        }
        if memberships > 1 || superseded {
            let window = writes.window(after.unwrap_or_else(|| admitted.restate_epoch()));
            admitted.sent_beside(went, part, held, &member, window);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn sent_missed(
        member: &Since,
        booked_part: Part,
        left: i64,
        release_in_flight: bool,
        converting: bool,
    ) -> bool {
        member.load.on.less(one(booked_part, left));
        if release_in_flight && member.pool == 0 {
            member.load.add_unsent(-1);
        }
        if converting {
            member.load.convert_exited.add(booked_part, left);
        }
        member.rejudge_slot();
        false
    }

    #[cold]
    #[inline(never)]
    fn sent_taken_over(
        admitted: &Admitted,
        member: &Since,
        (booked_part, left, release_in_flight, converting): (Part, i64, bool, bool),
        (generation, superseded, went): (u64, bool, (WorkerId, u16)),
        (part, held): (Part, Option<u32>),
        window: CreditWindow<'_>,
    ) -> bool {
        let drop_unsent = release_in_flight && member.pool == 0;
        let owner = member
            .owner_slow()
            .filter(|o| o.load_limits.generation >= generation);
        let memberships = owner.as_ref().map_or(0, |o| o.memberships(went));
        let Some(owner) = owner.filter(|_| memberships != 0) else {
            if drop_unsent {
                member.load.add_unsent(-1);
            }
            member.load.on.less(one(booked_part, left));
            if converting {
                member.load.convert_exited.add(booked_part, left);
            }
            member.rejudge_slot();
            return false;
        };
        owner.went(
            went.1,
            (booked_part, left),
            (part, owner.left_of(part, held)),
            (Some(1), window),
            || {
                if drop_unsent {
                    member.load.add_unsent(-1);
                }
                if converting {
                    member.load.convert_exited.add(booked_part, left);
                }
            },
        );
        owner.recheck_slot();
        if memberships > 1 || superseded || owner.load_limits.generation != generation {
            admitted.sent_beside(went, part, held, &owner, window);
        }
        true
    }
}

struct Ending {
    on: [Option<(Arc<Since>, i64)>; 2],
    part: Part,
    release_first_in_flight: bool,
}

impl Ending {
    fn unpick(self) {
        for (pool, entry) in self.on.into_iter().enumerate() {
            if let Some((member, left)) = entry {
                member.unpicked(self.part, left, pool == 0 && self.release_first_in_flight);
            }
        }
    }
}

/// The key a booking is kept under: its request's seed, or the number of
/// its request's lease. The value says which of the two it is. A host
/// states a request's seed and a store mints a lease's number, so one
/// number may be both: a booking kept under the one is never found under
/// the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    Seed(u64),
    Lease(u64),
}

/// A booking as a word names it apart from its lease: the lease's generation, whose document
/// keeps the booking, and the booking's key in that document's table.
pub(crate) type BookingKey = (u64, Key);

/// The pool of a plan's one list, and of a pair's prefills, as a booking
/// on an admission's load limits names its pools: the pool a single's word or a
/// prefill's ends a booking on.
pub(crate) const FIRST_POOL: u8 = 1;
pub(crate) const DECODE_POOL: u8 = 2;

pub(crate) const fn pool_of(side: Side) -> u8 {
    match side {
        Side::Single | Side::Prefill => FIRST_POOL,
        Side::Decode => DECODE_POOL,
        Side::Encode => 0,
    }
}

/// The key a request's booking is kept under, by the `decision` and the
/// `lease` its host lends of it, where the pick bears the word that the
/// request's part stands booked on an admission's load limits. A single
/// request's is its seed: its booking is kept ahead of its lease. A
/// pair's is its lease, which every word of the pair is told under, a
/// decode decided again too, and whose number both sides' leases bear.
///
/// It takes the two by themselves and not the held decision whole: a
/// caller on a cold road that hands that value on by its address has it
/// built in memory on its road in line too.
pub(crate) fn booked(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    pick.targets.booked().then_some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

pub(crate) fn key(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    Some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct KeptOffer(Weak<LoadLimits>, Part, u8, i32);

#[derive(Debug, Default)]
struct Standing {
    booked: FxHashMap<Key, Booking>,
    charged: FxHashMap<Key, Charged>,
    /// A chosen decode awaits issue ([`Admitted::stands_chosen`]). The prefill's end or
    /// release drops the pair's charge only while it is here ([`Admitted::never_went`]).
    chosen: FxHashMap<Key, Charged>,
    asked: FxHashMap<Key, Charged>,
    #[cfg(feature = "controller")]
    outs: FxHashMap<u64, OfLease>,
}

impl Standing {
    /// Keeps under `key` the booking that `made` makes
    /// ([`Admitted::record`]): the answer is whether it is kept. A key
    /// that keeps one already makes none.
    #[inline(always)]
    fn record(&mut self, key: Key, made: impl FnOnce() -> Booking) -> bool {
        match self.booked.entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(free) => {
                free.insert(made());
                true
            }
        }
    }

    /// One lookup lets [`Admitted::unbook`] and [`Bookings::left`] read and remove a booking.
    /// Skip empty maps because a vacant entry can allocate even on the first miss.
    /// A miss in a nonempty map may grow it as the next booking would. Expect misses
    /// on release after dispatch, a second end of the same pool, or a lease with no booking.
    #[inline(always)]
    fn record_of(&mut self, key: Key) -> Option<OccupiedEntry<'_, Key, Booking>> {
        if self.booked.is_empty() {
            return None;
        }
        match self.booked.entry(key) {
            Entry::Occupied(record) => Some(record),
            Entry::Vacant(_) => None,
        }
    }
}

pub(super) type SlotKey = (Arc<(Box<str>, Box<str>)>, usize, super::Key);
type SlotMap = (FxHashMap<SlotKey, Weak<BookedSlot>>, usize);

/// Lock order: `Slots::map` -> `BookedSlot::owner`.
#[derive(Debug)]
pub(super) struct Slots {
    map: Mutex<SlotMap>,
    restate_clock: AtomicU64,
}

impl Default for Slots {
    fn default() -> Self {
        Self {
            map: Mutex::default(),
            restate_clock: AtomicU64::new(1),
        }
    }
}

pub(super) type SlotClaim<'a> = (MutexGuard<'a, SlotMap>, Arc<BookedSlot>, Option<SlotKey>);

impl Slots {
    #[inline(always)]
    pub(super) fn restate_epoch(&self) -> u64 {
        self.restate_clock.load(SeqCst)
    }

    pub(super) fn next_restate(&self) -> u64 {
        self.restate_clock.fetch_add(1, SeqCst) + 1
    }

    pub(super) fn claim<'a>(
        self: &'a Arc<Self>,
        limits: &LoadLimits,
        pool: usize,
        worker_key: super::Key,
        worker: &Arc<dyn Worker>,
    ) -> SlotClaim<'a> {
        let mut guard = self.map.lock();
        let key = (Arc::clone(&limits.family), pool, worker_key);
        if let Some(slot) = guard.0.get(&key).and_then(Weak::upgrade) {
            if slot.worker.ptr_eq(&Arc::downgrade(worker))
                && slot.generation.load(SeqCst) != limits.generation
            {
                return (guard, slot, None);
            }
        }
        if guard.0.len() >= guard.1 {
            guard.0.retain(|_, slot| slot.strong_count() != 0);
            guard.1 = 2 * guard.0.len() + 16;
        }
        let slot = Arc::new(BookedSlot {
            on: super::Tally::default(),
            sent: super::SentTally::default(),
            overlapped: super::Tally::default(),
            dup_epoch: AtomicU64::new(0),
            convert_entered: super::Tally::default(),
            convert_exited: super::Tally::default(),
            unsent_in_flight: AtomicI64::new(0),
            has_live_reader: AtomicBool::new(false),
            tx_active: AtomicU32::new(0),
            tx_epoch: AtomicU64::new(0),
            generation: AtomicU64::new(limits.generation),
            owner: Mutex::new(None),
            worker: Arc::downgrade(worker),
            slots: Arc::downgrade(self),
            key: key.clone(),
        });
        (guard, slot, Some(key))
    }

    pub(super) fn install((mut guard, slot, key): SlotClaim<'_>, of: u64, since: &Arc<Since>) {
        if since.load.live_worker.is_some() {
            slot.has_live_reader.store(true, SeqCst);
        }
        let mut owner = slot.owner.lock();
        let entry = (
            Arc::downgrade(since),
            Arc::downgrade(&since.load_limits.owes),
        );
        if let Some(key) = key {
            *owner = Some(entry);
            let live = guard.0.get(&key).and_then(Weak::upgrade);
            if !live.is_some_and(|l| l.generation.load(SeqCst) > of) {
                guard.0.insert(key, Arc::downgrade(&slot));
            }
        } else if of > slot.generation.load(SeqCst) {
            if let Some(owes) = owner.replace(entry).and_then(|(_, o)| o.upgrade()) {
                owes.1.fetch_add(1, SeqCst);
            }
            slot.generation.store(of, SeqCst);
        } else if of < slot.generation.load(SeqCst) {
            since.load_limits.owes.1.fetch_add(1, SeqCst);
        }
    }

    pub(super) fn reinstall(&self, slot: &Arc<BookedSlot>, of: u64, since: &Arc<Since>) {
        if since.load.live_worker.is_some() {
            slot.has_live_reader.store(true, SeqCst);
        }
        let mut guard = self.map.lock();
        let mut owner = slot.owner.lock();
        if slot.generation.load(SeqCst) == of {
            *owner = Some((
                Arc::downgrade(since),
                Arc::downgrade(&since.load_limits.owes),
            ));
            let live = guard.0.get(&slot.key).and_then(Weak::upgrade);
            if !live.is_some_and(|l| l.generation.load(SeqCst) > of) {
                guard.0.insert(slot.key.clone(), Arc::downgrade(slot));
            }
        }
    }

    pub(super) fn retire(&self, slot: &BookedSlot, generation: u64) {
        let (map, _) = &mut *self.map.lock();
        let mut owner = slot.owner.lock();
        if slot.generation.load(SeqCst) == generation {
            *owner = None;
            if map
                .get(&slot.key)
                .is_some_and(|e| std::ptr::eq(e.as_ptr(), slot))
            {
                map.remove(&slot.key);
            }
        }
    }
}

pub(in crate::engine) type KeptBookings = Vec<(u64, Arc<Bookings>, Weak<Admitted>)>;

#[derive(Debug)]
struct CurrentDocument {
    generation: u64,
    admitted: Weak<Admitted>,
}

/// Retained booking tables, read without locks, and the slots every document's members share.
/// Keeps holding documents' tables before their first booking and orphaned tables while
/// records remain; `None` means no retained tables. Writer: `keep_bookings` under `telling`.
#[derive(Debug, Default)]
pub(crate) struct ActiveBookings {
    documents: ArcSwapOption<KeptBookings>,
    current: ArcSwapOption<CurrentDocument>,
    pub(super) slots: Arc<Slots>,
}

impl ActiveBookings {
    pub(in crate::engine) fn load(&self) -> Guard<Option<Arc<KeptBookings>>> {
        self.documents.load()
    }

    pub(in crate::engine) fn keep(&self, next: KeptBookings) {
        self.documents
            .store((!next.is_empty()).then(|| Arc::new(next)));
    }

    pub(in crate::engine) fn set_current(&self, generation: u64, admitted: Option<&Arc<Admitted>>) {
        let next = admitted.map(|on| {
            Arc::new(CurrentDocument {
                generation,
                admitted: Arc::downgrade(on),
            })
        });
        let prev = self.current.swap(next);
        if let Some(prev) = prev.as_deref().filter(|p| p.generation != generation) {
            if let Some(old) = prev.admitted.upgrade() {
                old.mark_superseded();
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn current_admitted(&self) -> Option<(u64, Arc<Admitted>)> {
        let cur = self.current.load();
        let cur = cur.as_deref()?;
        Some((cur.generation, cur.admitted.upgrade()?))
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine) fn of(&self, generation: u64) -> Option<Arc<Bookings>> {
        #[cfg(test)]
        tests::looked_up();
        let kept = self.documents.load();
        let mut rows = kept.as_deref()?.iter().rev();
        rows.find_map(|(g, t, _)| (*g == generation).then(|| Arc::clone(t)))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn of_pinned(
        &self,
        generation: u64,
    ) -> Option<(Arc<Bookings>, Option<Arc<Admitted>>)> {
        #[cfg(test)]
        tests::looked_up();
        let kept = self.documents.load();
        let mut rows = kept.as_deref()?.iter().rev();
        rows.find_map(|(g, t, a)| (*g == generation).then(|| (Arc::clone(t), a.upgrade())))
    }
}

/// Allocates `Arc<Bookings>` lazily so spec validation adds no allocation.
#[derive(Debug, Default)]
pub(super) struct LazyBookings(OnceLock<Arc<Bookings>>);

impl LazyBookings {
    #[inline(always)]
    pub(super) fn table(&self) -> &Arc<Bookings> {
        self.0.get_or_init(Arc::default)
    }

    pub(super) fn get(&self) -> Option<&Arc<Bookings>> {
        self.0.get()
    }

    #[inline(always)]
    fn of(&self, key: Key) -> &Mutex<Standing> {
        self.table().of(key)
    }
}

/// Per-document booking table; only [`Admitted`] inserts records, while `&Bookings` only settles
/// or restores existing ones.
#[derive(Debug, Default)]
pub(crate) struct Bookings([Mutex<Standing>; SHARDS]);

impl Bookings {
    fn of(&self, key: Key) -> &Mutex<Standing> {
        // A seed's low bits are drawn, and a lease's number counts up.
        let (Key::Seed(number) | Key::Lease(number)) = key;
        let at = usize::try_from(number % SHARDS as u64).unwrap_or(0);
        &self.0[at % SHARDS]
    }

    pub(in crate::engine) fn has_bookings(&self) -> bool {
        self.0.iter().any(|shard| !shard.lock().booked.is_empty())
    }

    pub(super) fn clear_auxiliary(&self) {
        for shard in &self.0 {
            let _old = {
                let mut s = shard.lock();
                (
                    std::mem::take(&mut s.charged),
                    std::mem::take(&mut s.chosen),
                    std::mem::take(&mut s.asked),
                    #[cfg(feature = "controller")]
                    std::mem::take(&mut s.outs),
                )
            };
        }
    }
}

impl Admitted {
    #[inline(always)]
    pub(crate) const fn holds(&self) -> bool {
        self.keeps
    }

    #[cfg(feature = "follower")]
    pub(crate) fn enforces(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.enforce)
    }

    pub(crate) fn puts_out(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.entries.puts_out())
    }

    #[cfg(feature = "controller")]
    pub(crate) fn keep_out(&self, lease: u64, kept: OfLease) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        standing.outs.insert(lease, kept);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn kept_offer(&self, lease: u64) -> Option<KeptOffer> {
        let s = self.bookings.of(Key::Lease(lease)).lock();
        let OfLease::Offered {
            room,
            part,
            pools,
            band,
            ..
        } = s.outs.get(&lease)?
        else {
            return None;
        };
        Some(KeptOffer(Arc::downgrade(room), *part, *pools, *band))
    }

    #[cfg(feature = "controller")]
    pub(crate) fn restore_offer(&self, lease: u64, offer: KeptOffer, ended: Option<Side>) {
        let KeptOffer(room, part, pools, band) = offer;
        if let Some(room) = room.upgrade() {
            self.keep_out(
                lease,
                OfLease::Offered {
                    room,
                    part,
                    pools,
                    band,
                    ended,
                },
            );
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn take_out(&self, lease: u64) -> Option<OfLease> {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if standing.outs.is_empty() {
            return None;
        }
        standing.outs.remove(&lease)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn ended_side(&self, lease: u64, side: Side) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if standing.outs.is_empty() {
            return;
        }
        let Entry::Occupied(mut entry) = standing.outs.entry(lease) else {
            return;
        };
        match entry.get_mut() {
            OfLease::Listed { room, listed } => {
                room.sent_listed(listed, side, None);
            }
            OfLease::Offered { ended, .. } if matches!(side, Side::Prefill | Side::Decode) => {
                if ended.is_some_and(|first| first != side) {
                    entry.remove();
                } else {
                    *ended = Some(side);
                }
            }
            OfLease::Offered { .. } => {}
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn counted_decode(&self, lease: u64, placed: &Target, tokens: u32) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if let Some(OfLease::Listed { room, listed }) = standing.outs.get_mut(&lease) {
            listed.set_decode(Some(self), room, placed, tokens);
        }
    }

    /// Both ends inclusive; `None` where no admission keeps one.
    pub(crate) fn held_bands(&self) -> Option<(i32, i32)> {
        let holding = self
            .admissions
            .iter()
            .filter(|of| of.bands.0 <= of.bands.1 && of.hold.keeps());
        let bands = holding.map(|of| of.bands);
        bands.reduce(|(least, most), (low, high)| (least.min(low), most.max(high)))
    }

    /// A request's placing call picked its workers: its `part` goes on
    /// the workers that `picked` names in `pools` of `load_limits`, and
    /// stands there under `key`, so that the words of its request's lease
    /// end it ([`Self::unbook`], [`Self::take_booked`]). The answer is
    /// whether it is kept: no, where a booking stands under the key
    /// already, as under a host that states one seed for two requests.
    /// Nothing is put on a worker then.
    pub(crate) fn record(
        &self,
        key: Key,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> bool {
        if self.reads_in_flight {
            return self.record_deferred(key, load_limits, part, pools, picked);
        }
        let mut standing = self.bookings.of(key).lock();
        standing.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    /// Only admissions with `candidate.in_flight` rules can invoke `Worker::load()` inside `put_on`.
    #[cold]
    #[inline(never)]
    fn record_deferred(
        &self,
        key: Key,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> bool {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let mut standing = self.bookings.of(key).lock();
        standing.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    #[inline(always)]
    fn put_on(
        &self,
        load_limits: &Arc<LoadLimits>,
        part: Part,
        pools: u8,
        picked: &Target,
    ) -> Booking {
        let left = if load_limits.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            i64::from(part.tokens)
        };
        let mut booking = Booking {
            on: [None, None],
            part,
            left,
            pools,
            to_send: false,
            in_flight: None,
        };
        let senders = self.senders.load();
        if pools & FIRST_POOL != 0 {
            booking.put::<0>(&senders, load_limits, (picked.id, picked.dp_rank));
        }
        if let Some(pair) = picked.pair.filter(|_| pools & DECODE_POOL != 0) {
            let decode = (pair.decode_id, pair.decode_dp_rank);
            booking.put::<1>(&senders, load_limits, decode);
        }
        booking
    }

    pub(super) fn members_of(
        &self,
        load_limits: &Arc<LoadLimits>,
        pools: u8,
        picked: &Target,
    ) -> [Option<Weak<WorkerLoad>>; 2] {
        let senders = self.senders.load();
        let member = |pool, named| {
            member_among(&senders, load_limits, pool, named)
                .map(|member| Arc::downgrade(&member.load))
        };
        let first = if pools & FIRST_POOL == 0 {
            None
        } else {
            member(0, (picked.id, picked.dp_rank))
        };
        let decode = picked.pair.filter(|_| pools & DECODE_POOL != 0);
        let second = decode.and_then(|pair| member(1, (pair.decode_id, pair.decode_dp_rank)));
        [first, second]
    }

    /// Claims a standing booking ahead of dispatch credit publication, runs `publish` to record
    /// dispatch credits, and converts the booking on `went`. Falls back to unbooked notification
    /// when no matching booking stands.
    #[inline(always)]
    pub(crate) fn dispatch_booked(
        &self,
        key: Option<BookingKey>,
        pool: u8,
        went: (WorkerId, u16),
        sent: (Part, Option<u32>),
        publish: impl FnOnce(&mut super::CreditWrites),
    ) {
        let _ = self.dispatch_booked_inner::<true>(key, pool, went, sent, publish);
    }

    #[inline(always)]
    fn dispatch_booked_inner<const FALLBACK: bool>(
        &self,
        key: Option<BookingKey>,
        pool: u8,
        went: (WorkerId, u16),
        sent: (Part, Option<u32>),
        publish: impl FnOnce(&mut super::CreditWrites),
    ) -> bool {
        let mut writes = super::CreditWrites::default();
        let mut booking = None;
        if let Some((generation, key)) = key {
            if pool != 0 {
                let same = generation == self.generation;
                let other = (!same).then(|| self.active.get()?.of(generation)).flatten();
                let own = same.then(|| self.bookings.get().map(Arc::as_ref)).flatten();
                if let Some(table) = own.or(other.as_deref()) {
                    let mut kept = table.of(key).lock();
                    if let Some(mut record) = kept.record_of(key) {
                        let cur = record.get_mut();
                        if cur.pools & pool != 0 {
                            booking = Some(if cur.pools & !pool == 0 {
                                record.remove()
                            } else {
                                cur.split_pool(pool)
                            });
                        }
                    }
                    drop(kept);
                }
            }
        }
        let at = usize::from(pool == DECODES);
        let (converting, turn) = match booking
            .as_ref()
            .and_then(|b| Some((b, b.on.get(at)?.as_ref()?)))
        {
            Some((b, member)) => {
                let turn = member.load.restating.load(SeqCst);
                member.load.convert_entered.add(b.part, b.left_in(at));
                (true, turn)
            }
            None => (false, 0),
        };
        struct Rollback<'a> {
            booking: &'a mut Option<Booking>,
            at: usize,
            converting: bool,
        }
        impl Drop for Rollback<'_> {
            #[cold]
            fn drop(&mut self) {
                if let Some(booking) = self.booking.as_mut() {
                    if booking.pools != 0 {
                        let pools = booking.pools;
                        booking.ends_without_rejudge(pools);
                    }
                    if self.converting {
                        if let Some(member) = booking.on.get(self.at).and_then(Option::as_ref) {
                            member
                                .load
                                .convert_exited
                                .add(booking.part, booking.left_in(self.at));
                        }
                    }
                }
            }
        }
        let guard = Rollback {
            booking: &mut booking,
            at,
            converting,
        };
        publish(&mut writes);
        std::mem::forget(guard);
        #[cfg(test)]
        let after = Some(self.after_credit_epoch());
        #[cfg(not(test))]
        let after = None;
        let (hit, empty) = match booking.as_mut() {
            Some(b) => {
                let hit = b.sent(
                    self,
                    (pool, at),
                    went,
                    sent,
                    (converting.then_some(turn), after, &writes),
                    converting,
                );
                (hit, b.in_flight.is_none())
            }
            None => (false, true),
        };
        if empty {
            std::mem::forget(booking);
        }
        if !hit && FALLBACK {
            let window = writes.window(self.credit_epoch(after));
            self.sent_credited(went.0, went.1, sent.0, sent.1, window);
        }
        hit
    }

    #[inline(always)]
    fn credit_epoch(&self, after: Option<u64>) -> u64 {
        after.unwrap_or_else(|| self.restate_epoch())
    }

    #[cfg(test)]
    fn after_credit_epoch(&self) -> u64 {
        let after = self.restate_epoch();
        super::run_the_credit_step();
        after
    }

    /// Returns whether the part stood on `went`; where it did not, the caller counts the send on
    /// its worker.
    #[cfg(test)]
    pub(crate) fn sent_booked(
        &self,
        key: BookingKey,
        pool: u8,
        went: (WorkerId, u16),
        sent: (Part, Option<u32>),
    ) -> bool {
        self.dispatch_booked_inner::<false>(Some(key), pool, went, sent, |_| {})
    }

    /// The decodes' part of the booking under `key` books on to its
    /// decode's send: the side was issued, with its prefill or by a
    /// decode call, and no count of sends took it there, since its
    /// sessions rule keeps it from the profile. The admissions' own count
    /// takes it at its send, which ends the part ([`Self::unbook`]), as
    /// its release does. Its prefill's end leaves it ([`Bookings::left`]).
    pub(crate) fn books_to_send(&self, key: Key) {
        if let Some(booking) = self.bookings.of(key).lock().booked.get_mut(&key) {
            booking.to_send = true;
        }
    }

    /// Ends the booking under `key` on those of `pools` it still books:
    /// its part leaves their load limits. A pool ends once, whatever word says
    /// it again, and a key that keeps no booking ends nothing: a lease of
    /// another document's engine, or a request that booked none. What
    /// the limits charged the request stands until its own end.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        self.bookings().unbook(key, pools);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn rekey(&self, seed: u64, lease: u64) {
        self.bookings().rekey(seed, lease);
    }

    /// Unwind-safe rollback of a newly recorded booking in `Booking::keep` /
    /// `Booking::keep_charged` if `Booking::end` panics before handoff.
    /// Releases local tallies and removes the map entry without calling
    /// `Worker::load()`, avoiding double-panics during unwind.
    pub(crate) fn rollback_unbook(&self, key: Key, pools: u8) {
        let mut kept = self.bookings.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        booking.ends_without_rejudge(pools);
        if booking.pools == 0 {
            record.remove();
        }
    }
}

impl Bookings {
    /// The record is found once ([`Standing::record_of`]): the entry that
    /// reads it takes it out. Read by one find and removed by a second,
    /// the end of a booking hashed its key and probed the map twice.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        let mut kept = self.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        if booking.pools & !pools == 0 {
            let mut booking = record.remove();
            drop(kept);
            booking.ends(pools);
        } else {
            let ending = booking.take_ending(pools);
            drop(kept);
            ending.unpick();
        }
    }

    /// Moves the booking kept under the seed `seed` to the number `lease`
    /// of its request's lease. A controller keeps a request's booking
    /// under its seed at the decision ([`Admitted::record`]). From the filing
    /// on it keeps it under the lease's number: the words the file tells
    /// of that lease end it there ([`Self::unbook`]). Nothing moves where
    /// no booking stands under the seed.
    ///
    /// Another request's seed that reads as the lease's number is another
    /// key ([`Key`]). Its booking stands where it stood, and the words of
    /// that lease never reach it. A lease whose own number keeps a booking
    /// already takes no second: the moved one ends at once.
    #[cfg(feature = "controller")]
    fn rekey(&self, seed: u64, lease: u64) {
        let (from, to) = (Key::Seed(seed), Key::Lease(lease));
        let Some(mut booking) = self.of(from).lock().booked.remove(&from) else {
            return;
        };
        match self.of(to).lock().booked.entry(to) {
            Entry::Occupied(_) => booking.ends(FIRST | DECODES),
            Entry::Vacant(free) => {
                free.insert(booking);
            }
        }
    }

    /// A decode call issued the decode of the pair booked under `key`. A
    /// count of sends took the side at that issue where its stages hear
    /// of it: its part leaves the decodes' load limits. A side `kept` from the
    /// profile books on to its send ([`Admitted::books_to_send`]).
    pub(in crate::engine) fn asked_by_call(&self, key: Key, kept: bool) {
        if kept {
            if let Some(booking) = self.of(key).lock().booked.get_mut(&key) {
                booking.to_send = true;
            }
        } else {
            self.unbook(key, DECODES);
        }
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine) fn ended(&self, held: &HeldDecision<'_>, pools: u8) {
        if let Some(key) = booked(held.decision, held.lease) {
            self.unbook(key, pools);
        }
    }

    /// Ends the decodes' part of the booking of the request `held` lends
    /// at its prefill's end, or at the release of a prefill that never
    /// went: a decode that never went leaves with its prefill. A part
    /// that books on to its decode's send stays
    /// ([`Admitted::books_to_send`]): that decode goes at its own later
    /// instant, and the load limits read it until then. Out of line and cold,
    /// as [`Self::ended`] is.
    #[cold]
    #[inline(never)]
    pub(in crate::engine) fn left(&self, held: &HeldDecision<'_>) {
        let Some(key) = booked(held.decision, held.lease) else {
            return;
        };
        // The record's one lock holds the read of a part that stays and
        // the end of one that leaves.
        let mut kept = self.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        if booking.to_send && booking.pools & DECODES != 0 {
            return;
        }
        if booking.pools & !DECODES == 0 {
            let mut booking = record.remove();
            drop(kept);
            booking.ends(DECODES);
        } else {
            let ending = booking.take_ending(DECODES);
            drop(kept);
            ending.unpick();
        }
    }
}

impl Admitted {
    /// Keeps what the limits charged a request, `charged`, under `key`: a
    /// single request's seed, a pair's lease. The end of the request's
    /// lease takes the word and trues the limits up ([`Self::settled`]),
    /// and a word that gives the request up takes it untrued
    /// ([`Self::given_up`]). A word of no limit is kept nowhere. A
    /// key that keeps a word already keeps its own, as under a host that
    /// states one seed for two requests: the charge that is not kept is
    /// never trued up.
    ///
    /// A controller keeps a single request's word under no seed: the
    /// seed is its gateway's to state, and two requests of one seed may
    /// stand between their decisions and their filings at once. The
    /// word waits with the thread that decided the request, and that
    /// thread's filing keeps it here under the number of the lease that
    /// it files. That lease's words find it there
    /// ([`Self::settled_under`], [`Self::given_up_under`]).
    pub(crate) fn charged(&self, key: Key, charged: Charged) -> bool {
        if charged.any() {
            let mut kept = self.bookings.of(key).lock();
            match kept.charged.entry(key) {
                Entry::Occupied(_) => false,
                Entry::Vacant(free) => {
                    free.insert(charged);
                    true
                }
            }
        } else {
            false
        }
    }

    /// Returns `(booked, charged_stored)`.
    pub(crate) fn record_charged(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> (bool, bool) {
        if self.reads_in_flight {
            return self.record_charged_deferred(key, (load_limits, part, pools, picked), charged);
        }
        self.record_charged_locked(key, (load_limits, part, pools, picked), charged)
    }

    #[cold]
    #[inline(never)]
    fn record_charged_deferred(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> (bool, bool) {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        self.record_charged_locked(key, (load_limits, part, pools, picked), charged)
    }

    #[inline(always)]
    fn record_charged_locked(
        &self,
        key: Key,
        (load_limits, part, pools, picked): (&Arc<LoadLimits>, Part, u8, &Target),
        charged: Charged,
    ) -> (bool, bool) {
        let mut kept = self.bookings.of(key).lock();
        let booked = kept.record(key, || self.put_on(load_limits, part, pools, picked));
        let stored = if charged.any() {
            match kept.charged.entry(key) {
                Entry::Occupied(_) => false,
                Entry::Vacant(free) => {
                    free.insert(charged);
                    true
                }
            }
        } else {
            false
        };
        (booked, stored)
    }

    pub(crate) fn stands_chosen(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.charged.remove(&key) {
            kept.chosen.entry(key).or_insert(word);
        }
    }

    pub(crate) fn went(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    pub(crate) fn asked(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.asked.entry(key).or_insert(word);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn never_went(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.never_went_under(key);
        }
    }

    pub(crate) fn never_went_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        if let Some(word) = kept.asked.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn decode_given_up(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.decode_given_up_under(key);
        }
    }

    pub(crate) fn decode_given_up_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        match kept.asked.remove(&key) {
            Some(word) => {
                kept.chosen.entry(key).or_insert(word);
            }
            None => {
                kept.charged.remove(&key);
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn given_up(&self, held: &HeldDecision<'_>, now: impl FnOnce() -> u64) {
        if let Some(key) = key(held.decision, held.lease) {
            self.give_up_key(key, now);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn give_up_key(&self, key: Key, now: impl FnOnce() -> u64) {
        if let Some(charged) = self.given_up_under(key) {
            self.untrued(charged, now);
        }
    }

    /// The answer is the word that stood with the requests that are out: a single's, which alone
    /// may hold an estimate, and never does at a controller.
    pub(crate) fn given_up_under(&self, key: Key) -> Option<Charged> {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        kept.asked.remove(&key);
        kept.charged.remove(&key)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn untrued(&self, charged: Charged, now: impl FnOnce() -> u64) {
        let (limits, _) = self.trued_at(charged.admission());
        limits::untrued(limits, charged, now);
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn kept_cached(&self, held: &HeldDecision<'_>) -> Option<u32> {
        let key = key(held.decision, held.lease)?;
        let kept = self.bookings.of(key).lock();
        kept.charged.get(&key).map(Charged::cached)
    }

    /// Reads the engine clock in microseconds only for a charge that moves.
    #[inline(never)]
    pub(crate) fn settled(
        &self,
        held: &HeldDecision<'_>,
        outcome: &Outcome,
        now: impl FnOnce() -> u64,
    ) {
        if held.lease.side != Side::Single && outcome.side != Side::Decode {
            return;
        }
        if let Some(key) = key(held.decision, held.lease) {
            self.settled_under(key, outcome, now);
        }
    }

    #[inline]
    pub(crate) fn settled_under(&self, key: Key, outcome: &Outcome, now: impl FnOnce() -> u64) {
        let taken = {
            let mut kept = self.bookings.of(key).lock();
            let out = kept.charged.remove(&key);
            out.or_else(|| kept.asked.remove(&key))
        };
        match taken {
            Some(charged) if outcome.class == TransportClass::Ok => {
                let (limits, by_kind) = self.trued_at(charged.admission());
                let counts = limits::EndCounts {
                    tokens_in: outcome.tokens_in,
                    tokens_out: outcome.tokens_out,
                    tokens_cached: outcome.tokens_cached,
                };
                limits::true_up(limits, by_kind, charged, counts, now);
            }
            Some(charged) => self.untrued(charged, now),
            None => {}
        }
    }

    pub(crate) fn pair_primary_guard<R>(
        admitted: Option<&Self>,
        active: Option<&ActiveBookings>,
        key: Option<BookingKey>,
        target: Option<(WorkerId, u16)>,
        is_ahead: bool,
        make_guard: impl FnOnce() -> R,
    ) -> (R, Option<super::AheadState>, bool) {
        let judge = |worker, but| {
            admitted
                .filter(|a| a.reads_in_flight())
                .is_some_and(|a| a.judge_in_flight(worker, but))
        };
        let other = key
            .filter(|(g, _)| admitted.is_none_or(|a| *g != a.generation))
            .and_then(|(g, _)| active?.of_pinned(g));
        let table = key.and_then(|(g, k)| {
            let own = admitted
                .filter(|a| g == a.generation)
                .and_then(|a| a.bookings.get().map(Arc::as_ref));
            Some((own.or_else(|| other.as_ref().map(|(t, _)| &**t))?, k))
        });
        if let Some((table, key)) = table {
            let _defer = super::defer_in_flight_observers();
            let mut kept = table.of(key).lock();
            let paired = kept
                .booked
                .get_mut(&key)
                .filter(|booking| booking.pools & FIRST_POOL != 0)
                .and_then(|booking| {
                    let member = booking.on[0].clone()?;
                    target
                        .is_none_or(|t| member.covers(t))
                        .then_some((booking, member))
                });
            if let Some((booking, member)) = paired {
                let worker = (member.worker.0, member.worker.1);
                match booking.in_flight.as_ref() {
                    None => {
                        let state = is_ahead.then(|| super::AheadState::new(Arc::clone(&member)));
                        let guard = {
                            let _tx = member.load.begin_in_flight_tx();
                            let guard = make_guard();
                            member.load.unsent_in_flight.fetch_sub(1, SeqCst);
                            guard
                        };
                        booking.in_flight = Some(match &state {
                            Some(state) => super::UnsentInFlight::Ahead(state.clone()),
                            None => super::UnsentInFlight::Taken,
                        });
                        drop(kept);
                        drop(_defer);
                        let reopened = judge(worker, Some(&member));
                        return (guard, state, reopened);
                    }
                    Some(super::UnsentInFlight::Ahead(state)) => {
                        let (guard, result_state, replace, took_unit) = {
                            let _tx = member.load.begin_in_flight_tx();
                            if is_ahead && state.join() {
                                #[cfg(test)]
                                super::run_the_ahead_join_step();
                                (make_guard(), Some(state.clone()), false, false)
                            } else {
                                let guard = make_guard();
                                let took_unit = state.finish_booking(false);
                                if took_unit {
                                    member.load.unsent_in_flight.fetch_sub(1, SeqCst);
                                }
                                let next =
                                    is_ahead.then(|| super::AheadState::new(Arc::clone(&member)));
                                (guard, next, true, took_unit)
                            }
                        };
                        if replace {
                            booking.in_flight = Some(match &result_state {
                                Some(next) => super::UnsentInFlight::Ahead(next.clone()),
                                None => super::UnsentInFlight::Taken,
                            });
                        }
                        drop(kept);
                        drop(_defer);
                        let reopened = judge(worker, took_unit.then_some(&member));
                        return (guard, result_state, reopened);
                    }
                    Some(super::UnsentInFlight::Taken) => {}
                }
                drop(kept);
            }
        }
        let guard = make_guard();
        let reopened = target.is_some_and(|worker| judge(worker, None));
        (guard, None, reopened)
    }

    pub(crate) fn judge_in_flight_for(&self, worker: (WorkerId, u16)) -> bool {
        self.judge_in_flight(worker, None)
    }

    /// Returns whether any stale-cross revalidation cleared an overload mark and owed a wake.
    fn judge_in_flight(&self, worker: (WorkerId, u16), but: Option<&Arc<Since>>) -> bool {
        let mut reopened = false;
        if let Some(members) = self.senders.load().get(&worker) {
            for since in &**members {
                if since.load.live_worker.is_some()
                    && !but.is_some_and(|but| Arc::ptr_eq(&but.load.slot, &since.load.slot))
                {
                    reopened |= since.judged();
                }
            }
        }
        reopened
    }

    /// A member that reopens owes its waiting tickets a wake, which the caller hands on.
    pub(crate) fn rejudge_in_flight(&self, worker: (WorkerId, u16)) {
        if let Some(members) = self.senders.load().get(&worker) {
            for since in &**members {
                if since.load.live_worker.is_some() {
                    since.rejudged();
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn in_flight_of(&self, worker: (WorkerId, u16)) -> Vec<i64> {
        self.senders
            .load()
            .get(&worker)
            .map_or_else(Vec::new, |members| {
                members
                    .iter()
                    .filter(|since| since.load.live_worker.is_some())
                    .map(|since| since.load.in_flight())
                    .collect()
            })
    }

    pub(crate) fn room(
        &self,
        engine: &Engine,
        name: &str,
        model: &str,
        phase: Phase,
    ) -> Option<Arc<LoadLimits>> {
        let (admission, ..) = engine.admission_for(model, phase)?;
        let of = self.admissions.get(admission)?;
        if *of.name != *name || !of.hold.enforce {
            return None;
        }
        self.load_limits(admission, model)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/booked/tests.rs"]
pub(crate) mod tests;
