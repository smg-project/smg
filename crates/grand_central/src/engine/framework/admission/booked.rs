//! Each waiting ticket reserves a turn on its pools. Arrivals take none.
//! At the pick, a booking puts the ticket's estimate or the arrival's part
//! on the selected workers before giving back any turn. A dispatch replaces
//! the estimate with the actual charge. Giving up releases the unsent part.
//!
//! A single uses its seed as the booking key and a pair uses its lease.
//! Each pool can end its part once. A count-only hold at the whole share
//! reads the latch and keeps no booking.
//!
//! **What the limits charged** a request stands beside its booking, under
//! the same key and the same lock, where a limit of tokens took its part
//! ([`Admitted::charged`]). The end of the side that states the request's
//! tokens takes it, once: a single's one side, a pair's decode
//! ([`Admitted::settled`]). A word that gives that side up takes it too,
//! untrued ([`Admitted::given_up`]), and so does a prefill's last word
//! whose decode never went ([`Admitted::never_went`]). A decode call that
//! takes no decode leaves its pair's decode chosen again, and the word
//! with it ([`Admitted::decode_given_up`]). So the word ends with the
//! last word of its request's lease, and the table holds one for each
//! request that is out under a limit of tokens. A request that is charged
//! and issued no lease leaves none. A document that states no limit of
//! tokens keeps none, and its bookings stand as they did.

use std::{
    collections::hash_map::{Entry, OccupiedEntry},
    sync::{
        atomic::{
            AtomicU64,
            Ordering::{Relaxed, SeqCst},
        },
        Arc, Weak,
    },
};

use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;

pub(crate) use self::{DECODE_POOL as DECODES, FIRST_POOL as FIRST};
#[cfg(feature = "controller")]
use super::put_out::OfLease;
use super::{
    crossed_for, fits, has_room,
    limits::{self, Charged},
    member_among, reaches,
    worker::one,
    Admitted, BookedSlot, Engine, Hold, LoadLimitRule, LoadLimits, Part, Senders, Since,
    WorkerLoad, BEFORE_COUNT, REVISION, UNLISTED, WAITS,
};
use crate::{
    engine::{
        decision::{Decision, Target},
        decision_engine::HeldDecision,
        view::{Phase, WorkerId},
    },
    tracking::lease::{Lease, Outcome, Side, TransportClass},
};

/// The encoders' pool among the pools of a request's road
/// ([`LoadLimits::ENCODERS`]): the road of a request with an item holds it
/// beside its pair's two. No part is booked on it.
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
    /// What the admission's document says of the requests it holds.
    pub(crate) const fn hold(&self) -> &Hold {
        &self.hold
    }

    /// Pass an arrival with one read once the share is known.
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

    fn before_count(&self) -> bool {
        self.hold.follows() && self.latch.load(Relaxed) & BEFORE_COUNT != 0
    }

    pub(super) fn waiting_for_count(&self) -> bool {
        self.before_count() && self.first.0.load(SeqCst) != 0
    }

    pub(crate) fn pass_first(&self) -> bool {
        !self.before_count() || self.first.take(FirstPass::USED)
    }

    /// Taking up a turn spends its pass. Giving it up returns the pass instead.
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

    /// Whether a pool the load limits read holds no worker at all: its lists
    /// stand empty, or the last one that stood did. A pool whose workers
    /// stand and are not counted, their reports stale, is staffed. So is
    /// a pool between two lists of its host, by the count its last list
    /// left ([`Self::unlisted`]). The file of tickets asks this word, of a
    /// pair's two pools alone: the encoders' pool gives no ticket its
    /// turn.
    pub(crate) fn unstaffed(&self) -> bool {
        self.unstaffed_on(FIRST | DECODES)
    }

    /// [`Self::unstaffed`] of the pools of `road`, a request's own. A
    /// request passes at a pool with no worker since its decision sheds it
    /// there, and a pool off its road sheds it nowhere. A request with no
    /// item needs no encoder: the encoders' pool is of the road of a
    /// request with an item alone ([`ENCODERS`]). So under a model with no
    /// encoder a request with an item passes to the decision that sheds it.
    /// One with no item is judged by its pair's load limits: a load limit
    /// of the encoders counts no sends, so it holds no queue.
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
            // The word is taken by the call that reads it set.
            if members.load(Relaxed) & UNLISTED != 0 {
                said |= members.fetch_and(!UNLISTED, Relaxed) & UNLISTED != 0;
            }
        }
        said
    }

    /// The load limits' number, which no other load limits of the process have.
    pub(crate) const fn number(&self) -> u64 {
        self.number
    }

    /// Whether a part weighs on a worker: a load limit's sum names a
    /// `sent.` term, the load limit's own among them ([`Self::sized`]).
    /// Where none does, a part adds nothing to any worker's load, and no
    /// count of sends ends it: the admission keeps no part past its turn.
    pub(crate) const fn prices_sends(&self) -> bool {
        self.queue_pools != 0
    }

    /// Takes a turn for one waiting request on the pools of `pools`, where
    /// every pool that counts sends has a worker with room for the
    /// request's band beyond the turns out: the answer is whether the turn
    /// stands. A ticket's turn alone counts so: an arrival passes by the
    /// latch's read of the same counts, and writes none ([`Self::open`]).
    /// The turn stands until the request's placing call picks its
    /// workers, where its part goes on them ([`Admitted::record`]), or
    /// gives the request up ([`Self::unbook`]). So one waiting request
    /// goes for each worker that has room, and the next when that one has
    /// been placed.
    ///
    /// The turn counts first on the pools of the request's road, and is
    /// judged behind its own count: two tickets that are woken together
    /// never take the one worker that has room. A turn that does not stand is
    /// taken back, and the latch is set by the counts as they stand behind
    /// that ([`Self::latched`]): another turn may have ended between this
    /// turn's count and its taking back, and a close written blind would
    /// stand over a worker with room. A turn that stands closes the levels
    /// that its own count closes: the next request then reads the latch
    /// alone.
    ///
    /// The part's type states the level of its band ([`Booked::level`]): a
    /// band under a reserve reads the workers that have room under its own
    /// share of each limit. No number of the part is read: a worker under
    /// its limit takes the next request whatever its size.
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
            // A case's step runs here, between a turn's count and its
            // judgment.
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

    /// Whether a turn would stand for a request of the part's band now
    /// ([`Self::book`]), with no count written: the look that a turn takes
    /// at a ticket which may pass an earlier one, and the look by which an
    /// arrival passes at the file of tickets. The answer is a look:
    /// another request may take the worker ahead of the turn that
    /// follows, and that turn is judged again.
    ///
    /// Out of line: the turn of a band whose order is not `fifo` asks it,
    /// and an arrival that the latch sent to the file.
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
        if self.before_count() {
            self.first.finish(self.number, false);
        }
        let on = pools & self.enforced_queue_pools() & (FIRST | DECODES);
        if on == 0 {
            return;
        }
        for (pool, room) in self.pools.iter().enumerate() {
            if on & (1 << pool) != 0 {
                room.turns_out.fetch_sub(1, SeqCst);
            }
        }
        if self.latch.load(SeqCst) & self.hold.entries.every_level() != 0 {
            self.latched();
        }
        self.owe();
    }
}

/// The tightest sizing rule for one turn. The full look still checks the
/// ticket against every rule on the same worker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Measure {
    /// The room the load limit has for a part of the turn's band, in the
    /// unit of its sum.
    pub(crate) room: f64,
    /// The smallest whole ceiling among workers with room.
    pub(crate) whole: f64,
    /// What one request adds to the load limit's sum (`sent.requests`).
    pub(crate) request: f64,
    /// What a token of a prompt adds (`sent.tokens`).
    pub(crate) token: f64,
    /// What a token left to prefill adds (`sent.uncached_tokens`).
    pub(crate) uncached: f64,
    /// The bit of the pool the load limit reads: a part that books
    /// nothing on that pool adds nothing to it.
    pub(crate) pool: u8,
}

impl Measure {
    /// No limit sizes a request: every part leaves the same, and the
    /// earliest candidate goes.
    pub(crate) const NONE: Self = Self {
        room: 0.0,
        whole: 0.0,
        request: 0.0,
        token: 0.0,
        uncached: 0.0,
        pool: 0,
    };

    /// No worker has room for the turn's band: no part fits, whatever it
    /// asks, and a pass that fits its tickets ends at it ([`Self::full`]).
    pub(crate) const FULL: Self = Self {
        pool: u8::MAX,
        ..Self::NONE
    };

    /// What a sum of the judgment may be off by, as a share of the load
    /// limit's whole ceiling and the part: far over what its few additions
    /// round by, and far under any part.
    const ROUNDING: f64 = 1e-9;

    /// Whether the measure load limit stands at its band's ceiling, or
    /// over it. The judgment then holds no part of that band, whatever
    /// the part asks ([`LoadLimits::candidate`]): a turn that reads such
    /// a measure has no candidate. Never so where no load limit is the
    /// measure ([`Self::NONE`]).
    #[inline(always)]
    pub(crate) fn full(&self) -> bool {
        self.pool != 0 && self.room <= 0.0
    }

    /// The room that `part`, booked on `pools`, would leave on the
    /// measure: its room less what the part adds there, as the part's
    /// booking counts it ([`Left`]). A part over the load limit's whole
    /// ceiling books where the load limit stands low enough
    /// ([`LoadLimits::book`]): it leaves none, whatever the room reads.
    ///
    /// None where the part cannot fit there: it asks more than the room,
    /// and no more than the whole ceiling. A room that sizes its requests
    /// holds such a part nowhere, so its ticket needs no look. A part
    /// within a rounding of either bound is left to the look, and leaves
    /// none where it fits.
    #[inline(always)]
    pub(crate) fn left_by(&self, part: Part, pools: u8) -> Option<f64> {
        let asked = if pools & self.pool == 0 {
            0.0
        } else {
            let Part { tokens, uncached } = Left(part).whole();
            let whole = self.request + f64::from(tokens) * self.token;
            whole + f64::from(uncached) * self.uncached
        };
        let left = self.room - asked;
        if left >= 0.0 && asked <= self.whole {
            return Some(left);
        }
        let rounding = Self::ROUNDING * (self.whole + asked);
        (-left <= rounding || asked > self.whole - rounding).then_some(0.0)
    }
}

/// A part as the load limits take a turn for it ([`LoadLimits::book`]):
/// its numbers, and the level of its band. The level is the part's type,
/// which its caller states in its source ([`Under`]): a part as it stands
/// is of a band that no reserve lies over. So the turn of a request under
/// an admission that reserves nothing holds no instruction of a level.
pub(crate) trait Booked: Copy {
    /// The part's numbers.
    fn whole(self) -> Part;

    /// How many entries reserve room over the part's band
    /// ([`super::BandEntries::level_of`]). None for a part that states no level
    /// ([`Under`]): a worker has room for it under each load limit's whole
    /// mark.
    #[inline(always)]
    fn level(self) -> usize {
        0
    }
}

impl LoadLimits {
    /// Whether the worker of `load` takes `part` now. Where `steady`, it
    /// says yes only of a worker no restate moved inside the reads: a
    /// restate under way holds its sends in neither the tally nor what it
    /// states.
    fn takes(
        &self,
        load: &WorkerLoad,
        pool: usize,
        (level, part): (usize, Part),
        steady: bool,
    ) -> bool {
        let turn = load.restating.load(SeqCst);
        if steady && turn & 1 != 0 || !has_room(load.over.load(SeqCst) & self.queue_rules, level) {
            return false;
        }
        let counted = self.counted(pool, part);
        let mut rules = self.readings(load);
        let takes = rules.all(|(rule, stated)| {
            if rule.pool != pool || !rule.reads_sends() {
                return true;
            }
            let (held, cap) = stated.read();
            let added = rule.added_on(load);
            let marks = rule.marks(&self.hold.entries, level, cap);
            let asked = rule.added(counted);
            if fits(asked, cap, 0.0) {
                fits(held.0 + added + asked, marks.0, 0.0)
            } else {
                self.is_back(marks, held, added, 0.0)
            }
        });
        takes && (!steady || load.restating.load(SeqCst) == turn)
    }

    /// What `part` adds on a worker of `pool`: one request, its tokens, and
    /// on the first pool of sized load limits its tokens left to prefill.
    pub(super) fn counted(&self, pool: usize, part: Part) -> (i64, i64, i64) {
        let left = if pool == 0 && self.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            0
        };
        one(part, left)
    }

    /// Only skip tickets that cannot fit on any worker. Keep the largest
    /// room on this rule and leave oversized parts to the full look.
    fn room_on(&self, level: usize, at: usize, rule: &LoadLimitRule) -> Option<(f64, Measure)> {
        let members = self.pools.get(rule.pool)?.sizing.as_ref()?.lock();
        let mut whole = f64::INFINITY;
        let mut best = None;
        for member in members.values().filter_map(Weak::upgrade) {
            if !has_room(member.over.load(SeqCst) & self.queue_rules, level) {
                continue;
            }
            let ((used, _), cap) = member.stated.get(at)?.read();
            if cap.is_infinite() {
                return None;
            }
            let mark = self.hold.entries.ceiling_of(level, cap);
            let load = used + rule.added_on(&member);
            let room = if reaches(load, mark, 0.0) {
                (mark - load).min(0.0)
            } else {
                mark - load
            };
            whole = whole.min(cap);
            if best.is_none_or(|(most, _)| room > most) {
                best = Some((room, mark));
            }
        }
        let (room, mark) = best?;
        let measure = Measure {
            room,
            whole,
            request: rule.terms.sent_requests + rule.terms.in_flight,
            token: rule.terms.sent_tokens,
            uncached: rule.uncached,
            pool: 1 << rule.pool,
        };
        Some((room / mark, measure))
    }

    #[inline(never)]
    pub(crate) fn measure(&self, level: usize) -> Measure {
        if self.waiting_for_count() || self.closed() & crossed_for(level) != 0 {
            return Measure::FULL;
        }
        let rules = self
            .rules
            .iter()
            .enumerate()
            .filter(|(_, rule)| rule.reads_sends());
        let measures = rules.filter_map(|(at, rule)| self.room_on(level, at, rule));
        let tightest = measures.min_by(|a, b| a.0.total_cmp(&b.0));
        tightest.map_or(Measure::NONE, |(_, measure)| measure)
    }

    /// A ticket must fit one worker under all limits that count sends.
    #[inline(never)]
    pub(crate) fn fits(&self, part: impl Booked, pools: u8) -> bool {
        let on = pools & self.enforced_queue_pools();
        self.candidate(part)
            && (0..self.pools.len())
                .filter(|pool| on & (1 << pool) != 0)
                .all(|pool| self.taken_on(pool, (part.level(), part.whole()), false))
    }

    /// Whether a member of `pool` takes `part` of `level` now: true of a
    /// pool whose members no sized order consults. Where `steady`, a member
    /// that a restate moved inside the reads takes nothing ([`Self::takes`]).
    pub(super) fn taken_on(&self, pool: usize, asked: (usize, Part), steady: bool) -> bool {
        let Some(sizing) = self.pools.get(pool).and_then(|room| room.sizing.as_deref()) else {
            return true;
        };
        let members = sizing.lock();
        let mut members = members.values().filter_map(Weak::upgrade);
        members.any(|member| self.takes(&member, pool, asked, steady))
    }
}

impl Booked for Part {
    #[inline(always)]
    fn whole(self) -> Part {
        self
    }
}

/// A part of load limits that read the tokens left to prefill
/// ([`LoadLimits::sized`]): its own number of those tokens goes on its
/// worker with it, and comes off with it.
///
/// A part that states none of those tokens beside its prompt's was sized
/// by load limits of another term: a ticket's, kept across a pushed document.
/// It counts at its whole prompt here, as a request with no estimate
/// does. No part that such load limits sized states so, since the floor of
/// their count is above zero ([`LoadLimits::left`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Left(pub(crate) Part);

impl Booked for Left {
    #[inline(always)]
    fn whole(self) -> Part {
        let Part { tokens, uncached } = self.0;
        let uncached = if uncached == 0 { tokens } else { uncached };
        Part { tokens, uncached }
    }
}

/// A part of a band that `level` entries lie over, under an
/// admission whose entries reserve room (`reserved_share`): a worker has
/// room for it under the band's own mark on each load limit
/// ([`super::BandEntries::ceiling_of`]). The level is the part's type: the turn
/// of a part under an admission that reserves nothing holds no instruction
/// of a level.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Under<B> {
    /// The part, as its load limits count it.
    pub(crate) part: B,
    /// The level of its band ([`super::BandEntries::level_of`]).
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

/// How many locks the bookings stand under: a request takes the one of
/// its key.
const SHARDS: usize = 16;

/// One request whose part stands on the workers that its placing call
/// picked: the member it stands on in each pool, the pools where it still
/// stands, whether its decodes' part stands on to the decode's send
/// ([`Admitted::books_to_send`]), and whether a decode call issued the
/// side ([`Bookings::asked_by_call`]).
#[derive(Debug)]
struct Booking {
    /// The member that the part stands on in the first pool and in the
    /// decodes' ([`Since`]): `None` where no load limit counts the picked
    /// worker there, and where the part was never put on that pool.
    on: [Option<Arc<Since>>; 2],
    part: Part,
    /// The tokens of the part left to prefill, as the first pool's member
    /// counts them: its whole prompt where it states none, for a later document that reads them.
    left: i64,
    pools: u8,
    to_send: bool,
    /// A decode call issued the pair's decode, and no other word of the
    /// pair came since but a release of that side alone. The record then
    /// stands with no pool left too: a call that takes no decode puts
    /// the part on its worker again from it ([`Bookings::books_again`]).
    asked: bool,
    /// State of this single booking's `sent.in_flight` unsent unit once a
    /// primary `Placed::guard` or `Placed::ahead` transfers it to `worker.load()`.
    in_flight: Option<super::UnsentInFlight>,
}

impl Booking {
    /// The tokens left to prefill that the member of `pool` counts of the
    /// part: the first pool's load limits alone name that term.
    const fn left_in(&self, pool: usize) -> i64 {
        if pool == 0 {
            self.left
        } else {
            0
        }
    }

    /// Puts the part on the member that a pick of `named` stands on in
    /// the pool at `pool`, as `senders` names that worker's members, and
    /// keeps the member: the worker is judged by the part
    /// ([`Since::picked`]). Nothing where no load limit counts the worker
    /// there.
    #[inline(always)]
    fn put(
        &mut self,
        senders: &Senders,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        named: (WorkerId, u16),
    ) {
        let Some(member) = member_among(senders, load_limits, pool, named) else {
            return;
        };
        member.picked(self.part, self.left_in(pool));
        if let Some(on) = self.on.get_mut(pool) {
            *on = Some(Arc::clone(member));
        }
    }

    /// The part stands on its workers in `pools` from here, with no test:
    /// each is judged by it ([`Since::picked`]).
    fn stands(&mut self, pools: u8) {
        self.pools |= pools;
        for (pool, member) in self.on.iter().enumerate() {
            if pools & (1 << pool) != 0 {
                if let Some(member) = member {
                    member.picked(self.part, self.left_in(pool));
                }
            }
        }
    }

    /// The part comes off the workers it stands on in those of `pools`
    /// where it still stands, with no send: each is judged again
    /// ([`Since::unpicked`]).
    fn ends(&mut self, pools: u8) {
        let ending = self.pools & pools;
        self.pools &= !pools;
        let release_first_in_flight = if ending & FIRST_POOL != 0 {
            match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(true),
            }
        } else {
            false
        };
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

    fn ends_without_rejudge(&mut self, pools: u8) {
        let ending = self.pools & pools;
        self.pools &= !pools;
        let release_first_in_flight = if ending & FIRST_POOL != 0 {
            match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(true),
            }
        } else {
            false
        };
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

    /// Only the original member can convert a booking. On a miss the caller counts
    /// the send on every current member, including a worker that rejoined.
    fn sent(
        &mut self,
        pool: u8,
        went: (WorkerId, u16),
        (part, held): (Part, Option<u32>),
        beside: impl FnOnce(&Arc<Since>),
    ) -> bool {
        if self.pools & pool == 0 {
            return false;
        }
        self.pools &= !pool;
        let at = usize::from(pool == DECODES);
        let release_in_flight = if pool == FIRST_POOL {
            match self.in_flight.take() {
                None => true,
                Some(super::UnsentInFlight::Taken) => false,
                Some(super::UnsentInFlight::Ahead(state)) => state.finish_booking(false),
            }
        } else {
            false
        };
        let Some(member) = self.on.get(at).and_then(Option::as_ref) else {
            return false;
        };
        let left = self.left_in(at);
        let memberships = member.memberships(went);
        if memberships == 0 {
            member.unpicked(self.part, left, release_in_flight);
            return false;
        }
        if release_in_flight && member.load.live_worker.is_some() {
            member.load.add_unsent(-1);
            member.rejudged();
        }
        member.went((self.part, left), (part, member.left_of(part, held)));
        if memberships > 1 {
            beside(member);
        }
        true
    }
}

/// The key a booking is kept under: its request's seed, or the number of
/// its request's lease. The value says which of the two it is. A host
/// states a request's seed and a store mints a lease's number, so one
/// number may be both: a booking kept under the one is never found under
/// the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Key {
    /// A request's seed: a single request's, and under a controller each
    /// request's until its lease is filed.
    Seed(u64),
    /// The number of a request's lease: a pair's, and under a controller
    /// each request's from its filing on.
    Lease(u64),
}

pub(crate) type BookingKey = (u64, Key);

/// The pool of a plan's one list, and of a pair's prefills, as a booking
/// on an admission's load limits names its pools: the pool a single's word or a
/// prefill's ends a booking on.
pub(crate) const FIRST_POOL: u8 = 1;
/// The pool of a pair's decodes: the pool a decode's word ends a booking
/// on.
pub(crate) const DECODE_POOL: u8 = 2;

/// The pool a booking ends on at the dispatch of `side`: none at an
/// encode side's, which books none.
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
pub(crate) fn booked(decision: &Decision, lease: &Lease) -> Option<BookingKey> {
    let pick = decision.pick()?;
    let key = match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    };
    pick.targets.booked().then_some((lease.generation, key))
}

/// The key an admission keeps what the limits charged a request under,
/// whatever its pick bears: the key of its booking ([`booked`]), which no
/// word of the pick says for a charge. `None` for a decision that picked
/// no worker: nothing stands for it.
///
/// A function of its own beside [`booked`], which stands as it did: a
/// lease's word under a document that states no limit of tokens runs no
/// line of this one.
pub(crate) fn key(decision: &Decision, lease: &Lease) -> Option<Key> {
    let pick = decision.pick()?;
    Some(match lease.side {
        Side::Single => Key::Seed(pick.trace.seed),
        Side::Prefill | Side::Decode | Side::Encode => Key::Lease(lease.id.0),
    })
}

/// One lock protects bookings and token charges by request key. Separate maps
/// keep charge data out of bookings when no token limit applies.
#[derive(Debug, Default)]
struct Standing {
    booked: FxHashMap<Key, Booking>,
    charged: FxHashMap<Key, Charged>,
    /// A chosen decode awaits issue ([`Admitted::stands_chosen`]). The prefill's end or
    /// release drops the pair's charge only while it is here ([`Admitted::never_went`]).
    chosen: FxHashMap<Key, Charged>,
    /// A call may give up the decode it issued ([`Admitted::asked`]). [`Admitted::decode_given_up`]
    /// restores the charge to `chosen` only if the pair's next event releases that side alone.
    asked: FxHashMap<Key, Charged>,
    /// The controller tracks leases by number for requests an arrival may evict
    /// ([`Admitted::keep_out`]). Without that right the map stays empty.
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

type SlotKey = (Arc<(Box<str>, Box<str>)>, usize, super::Key);

/// Each member's slot by its admission, model, pool and worker, and the count to drop dead ones at.
#[derive(Debug, Default)]
pub(super) struct Slots(Mutex<(FxHashMap<SlotKey, Weak<BookedSlot>>, usize)>);

/// What an engine keeps across its documents: each one's bookings by its number, for a lease's
/// word behind a later document, a table that stays empty for a document gone, and the slots.
#[derive(Debug, Default)]
pub(crate) struct ActiveBookings {
    documents: RwLock<Vec<(u64, Arc<Bookings>)>>,
    none: Arc<Bookings>,
    pub(super) slots: Arc<Slots>,
}

/// What stands under one engine until the words of each request's lease
/// end it, by the key of each one's request.
#[derive(Debug, Default)]
pub(crate) struct Bookings([Mutex<Standing>; SHARDS]);

impl Bookings {
    fn of(&self, key: Key) -> &Mutex<Standing> {
        // A seed's low bits are drawn, and a lease's number counts up.
        let (Key::Seed(number) | Key::Lease(number)) = key;
        let at = usize::try_from(number % SHARDS as u64).unwrap_or(0);
        &self.0[at % SHARDS]
    }
}

impl Admitted {
    /// Whether any admission keeps a booking ([`Hold::keeps`]). Each lease release checks this flag
    /// before ending a booking.
    #[inline(always)]
    pub(crate) const fn holds(&self) -> bool {
        self.keeps
    }

    /// Whether any admission holds requests ([`Hold::enforce`]).
    #[cfg(feature = "follower")]
    pub(crate) fn enforces(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.enforce)
    }

    /// Whether an admission of the document may put a placed request out:
    /// a queue of its scheduler states the right
    /// ([`super::BandEntries::puts_out`]).
    pub(crate) fn puts_out(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.entries.puts_out())
    }

    /// Keeps a controller's offer or listing until the lease's next word.
    #[cfg(feature = "controller")]
    pub(crate) fn keep_out(&self, lease: u64, kept: OfLease) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        standing.outs.insert(lease, kept);
    }

    /// Takes the offer or listing, if any, under this document.
    #[cfg(feature = "controller")]
    pub(crate) fn take_out(&self, lease: u64) -> Option<OfLease> {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        if standing.outs.is_empty() {
            return None;
        }
        standing.outs.remove(&lease)
    }

    /// A decode call was counted, or one side ended while the other remained live.
    #[cfg(feature = "controller")]
    pub(crate) fn counted_side(&self, lease: u64, side: Side, tokens: Option<(u32, u32)>) {
        let mut standing = self.bookings.of(Key::Lease(lease)).lock();
        match (standing.outs.get_mut(&lease), tokens) {
            (Some(OfLease::Listed { room, listed }), count) => {
                room.sent_listed(listed, side, count);
            }
            (Some(OfLease::Offered { ended, .. }), None) => *ended = Some(side),
            _ => {}
        }
    }

    /// The bands that the document's admissions which keep a booking hold
    /// ([`Hold::keeps`]), as one range over each one's, both ends
    /// inclusive: `None` where no admission keeps one. A request of a band
    /// outside the range books on none of them.
    pub(crate) fn held_bands(&self) -> Option<(i32, i32)> {
        let holding = self.admissions.iter().filter(|of| of.hold.keeps());
        let bands = holding.map(|of| of.bands);
        bands.reduce(|(least, most), (low, high)| (least.min(low), most.max(high)))
    }

    /// What the engine keeps across its documents: under no engine, the slots alone.
    pub(crate) fn active(&self) -> &ActiveBookings {
        self.active.get_or_init(Arc::default)
    }

    /// This document's own bookings, where the words of its own leases end them.
    pub(crate) fn bookings(&self) -> &Bookings {
        &self.bookings
    }

    /// A request's placing call picked its workers: its `part` goes on
    /// the workers that `picked` names in `pools` of `load_limits`, and
    /// stands there under `key`, so that the words of its request's lease
    /// end it ([`Self::unbook`], [`Self::sent_booked`]). The answer is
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
        let mut standing = self.bookings.of(key).lock();
        standing.record(key, || self.put_on(load_limits, part, pools, picked))
    }

    /// Puts `part` on the workers that `picked` names in `pools` of
    /// `load_limits`: the first pool's on the pick's own worker, and the
    /// decodes' on its pair's decode. A worker that no load limit counts
    /// there bears nothing. Load limits that read the tokens left to
    /// prefill take the part's own number of them on the first pool, and
    /// its whole prompt where it states none ([`Left`]).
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
            asked: false,
            in_flight: None,
        };
        // One read of the table of senders serves both pools.
        let senders = self.senders.load();
        if pools & FIRST_POOL != 0 {
            booking.put(&senders, load_limits, 0, (picked.id, picked.dp_rank));
        }
        if let Some(pair) = picked.pair.filter(|_| pools & DECODE_POOL != 0) {
            let decode = (pair.decode_id, pair.decode_dp_rank);
            booking.put(&senders, load_limits, 1, decode);
        }
        booking
    }

    /// The members that a part placed on `picked` stands on in `pools` of
    /// `load_limits`: the first pool's is the pick's own worker, and the
    /// decodes' its pair's decode. `None` for a worker that no load limit
    /// counts there, and for a pool outside `pools`. The entry of a
    /// request that an arrival may put out keeps them
    /// ([`Self::list_placed`]). A booking finds its own
    /// ([`Self::put_on`]).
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

    /// The send of the side whose pool is `pool` was counted on the rank
    /// that `went` names, for the request booked under `key`: whether its
    /// part stood on that worker, and so stands among the worker's sends
    /// from here ([`Since::went`]). Where it did not, the caller counts
    /// the send on its worker. Where it did, and other load limits count
    /// that worker too, each of their members takes the send as `sent`
    /// states it, as it takes a send that no pick put on its worker
    /// ([`Self::sent_beside`]): the booked part stood on one member alone.
    /// That member takes the send as `sent` states it too: its whole
    /// prompt, and what its worker holds of that. The record's pool ends
    /// either way, as at [`Self::unbook`].
    pub(crate) fn sent_booked(
        &self,
        (generation, key): BookingKey,
        pool: u8,
        went: (WorkerId, u16),
        sent: (Part, Option<u32>),
    ) -> bool {
        // Another document's booking: the caller counts the send, and its lease's word ends it.
        if generation != self.generation {
            return false;
        }
        let mut kept = self.bookings.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return false;
        };
        let booking = record.get_mut();
        let moved = booking.sent(pool, went, sent, |member| {
            self.sent_beside(went, sent.0, sent.1, member);
        });
        booking.asked = false;
        if booking.pools == 0 {
            record.remove();
        }
        moved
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
    /// an earlier document's engine, or a request that booked none. What
    /// the limits charged the request stands until its own end.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        self.bookings.unbook(key, pools);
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
        booking.asked = false;
        if booking.pools == 0 {
            record.remove();
        }
    }
}

impl Slots {
    /// The slot of `key`'s worker in `pool` of `limits`, which a member of another document's
    /// limits of that admission and model shares. A member that joins again starts a new one.
    pub(super) fn of(&self, limits: &LoadLimits, pool: usize, key: super::Key) -> Arc<BookedSlot> {
        let (slots, drop_at) = &mut *self.0.lock();
        let key = (Arc::clone(&limits.family), pool, key);
        let kept = slots.get(&key).and_then(Weak::upgrade);
        if let Some(slot) = kept.filter(|slot| slot.generation.load(SeqCst) != limits.generation) {
            return slot;
        }
        if slots.len() >= *drop_at {
            slots.retain(|_, slot| slot.strong_count() != 0);
            *drop_at = 2 * slots.len() + 16;
        }
        let slot = Arc::default();
        slots.insert(key, Arc::downgrade(&slot));
        slot
    }
}

impl ActiveBookings {
    /// Keeps `bookings`, the document `generation`'s, and lets an earlier document's go once
    /// that document is gone and its last booking ended.
    pub(super) fn keep(&self, generation: u64, bookings: &Arc<Bookings>) {
        let books = |kept: &Bookings| kept.0.iter().any(|kept| !kept.lock().booked.is_empty());
        let mut kept = self.documents.write();
        kept.retain(|(_, kept)| Arc::strong_count(kept) > 1 || books(kept));
        kept.push((generation, Arc::clone(bookings)));
    }

    /// The bookings of the document `generation`, the newest first.
    pub(crate) fn of(&self, generation: u64) -> Arc<Bookings> {
        let kept = self.documents.read();
        let found = kept.iter().rev().find(|(of, _)| *of == generation);
        Arc::clone(found.map_or(&self.none, |(_, kept)| kept))
    }
}

impl Bookings {
    /// [`Admitted::unbook`], under the document that keeps these bookings.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        self.end(key, pools, false);
    }

    /// [`Self::unbook`], by a word that is the release of the decode alone
    /// where `released`. Behind a decode call such a release may be the
    /// call's own, of a side it issued and could send to nobody: the
    /// record of a pair that a call asked stays then, off the load limits, for
    /// the part to stand again ([`Self::books_again`]). Every other word
    /// ends that wait, and a record with no pool left goes with it. The
    /// prefill's last word always comes, so no record outlives its pair.
    ///
    /// The record is found once ([`Standing::record_of`]): the entry that
    /// reads it takes it out. Read by one find and removed by a second,
    /// the end of a booking hashed its key and probed the map twice.
    fn end(&self, key: Key, pools: u8, released: bool) {
        let mut kept = self.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        booking.ends(pools);
        booking.asked &= released;
        if booking.pools == 0 && !booking.asked {
            record.remove();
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
    pub(crate) fn rekey(&self, seed: u64, lease: u64) {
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
    /// profile books on to its send ([`Admitted::books_to_send`]). Either way
    /// the record stays until the pair's next word: the call may take no
    /// decode, and the part then stands again ([`Self::books_again`]).
    /// One lock, the one this word took before it kept the record.
    pub(crate) fn asked_by_call(&self, key: Key, kept: bool) {
        let mut records = self.of(key).lock();
        let Some(booking) = records.booked.get_mut(&key) else {
            return;
        };
        if kept {
            booking.to_send = true;
        } else {
            booking.ends(DECODES);
        }
        booking.asked = true;
    }

    /// Behind a decode call that took no decode: the pair stands as it
    /// stood before the call, its decode chosen again, and its part
    /// stands on the decodes' load limits again. It is booked with no test of
    /// room: the request passed once, and no load limit holds it a second time.
    /// A decode that stands chosen leaves with its prefill, so the mark of
    /// a side that goes at its own instant is cleared. A pair that no call
    /// asked, or that keeps no record under this engine, books nothing.
    pub(crate) fn books_again(&self, key: Key) {
        let mut kept = self.of(key).lock();
        let Some(booking) = kept.booked.get_mut(&key) else {
            return;
        };
        if !booking.asked {
            return;
        }
        booking.asked = false;
        booking.to_send = false;
        if booking.pools & DECODES == 0 {
            booking.stands(DECODES);
        }
    }

    /// Ends, on the pools `pools`, the booking of the request `held`
    /// lends, where its pick bears the word of one
    /// ([`booked`]): a side of the request was given up, or
    /// left with its prefill. Out of line and cold: a release reads the
    /// held decision here alone.
    #[cold]
    #[inline(never)]
    pub(crate) fn ended(&self, held: &HeldDecision<'_>, pools: u8) {
        if let Some((_, key)) = booked(held.decision, held.lease) {
            // A release that ends the prefill is the pair's last word.
            self.end(key, pools, pools & FIRST == 0);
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
    pub(crate) fn left(&self, held: &HeldDecision<'_>) {
        let Some((_, key)) = booked(held.decision, held.lease) else {
            return;
        };
        // The record's one lock holds the read of a part that stays and
        // the end of one that leaves. The prefill's end is no release of
        // the decode: a call's wait ends here.
        let mut kept = self.of(key).lock();
        let Some(mut record) = kept.record_of(key) else {
            return;
        };
        let booking = record.get_mut();
        booking.asked = false;
        if booking.to_send && booking.pools & DECODES != 0 {
            return;
        }
        booking.ends(DECODES);
        if booking.pools == 0 {
            record.remove();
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

    /// [`Self::record`] for a request that the limits charged too: its
    /// booking and the word of its charge are kept under the key's one
    /// lock ([`Self::charged`]). Returns `(booked, charged_stored)`.
    pub(crate) fn record_charged(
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

    /// The word kept under `key` is a pair's whose decode stands chosen:
    /// its request sends the decode later, and nothing was issued for
    /// that side at the pair's first decision. The word stands apart from
    /// here until the side goes ([`Self::went`], [`Self::asked`]), and the
    /// prefill's last word takes it where the side never did
    /// ([`Self::never_went`]).
    pub(crate) fn stands_chosen(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.charged.remove(&key) {
            kept.chosen.entry(key).or_insert(word);
        }
    }

    /// The chosen decode of the pair under `key` went with no decode
    /// call: its dispatch says so. Its word stands with those of the
    /// requests that are out from here: the decode's own end takes it
    /// ([`Self::settled`]), and the prefill's last word leaves it.
    pub(crate) fn went(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    /// A decode call issued the chosen decode of the pair under `key`.
    /// The call may take no decode: it then gives the side up by name,
    /// and the pair stands as before the call, its decode chosen again
    /// ([`Self::decode_given_up`]). So the word waits apart for the pair's
    /// next word. The decode's own end takes it there
    /// ([`Self::settled`]), and the prefill's last word puts it with those
    /// of the requests that are out ([`Self::never_went`]).
    pub(crate) fn asked(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        if let Some(word) = kept.chosen.remove(&key) {
            kept.asked.entry(key).or_insert(word);
        }
    }

    /// The prefill of the pair that `held` lends said its last word, its
    /// end or its release. A decode that never went leaves with it: one
    /// that still stood chosen, and one its host gave up by name, of which
    /// no word was said. The word of such a pair's charge ends here,
    /// untrued. A decode that went keeps the word for its own end: one
    /// that a decode call issued is out from here, whatever the call's
    /// host does with it.
    #[cold]
    #[inline(never)]
    pub(crate) fn never_went(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.never_went_under(key);
        }
    }

    /// [`Self::never_went`] by the key that the word stands under: the
    /// pair's prefill said its last word, and the word of a pair whose
    /// decode never went ends here, untrued. A controller's file tells a
    /// lease's words under no seed, so it names the key itself: the
    /// number of the pair's lease.
    pub(crate) fn never_went_under(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        if let Some(word) = kept.asked.remove(&key) {
            kept.charged.entry(key).or_insert(word);
        }
    }

    /// The decode of the pair that `held` lends was given up alone, by
    /// name, ahead of its send. Where a decode call issued the side and no
    /// other word of the pair came since, the release may be that call's
    /// own, of a side it could send to nobody: the decode stands chosen
    /// again, and the word with it ([`Self::stands_chosen`]). The pair's
    /// prefill has its last word still to say there, since a decode call
    /// asks behind a prefill that is held. Any other decode that is given
    /// up ends the word of its pair's charge, untrued.
    #[cold]
    #[inline(never)]
    pub(crate) fn decode_given_up(&self, held: &HeldDecision<'_>) {
        if let Some(key) = key(held.decision, held.lease) {
            self.decode_given_up_under(key);
        }
    }

    /// [`Self::decode_given_up`] by the key that the word stands under:
    /// the pair's decode was given up alone, ahead of its send. A word
    /// that waits behind a decode call stands chosen again, and any other
    /// ends untrued. A controller names the pair's lease number when its
    /// file reports the decode's release, including an issue taken back.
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

    /// The side that states the tokens of the request `held` lends was
    /// given up with no outcome: a single's one side, or a pair's two
    /// sides in one word. The word of the request's charge ends here,
    /// untrued, wherever it stands: a request that is given up keeps its
    /// charge. A part of it that was charged as cached by an estimate
    /// moves to the uncached budget, at the instant `now` reads
    /// ([`Self::untrued`]).
    #[cold]
    #[inline(never)]
    pub(crate) fn given_up(&self, held: &HeldDecision<'_>, now: impl FnOnce() -> u64) {
        if let Some(key) = key(held.decision, held.lease) {
            self.give_up_key(key, now);
        }
    }

    /// Removes any stored charge under `key` and applies the untrued
    /// estimated-cache budget correction ([`Self::untrued`]).
    #[cold]
    #[inline(never)]
    pub(crate) fn give_up_key(&self, key: Key, now: impl FnOnce() -> u64) {
        if let Some(charged) = self.given_up_under(key) {
            self.untrued(charged, now);
        }
    }

    /// [`Self::given_up`] by the key that the word stands under: the word
    /// of a request's charge ends untrued, wherever it stands. A
    /// controller's file tells a lease's words under no seed, so it names
    /// the key itself: the number of the lease that it filed. The answer
    /// is the word that stood with the requests that are out: a single's,
    /// which alone may hold an estimate, and never does at a controller.
    pub(crate) fn given_up_under(&self, key: Key) -> Option<Charged> {
        let mut kept = self.bookings.of(key).lock();
        kept.chosen.remove(&key);
        kept.asked.remove(&key);
        kept.charged.remove(&key)
    }

    /// The limits' part of a word that ends untrued, `charged`: an end
    /// that failed, and a request that is given up. The part that its
    /// decision charged as cached by an estimate moves to the uncached
    /// budget ([`limits::untrued`]): no count confirmed it, and a retry or
    /// a later ask of the request is handed no word of it. Out of line: a
    /// good end runs none of it.
    #[cold]
    #[inline(never)]
    pub(crate) fn untrued(&self, charged: Charged, now: impl FnOnce() -> u64) {
        let (limits, _) = self.trued_at(charged.admission());
        limits::untrued(limits, charged, now);
    }

    /// The tokens that the charge of the single request `held` lends was
    /// charged as cached: `None` for a request that no limit of tokens
    /// charged. The word stays for its lease's end. Cold: only a put-out asks.
    #[cold]
    #[inline(never)]
    pub(crate) fn kept_cached(&self, held: &HeldDecision<'_>) -> Option<u32> {
        let key = key(held.decision, held.lease)?;
        let kept = self.bookings.of(key).lock();
        kept.charged.get(&key).map(Charged::cached)
    }

    /// A single request's end or a pair's decode settles its token charge
    /// once by key ([`Self::settled_under`]). The lock covers only the take,
    /// including a charge waiting on a decode call. Read the engine clock
    /// in microseconds only for a charge that moves.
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

    /// [`Self::settled`] by the key that the word stands under, for the
    /// end of the side that states the request's tokens: the charge kept
    /// under `key` is taken, once, and a good end trues its limits up by
    /// the counts that `outcome` states. An end that failed keeps its
    /// charge, less an estimate's part that moves to the uncached budget
    /// ([`Self::untrued`]), and a key that keeps no word settles nothing.
    ///
    /// A controller's file tells a lease's words under no seed, so it
    /// names the key itself: the number of the lease that it filed
    /// ([`Self::charged`]). Its caller hands the end of a single's lease or
    /// of a pair's decode.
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

    /// Moves a single booking's unsent `sent.in_flight` unit under `key` into
    /// the primary guard that `make_guard` makes (it raises `worker.load()`),
    /// in one change that no read of the member's live count sees half of, and
    /// judges the worker's other `sent.in_flight` members by the guard at once.
    ///
    /// With `is_ahead`, answers the pairing a
    /// [`Placed::ahead`](crate::tracking::Placed::ahead) guard keeps: a later
    /// `ahead()` guard of a booking whose earlier one lives joins that pairing
    /// as an extra guard, and moves nothing. A guard that pairs with no
    /// booking (none, or one whose unit a live guard carries already) is an
    /// extra guard: every `sent.in_flight` member of its worker is judged by
    /// it.
    pub(crate) fn pair_primary_guard<R>(
        &self,
        key: Option<BookingKey>,
        target: Option<(WorkerId, u16)>,
        is_ahead: bool,
        make_guard: impl FnOnce() -> R,
    ) -> (R, Option<super::AheadState>, bool) {
        if !self.reads_in_flight {
            return (make_guard(), None, false);
        }
        if let Some((generation, key)) = key {
            let _defer = super::defer_in_flight_observers();
            let other = (generation != self.generation).then(|| self.active().of(generation));
            let mut kept = other.as_deref().unwrap_or(&self.bookings).of(key).lock();
            let paired = kept
                .booked
                .get_mut(&key)
                .filter(|booking| booking.pools & FIRST_POOL != 0)
                .and_then(|booking| {
                    let member = booking.on[0].clone()?;
                    member
                        .load
                        .live_worker
                        .is_some()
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
                        let reopened = self.judge_in_flight(worker, Some(&member));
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
                        let reopened = self.judge_in_flight(worker, took_unit.then_some(&member));
                        return (guard, result_state, reopened);
                    }
                    Some(super::UnsentInFlight::Taken) => {}
                }
                drop(kept);
            }
        }
        let guard = make_guard();
        let reopened = target.is_some_and(|worker| self.judge_in_flight(worker, None));
        (guard, None, reopened)
    }

    /// Judges each `sent.in_flight` member of `worker` but `but` by its live
    /// count, where a guard raised it ([`Since::judged`]). Returns whether any
    /// stale-cross revalidation cleared an overload mark and owed a wake.
    fn judge_in_flight(&self, worker: (WorkerId, u16), but: Option<&Arc<Since>>) -> bool {
        let mut reopened = false;
        if let Some(members) = self.senders.load().get(&worker) {
            for since in &**members {
                if since.load.live_worker.is_some()
                    && !but.is_some_and(|but| Arc::ptr_eq(but, since))
                {
                    reopened |= since.judged();
                }
            }
        }
        reopened
    }

    /// Judges each `sent.in_flight` member of `worker` again by its live
    /// count, where a guard of the worker dropped or an unsent unit left it
    /// ([`Since::rejudged`]): a member that reopens owes its waiting tickets a
    /// wake, which the caller hands on.
    pub(crate) fn rejudge_in_flight(&self, worker: (WorkerId, u16)) {
        if let Some(members) = self.senders.load().get(&worker) {
            for since in &**members {
                if since.load.live_worker.is_some() {
                    since.rejudged();
                }
            }
        }
    }

    /// The live `sent.in_flight` each member of `worker` reads now, read with
    /// no lock held.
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

    /// The load limits of the admission named `name` for `model`, where the
    /// bindings that take the model's requests at `phase` name that
    /// admission and it holds requests: made where the model was not
    /// asked yet, so a ticket that waits under an earlier document keeps
    /// its place under this one.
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
