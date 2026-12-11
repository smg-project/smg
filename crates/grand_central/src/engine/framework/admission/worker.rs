//! One worker under one admission's load limits: what the host put on it
//! since its last restate, its judgment against each load limit's marks,
//! and the room that a waiting request's size is set against.

use std::sync::{
    atomic::{
        AtomicI64, AtomicU32, AtomicU64,
        Ordering::{Relaxed, SeqCst},
    },
    Arc,
};

use tracing::warn;

use super::{
    booked::{Booked, Left, Measure},
    crossed_for, fits, has_room, over_bit, put_out, reaches, uncounted_bit, under, LoadLimitRule,
    LoadLimits, OwnLimit, Part, Since, Stated, Tally, SLACK, UNCOUNTED, UNDER_SLACK, WAITS,
};
use crate::engine::WorkerId;

/// One request's part as a tally takes it ([`Tally::less`]).
pub(super) fn one(part: Part, left: i64) -> (i64, i64, i64) {
    (1, i64::from(part.tokens), left)
}

impl Tally {
    /// Adds one request of `part`, with `left` of its tokens left to
    /// prefill: zero under load limits that read none.
    #[inline(always)]
    pub(super) fn add(&self, part: Part, left: i64) {
        self.requests.fetch_add(1, SeqCst);
        self.tokens.fetch_add(i64::from(part.tokens), SeqCst);
        if left != 0 {
            self.left.fetch_add(left, SeqCst);
        }
    }

    /// Takes `taken` out: what [`Self::take`] read of another tally, or
    /// one request's part as [`Self::add`] put it in.
    pub(super) fn less(&self, (requests, tokens, left): (i64, i64, i64)) {
        self.requests.fetch_sub(requests, SeqCst);
        self.tokens.fetch_sub(tokens, SeqCst);
        if left != 0 {
            self.left.fetch_sub(left, SeqCst);
        }
    }

    /// Moves the tokens and the tokens left to prefill of one request by
    /// signed differences, a fall ahead of a rise: no read between the two
    /// finds more than both ends hold.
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

    /// Takes everything out, and says what it was.
    pub(super) fn take(&self) -> (i64, i64, i64) {
        let taken = |count: &AtomicI64| count.swap(0, SeqCst);
        (
            taken(&self.requests),
            taken(&self.tokens),
            taken(&self.left),
        )
    }

    /// What the tally holds.
    #[inline(always)]
    pub(super) fn read(&self) -> (i64, i64, i64) {
        let read = |count: &AtomicI64| count.load(SeqCst);
        (read(&self.requests), read(&self.tokens), read(&self.left))
    }

    /// States the tally whole: the counts at which a member is judged
    /// ([`Since::near`]).
    pub(super) fn state(&self, (requests, tokens, left): (i64, i64, i64)) {
        self.requests.store(requests, SeqCst);
        self.tokens.store(tokens, SeqCst);
        self.left.store(left, SeqCst);
    }

    /// Whether a count of the tally stands at or past the same count of
    /// `near`.
    #[inline(always)]
    pub(super) fn past(&self, near: &Self) -> bool {
        let at = |count: &AtomicI64, most: &AtomicI64| count.load(SeqCst) >= most.load(SeqCst);
        at(&self.requests, &near.requests)
            || at(&self.tokens, &near.tokens)
            || at(&self.left, &near.left)
    }
}

impl Stated {
    /// What the load limit held of the worker with the host's own sends
    /// in it, and what the worker can hold.
    #[inline(always)]
    pub(super) fn read(&self) -> ((f64, f64), f64) {
        let word = |bits: &AtomicU64| f64::from_bits(bits.load(SeqCst));
        ((word(&self.load), word(&self.sends)), word(&self.cap))
    }
}

impl LoadLimits {
    /// The two sides of a test of a bound, for a worker's load against
    /// `mark`, and what stands beside the bound: under a load limit that
    /// held `used` of the worker at its last restate, `sends` of that the
    /// host's own, with `added` put on it by the host since. At the whole
    /// share they are the load, the two together, and the mark. A host
    /// that keeps to a share `s` stays
    /// with its whole side, what it put on the worker since and its sends
    /// that the restate read, under its share of the mark less the
    /// reports' side: the one statement of the share's bound. Every term
    /// of it stands on the use's side here:
    /// `added + s * used + (1 - s) * sends` against `s * mark`. So both
    /// sides stand at the scale of the mark, and no test reads a
    /// difference against the slack. A hold that follows the count of
    /// hosts bears a share of zero
    /// ([`Hold::FOLLOWS`]) and takes that arm under the count `n` in
    /// force, as the engine's upkeep stated it last ([`Admitted::turn`]):
    /// `n * added + used + (n - 1) * sends` against the mark, with no
    /// division, so a mark that the count divides whole gives that whole
    /// number. At one host, and at a share of 1, the two are the load and
    /// the mark.
    ///
    /// A test of a bound never subtracts, and nothing of a worker's load
    /// lowers a use: a coefficient is above 0 and a value under 0 reads
    /// as 0, so a load is a sum of parts that are not negative. Nothing
    /// stands beside the bound by this function: its third word is 0.0.
    /// A value that is no number stays on the use's side, and every test
    /// says no.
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

    /// What one unit that the host put on a worker weighs on the use's
    /// side of a test ([`Self::sides`]): the count of hosts under a hold
    /// that follows one, and 1 under any other.
    pub(super) fn each(&self) -> f64 {
        let hosts = f64::from_bits(self.share.load(Relaxed));
        if self.hold.share < 1.0 && hosts > 1.0 {
            hosts
        } else {
            1.0
        }
    }

    /// Whether a worker's load reaches `mark`, or stands within the
    /// slack of it ([`reaches`], [`Self::sides`]): the worker is
    /// overloaded there.
    #[inline(always)]
    pub(super) fn reaches(&self, mark: f64, held: (f64, f64), added: f64) -> bool {
        let (load, bound, beside) = self.own_sides(mark, held, added);
        reaches(load, bound, beside)
    }

    /// [`Self::sides`] as a judgment reads them. A host with nothing of
    /// its own on the worker is judged by the worker's whole load: it
    /// takes one request there where the worker has room, whatever its
    /// share, and so before a first count of hosts.
    #[inline(always)]
    fn own_sides(&self, mark: f64, held: (f64, f64), added: f64) -> (f64, f64, f64) {
        if added == 0.0 && held.1 == 0.0 {
            (held.0, mark, 0.0)
        } else {
            self.sides(mark, held, added)
        }
    }

    /// What the host may put on a worker that holds `held` before its
    /// load can reach `mark`: the counts that a pick and a send read ahead
    /// of the worker's judgment are taken from it
    /// ([`LoadLimitRule::nears`], [`Since::judged`]). It is no test of a
    /// bound, and [`Self::reaches`] stays the one test: this word says
    /// where that test starts to be run. It is taken from the sides of
    /// that test with nothing put on the worker ([`Self::sides`]), over what one
    /// unit put on the worker weighs there ([`Self::each`]). It stands a
    /// slack of both sides early, far more than this arithmetic can lose,
    /// so the test is never run late. A side that is no number has every
    /// part judged.
    pub(super) fn near(&self, mark: f64, held: (f64, f64)) -> f64 {
        let (load, bound, _) = self.sides(mark, held, 0.0);
        let early = (bound.abs() + load.abs()) * (SLACK - 1.0);
        let near = (bound * UNDER_SLACK - load - early) / self.each();
        if near.is_nan() {
            f64::NEG_INFINITY
        } else {
            near
        }
    }

    /// Whether a worker that stood over the mark `over` is back: its load
    /// has fallen to the reopen mark `back`, and stands under `over`
    /// ([`fits`], [`under`]). Where the reopen mark is the mark itself the
    /// second test bites: a load at the mark is overloaded. Each side is
    /// a number here: a report's values are held to finite ones where
    /// they are written, and a worker that no load limit counts is judged
    /// by none. `beside` is what stands beside both bounds: the part of a
    /// request that an arrival may put out, where no count holds it
    /// ([`Since::frees`]), and nothing at a worker's own judgment.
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
        // A load that the part beside the bound covers whole is under
        // every bound: past two to the 53rd bounds the sum holds no bound.
        let covered = beside > 0.0 && bound > 0.0 && at <= beside;
        fits(load, mark, beside) && (under(at, bound, beside) || covered)
    }

    /// Moves the counts of `pool` by one write of a member's word, from
    /// `was` to `is`: the workers that have room for each level
    /// ([`has_room`]), and the workers that each load limit of the pool
    /// counts ([`uncounted_bit`]). Each write of a word is one atomic step
    /// that states both words, so the counts follow every word, whichever
    /// thread wrote it.
    pub(super) fn moved(&self, pool: usize, was: u64, is: u64) {
        let turned = |was: bool, is: bool, count: &AtomicU32| {
            if was && !is {
                count.fetch_sub(1, SeqCst);
            } else if is && !was {
                count.fetch_add(1, SeqCst);
            }
        };
        let free = self.pools[pool].free.iter().enumerate();
        for (level, free) in free.take(self.hold.entries.levels()) {
            let (had, has) = (has_room(was, level), has_room(is, level));
            if had != has {
                free.fetch_add(i32::from(has) - i32::from(had), SeqCst);
            }
        }
        for (at, (rule, counted)) in self.limits().enumerate() {
            if rule.pool == pool {
                let bit = uncounted_bit(at);
                turned(was & bit == 0, is & bit == 0, counted);
            }
        }
    }
}

impl Since {
    /// Whether a send to the rank `rank` of `worker` goes to this member.
    pub(super) fn names(&self, (worker, rank): (WorkerId, u16)) -> bool {
        let (id, first, ranks) = self.worker;
        id == worker && rank >= first && rank - first < ranks
    }

    /// Whether the member stands in `pool` of `load_limits`.
    pub(super) fn stands_in(&self, load_limits: &Arc<LoadLimits>, pool: usize) -> bool {
        self.pool == pool && Arc::ptr_eq(&self.load_limits, load_limits)
    }

    /// A request's placing call picked the worker: its part stands on
    /// the worker from here, as a send does, until its send is counted
    /// ([`Self::went`]) or it comes off ([`Self::unpicked`]). The worker
    /// is judged by it ([`Self::judged`]).
    #[inline(always)]
    pub(super) fn picked(&self, part: Part, left: i64) {
        self.on.add(part, left);
        self.judged();
    }

    /// One send to the worker of a request that no pick put on it: it
    /// counts among the sends, and the worker is judged by it
    /// ([`Self::judged`]).
    #[inline(always)]
    pub(super) fn sent(&self, part: Part, left: i64) {
        self.on.add(part, left);
        self.sent.add(part, left);
        self.judged();
    }

    /// The send of a part that a pick put on the worker was counted, as
    /// its dispatch states it: `sent`, where the pick booked `booked`,
    /// each with its tokens left to prefill. Where the two agree the part
    /// stands among the sends from here, and the worker's next restate
    /// takes it: the load did not move, so nothing is judged. Where they
    /// differ the load moves by the difference ([`Self::moved_by`]): an
    /// estimate is the floor over the request's list, and the picked
    /// worker may hold less of the prompt.
    #[inline(always)]
    pub(super) fn went(&self, booked: (Part, i64), sent: (Part, i64)) {
        if booked.0.tokens != sent.0.tokens || booked.1 != sent.1 {
            self.moved_by(booked, sent);
        }
        self.sent.add(sent.0, sent.1);
    }

    /// [`Self::went`] where the dispatch states another part than the pick
    /// booked: what stands on the worker moves from the one to the other,
    /// and the worker is judged again, up or down ([`Self::rejudged`]). A
    /// part that grew may bring it over a mark, and one that shrank may
    /// give it room. Out of line.
    #[cold]
    #[inline(never)]
    pub(super) fn moved_by(&self, booked: (Part, i64), sent: (Part, i64)) {
        let tokens = i64::from(sent.0.tokens) - i64::from(booked.0.tokens);
        self.on.shift(tokens, sent.1 - booked.1);
        self.rejudged();
    }

    /// The tokens left to prefill that this member counts of a send of
    /// `part` whose dispatch states that its worker holds `held` of the
    /// prompt: the first pool's load limits alone name that term, by the
    /// rule and the floor of the count they read ([`LoadLimits::left`]).
    /// Nothing under any other load limits, and for a send that states no
    /// holding.
    #[inline(always)]
    pub(super) fn left_of(&self, part: Part, held: Option<u32>) -> i64 {
        let sized = |_: &u32| self.pool == 0 && self.load_limits.sized();
        let left = held.filter(sized);
        i64::from(left.map_or(0, |held| self.load_limits.left(part.tokens, held)))
    }

    /// A part that a pick put on the worker comes off it with no send:
    /// its request was given up, or its side was decided again. The
    /// worker is judged again, and may have room again
    /// ([`Self::rejudged`]).
    pub(super) fn unpicked(&self, part: Part, left: i64) {
        self.on.less(one(part, left));
        self.rejudged();
    }

    /// Judges the worker behind a part that was put on it: the counts of
    /// what the host put on the worker since its last restate against the
    /// counts that the restate stated for them ([`Self::near`]). Under
    /// each of those the worker's load reaches the lowest level's mark of
    /// no load limit, and nothing else is read: three compares of whole
    /// numbers. From one of them on the worker is judged by the test of
    /// the bound, out of line ([`Self::crossed`]).
    ///
    /// A pick and a send add first and read what the restate stated
    /// second. A restate states first and reads what the host put on the
    /// worker second ([`Held::restate`]). Each of the four is sequentially
    /// consistent, so a part that is judged by an earlier restate's
    /// counts is read by the later restate: no part is judged by neither.
    /// A part that reads one count of an earlier restate and one of a
    /// later added ahead of both reads, so the later restate reads it.
    #[inline(always)]
    pub(super) fn judged(&self) {
        if self.on.past(&self.near) {
            self.crossed();
        }
    }

    /// Judges the worker by the test of the bound, under each load limit
    /// of its pool that names a `sent.` term, with what its last restate
    /// stated and what the host put on it since, and marks it over each
    /// mark that its load reaches: one write of the member's word, which
    /// moves the pool's counts, and the close of the levels that the pool
    /// closes by it. A load limit that does not count the worker states a
    /// capacity that no load reaches. Out of line and cold: a part put on
    /// a worker far under its marks runs none of it.
    #[cold]
    #[inline(never)]
    pub(super) fn crossed(&self) {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut marks = 0;
        let rules = load_limits.rules.iter().zip(&*self.stated);
        for (at, (rule, stated)) in rules.enumerate() {
            if rule.pool != self.pool || !rule.reads_sends() {
                continue;
            }
            // Stated first: a restate takes a send out of the tally ahead
            // of the part that states it, so this order reads it once.
            let (held, cap) = stated.read();
            #[cfg(test)]
            super::tests::run_the_crossing_step();
            let added = rule.added(self.on.read());
            for level in 0..entries.levels() {
                if load_limits.reaches(rule.marks(entries, level, cap).0, held, added) {
                    marks |= over_bit(at, level);
                }
            }
        }
        if self.over.load(SeqCst) & marks == marks {
            return;
        }
        let was = self.over.fetch_or(marks, SeqCst);
        load_limits.moved(self.pool, was, was | marks);
        load_limits.close(self.pool);
    }

    /// Judges the worker again behind a part that came off it, under each
    /// load limit of the pool that names a `sent.` term and counts the
    /// worker: by the two marks of each level, as its restate judges it
    /// ([`Held::restate`]), with what the restate stated. A mark that the
    /// worker stands under again is cleared by one exchange of the word,
    /// which moves the pool's counts: the latch is set by them again, and
    /// an order that waits is owed a wake. A pick or a send that put a
    /// part on the worker inside this pass may have found the mark set,
    /// and written nothing: behind a clear the worker is judged once more
    /// ([`Self::judged`]), so that part is read here, or its own judgment
    /// reads the cleared word.
    #[cold]
    #[inline(never)]
    pub(super) fn rejudged(&self) {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let mut was = self.over.load(SeqCst);
        loop {
            let mut next = was;
            let rules = load_limits.rules.iter().zip(&*self.stated);
            for (at, (rule, stated)) in rules.enumerate() {
                let counts = was & uncounted_bit(at) == 0;
                if rule.pool != self.pool || !rule.reads_sends() || !counts {
                    continue;
                }
                let (held, cap) = stated.read();
                let added = rule.added(self.on.read());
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
            if next == was {
                return;
            }
            match self.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    load_limits.moved(self.pool, was, next);
                    if next & !was != 0 {
                        load_limits.close(self.pool);
                    }
                    if was & !next != 0 {
                        if let Some(me) = self.me.upgrade() {
                            load_limits.offer(&me);
                        }
                        load_limits.latched();
                        load_limits.owe();
                        self.judged();
                    }
                    return;
                }
                Err(now) => was = now,
            }
        }
    }

    /// Whether the worker would have room for a band of `level` with
    /// `part` off it: what an arrival asks of a placed request that it
    /// may put out ([`LoadLimits::put_out`]). `false` for a worker that
    /// has room as it stands, and for one that some load limit does not
    /// count: no request's end gives the arrival a worker there.
    ///
    /// Each load limit whose mark of the level the worker stands over is
    /// asked. One that names a `sent.` term judges the worker as its
    /// restate does ([`Held::restate`]), with the part taken out, and
    /// says no where a count of sends that it reads takes no end
    /// ([`put_out::ends_free`]). One that reads the worker's report alone
    /// says yes: the worker's next report states the request no more.
    ///
    /// The part comes off the counts of what the host put on the worker,
    /// whole and ahead of the coefficients, as far as those counts hold
    /// it. Behind the worker's restate they hold it no more: it stands in
    /// what the restate stated, and the rest of it stands beside the
    /// bound here ([`LoadLimits::is_back`]), as much as it weighs on the
    /// use's side ([`LoadLimits::each`]). No test subtracts one size from
    /// another.
    pub(super) fn frees(&self, level: usize, off: (i64, i64, i64)) -> bool {
        let word = self.over.load(SeqCst);
        let turn = self.restating.load(SeqCst);
        if word & UNCOUNTED != 0 || has_room(word, level) || turn & 1 != 0 {
            return false;
        }
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let on = self.on.read();
        let taken = (off.0.min(on.0), off.1.min(on.1), off.2.min(on.2));
        let stays = (on.0 - taken.0, on.1 - taken.1, on.2 - taken.2);
        let rest = (off.0 - taken.0, off.1 - taken.1, off.2 - taken.2);
        let rules = load_limits.rules.iter().zip(&*self.stated);
        let frees = rules.enumerate().all(|(at, (rule, stated))| {
            if word & over_bit(at, level) == 0 || !rule.reads_sends() {
                return true;
            }
            let (held, cap) = stated.read();
            let (over, back) = rule.marks(entries, level, cap);
            let beside = load_limits.each() * rule.added(rest);
            let frees = load_limits.is_back((over, back), held, rule.added(stays), beside);
            put_out::ends_free(rule) && frees
        });
        // A restate that ran inside the reads moved its sends between them.
        frees && self.restating.load(SeqCst) == turn
    }

    /// Writes the member's word as its restate judged it, `is`, over the
    /// word that the restate read ahead of its judgment, `read`. A pick or
    /// a send may have marked the worker behind that read
    /// ([`Self::crossed`]): its marks stand beside the restate's word
    /// until the worker's next restate. The pool's counts move by the one
    /// exchange that wrote.
    pub(super) fn restated(&self, read: u64, is: u64) {
        let mut was = read;
        loop {
            let next = is | (was & !read);
            match self.over.compare_exchange(was, next, SeqCst, SeqCst) {
                Ok(_) => {
                    if was != next {
                        self.load_limits.moved(self.pool, was, next);
                    }
                    return;
                }
                Err(now) => was = now,
            }
        }
    }

    /// The member leaves its pool: no load limit counts it from here on,
    /// whatever a pick or a send still writes of it.
    pub(super) fn gone(&self) {
        let was = self.over.fetch_or(UNCOUNTED, SeqCst);
        self.load_limits.moved(self.pool, was, was | UNCOUNTED);
    }
}

/// One load limit's reading of a worker for a band: the rule, what the
/// worker holds whole, the band's mark and reopen mark, and the worker's
/// cap.
type Sized<'r> = (&'r LoadLimitRule, (f64, f64), f64, (f64, f64), f64);

impl Since {
    /// The worker's reading under each load limit of its pool that sizes a
    /// request, for a band of `level`: stated first, then the tally, as a
    /// pick reads them ([`Self::crossed`]).
    fn sized(&self, level: usize) -> impl Iterator<Item = Sized<'_>> {
        let load_limits = &*self.load_limits;
        let entries = &load_limits.hold.entries;
        let rules = load_limits.rules.iter().zip(&*self.stated);
        rules.filter_map(move |(rule, stated)| {
            if rule.pool != self.pool || !rule.reads_sends() {
                return None;
            }
            let (held, cap) = stated.read();
            let added = rule.added(self.on.read());
            Some((rule, held, added, rule.marks(entries, level, cap), cap))
        })
    }

    /// The least share of a mark that the worker has left for a band of
    /// `level`, over the load limits that size a request: `None` where it
    /// has no room for the band, and infinity where no load limit bounds
    /// it.
    fn spare(&self, level: usize) -> Option<f64> {
        if !has_room(self.over.load(SeqCst), level) {
            return None;
        }
        let shares = self.sized(level).filter(|sized| sized.4 < f64::INFINITY);
        let shares = shares.map(|(_, held, added, (mark, _), _)| (mark - held.0 - added) / mark);
        Some(shares.fold(f64::INFINITY, f64::min))
    }

    /// Whether the worker's own room holds `part` for a band of `level`:
    /// under each load limit that sizes a request, its load with the part
    /// is at or under the band's mark. A part over a load limit's whole
    /// cap fits where the worker stands at or under its reopen mark.
    fn takes(&self, level: usize, part: Part) -> bool {
        let load_limits = &*self.load_limits;
        let left = if self.pool == 0 && load_limits.sized() {
            i64::from(Left(part).whole().uncached)
        } else {
            0
        };
        self.sized(level).all(|(rule, held, added, marks, cap)| {
            let asked = rule.added(one(part, left));
            if fits(asked, cap, 0.0) {
                fits(held.0 + added + asked, marks.0, 0.0)
            } else {
                load_limits.is_back(marks, held, added, 0.0)
            }
        })
    }

    /// The worker's tightest load limit that sizes a request, as a
    /// measure for a band of `level`, with the share of its mark left.
    fn measure(&self, level: usize) -> Option<(f64, Measure)> {
        let bounded = self.sized(level).filter(|sized| sized.4 < f64::INFINITY);
        let measured = bounded.map(|(rule, held, added, (mark, _), cap)| {
            let load = held.0 + added;
            let room = if reaches(load, mark, 0.0) {
                (mark - load).min(0.0)
            } else {
                mark - load
            };
            let measure = Measure {
                room,
                whole: cap,
                request: rule.terms.sent_requests,
                token: rule.terms.sent_tokens,
                uncached: rule.uncached,
                pool: 1 << self.pool,
            };
            (room / mark, measure)
        });
        measured.min_by(|a, b| a.0.total_cmp(&b.0))
    }
}

impl LoadLimits {
    /// Offers `member` as the worker of its pool that a waiting request's
    /// size is set against ([`Self::fits`]): it takes that place where it
    /// has more room than the worker that holds it. A restate and a part
    /// that came off a worker offer, while a ticket waits.
    pub(super) fn offer(&self, member: &Arc<Since>) {
        if self.latch.load(Relaxed) & WAITS == 0 {
            return;
        }
        let (Some(mine), Some(room)) = (member.spare(0), self.pools.get(member.pool)) else {
            return;
        };
        let mut roomy = room.roomy.lock();
        let held = roomy.upgrade().filter(|held| !Arc::ptr_eq(held, member));
        if held
            .and_then(|held| held.spare(0))
            .is_none_or(|theirs| mine > theirs)
        {
            *roomy = Arc::downgrade(member);
        }
    }

    /// The worker of `pool` that a size is set against, where it has room
    /// for a band of `level` still.
    fn roomy(&self, pool: usize, level: usize) -> Option<Arc<Since>> {
        let member = self.pools.get(pool)?.roomy.lock().upgrade()?;
        has_room(member.over.load(SeqCst), level).then_some(member)
    }

    /// The measure of a turn of a band of `level` ([`Measure`]): the
    /// tightest load limit of the worker that a size is set against
    /// ([`Self::offer`]), over the pools. [`Measure::FULL`] where no worker
    /// has room beyond the turns out, and [`Measure::NONE`] where no such
    /// worker is known or no load limit sizes a request: the earliest
    /// ticket then goes. It writes nothing.
    #[inline(never)]
    pub(crate) fn measure(&self, level: usize) -> Measure {
        if self.closed() & crossed_for(level) != 0 {
            return Measure::FULL;
        }
        let pools = (0..self.pools.len()).filter_map(|pool| self.roomy(pool, level));
        let measures = pools.filter_map(|member| member.measure(level));
        let tightest = measures.min_by(|a, b| a.0.total_cmp(&b.0));
        tightest.map_or(Measure::NONE, |(_, measure)| measure)
    }

    /// Whether a turn would stand for `part` now ([`Self::candidate`]) and
    /// a worker's own room holds the part in each pool of `pools`: the
    /// look of `first-fit` and `best-fit`. The worker asked is the one
    /// offered last with the most room ([`Self::offer`]); a pool where
    /// none is known sizes nothing. It writes nothing.
    #[inline(never)]
    pub(crate) fn fits(&self, part: impl Booked, pools: u8) -> bool {
        let level = part.level();
        let on = pools & self.ruled;
        let held = |pool: usize| {
            let asked = self.roomy(pool, level).filter(|_| on & (1 << pool) != 0);
            asked.is_none_or(|member| member.takes(level, part.whole()))
        };
        self.candidate(part) && (0..self.pools.len()).all(held)
    }
}

impl LoadLimitRule {
    /// Whether a counted worker whose cap is `cap` states no running window under a load limit
    /// that reads it: such a worker is never overloaded.
    pub(super) fn unbound(&self, cap: f64) -> bool {
        cap.is_infinite() && matches!(self.capacity, Some(OwnLimit::RunningWindow))
    }
}

/// The one warning of a worker that states no running window under such a load limit.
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
