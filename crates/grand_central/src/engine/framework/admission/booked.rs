//! The parts an admission books on its pressure lines.
//!
//! **Which admission keeps a booking** ([`Hold::keeps`]): one under
//! `enforce`, and one under `log-only` whose document states a `share`
//! under 1, so that its count reads what `enforce` would hold. Under
//! `log-only` at the whole share a part is judged by the booking's own
//! rule with nothing booked ([`Lines::fits`]): requests that arrive
//! together are each judged against the same room.
//!
//! A request of a held band that passes books its part on every line of
//! its pools at once ([`Lines::book`]): one request and its prompt's
//! tokens, as a count of sends takes them. The part stays in each line's
//! use until its send is counted there, or until its request is given up
//! ([`Admitted::unbook`]). So the room a load report opens is handed out
//! once, and a line reads every request that is on its way to its workers.
//!
//! A booking is kept by the key of its request ([`Admitted::record`]): a
//! single request's seed, a pair's lease. The key says which of the two
//! it is ([`Key`]). The words of the request's lease end it, a pool at a
//! time and each pool once, whichever word says so twice. A lease's guard
//! says a word of each side it holds, at its drop too, so no booking
//! outlives its request.

use std::{
    collections::hash_map::Entry,
    sync::{
        atomic::{
            AtomicI64,
            Ordering::{Acquire, Relaxed, Release},
        },
        Arc,
    },
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::{Admitted, Engine, LineRule, Lines, Part, Sums, CROSSED, POOLS, UNLISTED, WAITS};
pub(crate) use crate::engine::lease_events::{DECODE_POOL as DECODES, FIRST_POOL as FIRST};
use crate::{
    engine::{decision_engine::HeldDecision, lease_events, view::Phase},
    stages::cost_terms::Coefficients,
};

/// The encoders' pool among the pools of a request's road
/// ([`Lines::ENCODERS`]): the road of a request with an item holds it
/// beside its pair's two. No part is booked on it.
pub(crate) const ENCODERS: u8 = 1 << Lines::ENCODERS;

/// What an admission's document says of the requests it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hold {
    /// Whether the admission holds requests (`mode: enforce`). Under
    /// `log-only` it counts what it would hold.
    pub(crate) enforce: bool,
    /// The part of a line's room this host may use (`share`): the whole
    /// of it for a host that reads no share.
    pub(crate) share: f64,
    /// The longest a ticket waits, in milliseconds (`queue_timeout_ms`).
    pub(crate) queue_timeout_ms: u32,
    /// The most tickets the admission holds in one host (`queue_size`).
    pub(crate) queue_size: u16,
    /// The range a refusal's retry hint is drawn from, in seconds
    /// (`retry_after_s`).
    pub(crate) retry_after_s: (u16, u16),
}

impl Hold {
    /// Whether a part that passes stays booked until its send: under
    /// `enforce`, and under `log-only` at a `share` under 1. Such an
    /// admission's document hears the words of its leases that end a
    /// booking, which every request of the document pays for. Under
    /// `log-only` at the whole share a part is judged with nothing
    /// booked ([`Lines::fits`]), and the document pays none of it.
    pub(crate) fn keeps(&self) -> bool {
        self.enforce || self.share < 1.0
    }
}

impl Lines {
    /// What the admission's document says of the requests it holds.
    pub(crate) const fn hold(&self) -> &Hold {
        &self.hold
    }

    /// Whether a request of a held band passes with no word of the file
    /// of tickets: no line is crossed, and no ticket waits.
    pub(crate) fn open(&self) -> bool {
        self.latch.load(Relaxed) == 0
    }

    /// Says whether a ticket of the admission waits for the model: the
    /// word a request of a held band reads first ([`Self::open`]).
    pub(crate) fn waits(&self, any: bool) {
        if any {
            self.latch.fetch_or(WAITS, Relaxed);
        } else {
            self.latch.fetch_and(!WAITS, Relaxed);
        }
    }

    /// Whether a pool the lines read holds no worker at all: its lists
    /// stand empty, or the last one that stood did. A pool whose workers
    /// stand and are not counted, their reports stale, is staffed. So is
    /// a pool between two lists of its host, by the count its last list
    /// left ([`Self::unlisted`]).
    pub(crate) fn unstaffed(&self) -> bool {
        self.unstaffed_on(u8::MAX)
    }

    /// [`Self::unstaffed`] of the pools of `road` alone, a request's own.
    /// A request passes at a pool with no worker since its decision sheds
    /// it there, and a pool off its road sheds it nowhere. A request with
    /// no item needs no encoder: the encoders' pool is of the road of a
    /// request with an item alone ([`ENCODERS`]). So under a model with no
    /// encoder a line of the encoders stands crossed for a request with no
    /// item, and passes one with an item to the decision that sheds it.
    pub(crate) fn unstaffed_on(&self, road: u8) -> bool {
        let pools = self.rules.iter().map(|rule| rule.pool);
        pools.into_iter().any(|pool| {
            let members = self.members.get(pool);
            road & (1 << pool) != 0
                && members.is_some_and(|members| members.load(Relaxed) & !UNLISTED == 1)
        })
    }

    /// Whether no list of a pool the lines read stands, said once: the
    /// host dropped the list that was asked, and no request was judged
    /// over the next one yet. So it is where no request asked the lines
    /// at all: a ticket that waits across a pushed document stands on
    /// the later document's lines, which no request was judged over.
    /// Such a pool's lines count no worker, and a request alone asks a
    /// list. The word is taken at its read, and the next whole pass of
    /// the lines says it again while it holds: the file of tickets gives
    /// one ticket its turn by it, whose request has the list asked.
    pub(crate) fn unlisted(&self) -> bool {
        let mut said = false;
        for rule in self.rules.iter() {
            let Some(members) = self.members.get(rule.pool) else {
                continue;
            };
            // The word is taken by the call that reads it set.
            if members.load(Relaxed) & UNLISTED != 0 {
                said |= members.fetch_and(!UNLISTED, Relaxed) & UNLISTED != 0;
            }
        }
        said
    }

    /// The lines' number, which no other lines of the process have.
    pub(crate) const fn number(&self) -> u64 {
        self.number
    }

    /// Whether a booking weighs on a line: a line's sum names a `sent.`
    /// term, the line's own among them ([`Self::sized`]). Where none
    /// does, a part adds nothing to any line, and no count of sends ends
    /// it: the admission books none.
    pub(crate) fn prices_sends(&self) -> bool {
        let priced = |terms: &Coefficients| terms.sent_requests != 0.0 || terms.sent_tokens != 0.0;
        self.rules.iter().any(|rule| priced(&rule.terms)) || self.sized()
    }

    /// Books `part` on the lines of `pools` where no line is crossed and
    /// every line holds with it: the answer is whether it stands booked.
    /// The part is tried first, and judged with what every other request
    /// booked or tries: two requests never take the same room. A part
    /// that is tried is in no line's use ([`Self::tried`]). It holds back
    /// the other bookings, and no request and no pass reads a line as at
    /// its limit by it: a part that is taken back the next instant
    /// crosses no line. A part that holds is booked ahead of the end of
    /// its try, so a read finds it tried or booked, and never in neither.
    ///
    /// This host uses its share of a line's room at the most (`share`):
    /// what it added since the workers' reports, sent, booked or tried,
    /// stays under that share of the limit less what the reports hold. A
    /// part over a line's whole limit fits where the line stands at or
    /// under its reopen mark, and under its limit. A line
    /// found at its limit is marked crossed here, where it counts a
    /// worker: the next request then reads the latch alone. A pool that a
    /// restate left with nobody has no room either, and no request marks
    /// it: that crossing is its pass's word, and its first counted worker
    /// ends it.
    ///
    /// The caller says by the part's type whether these lines read the
    /// tokens left to prefill ([`Booked`]). A part of such lines moves
    /// them through the same stations, each behind its whole tokens
    /// ([`move_left`]). A part of any other lines runs what it ran.
    pub(crate) fn book(&self, part: impl Booked, pools: u8) -> bool {
        let whole = part.whole();
        of_pools(&self.tried, pools).for_each(|sums| sums.add(whole));
        move_left(part, &self.left.tried, 1);
        let holds = self.latch.load(Relaxed) & CROSSED == 0 && self.holds_booked(part, pools, true);
        if holds {
            of_pools(&self.booked, pools).for_each(|sums| sums.add(whole));
            move_left(part, &self.left.booked, 1);
        }
        of_pools(&self.tried, pools).for_each(|sums| sums.end(whole));
        move_left(part, &self.left.tried, -1);
        holds
    }

    /// Whether `part` would stand booked on the lines of `pools`, by
    /// [`Self::book`]'s own rule, with nothing tried and nothing booked:
    /// the judgment of an admission that keeps no booking
    /// ([`Hold::keeps`]). It writes no sum, so requests that arrive
    /// together are each judged against the same room. A line found at
    /// its limit is marked crossed, as a booking marks it.
    ///
    /// No part is ever tried or booked on such an admission's lines, so
    /// the sums of both are not read. In line at the step, whose caller
    /// settles which admission it serves: a road that keeps a booking
    /// holds none of it.
    #[inline(always)]
    pub(crate) fn fits(&self, part: impl Booked, pools: u8) -> bool {
        self.latch.load(Relaxed) & CROSSED == 0 && self.holds_booked(part, pools, false)
    }

    /// Books `part` on the lines of `pools` again, with no test of room:
    /// the part of a request that passed once, which a word took off the
    /// lines and its pair's state puts back ([`Admitted::books_again`]).
    pub(crate) fn book_again(&self, part: Part, pools: u8) {
        of_pools(&self.booked, pools).for_each(|sums| sums.add(part));
        self.end_left(part, pools, -1);
    }

    /// Ends a booking of `part` on the lines of `pools`.
    pub(crate) fn unbook(&self, part: Part, pools: u8) {
        of_pools(&self.booked, pools).for_each(|sums| sums.end(part));
        self.end_left(part, pools, 1);
    }

    /// Takes the tokens left to prefill of `part` out of the booked ones,
    /// `sign` times, where the lines read them and the part stood booked
    /// on the first pool: a booking's end, and with a sign under zero its
    /// second start. They are the tokens its booking put there, by the
    /// one rule of such a part ([`Left`]): what a booking moves in, its
    /// end moves out. Lines that read none move nothing, whatever the
    /// part states.
    fn end_left(&self, part: Part, pools: u8, sign: i64) {
        if self.sized() && pools & FIRST != 0 {
            let left = sign * i64::from(Left(part).whole().uncached);
            self.left.booked.fetch_sub(left, Release);
        }
    }

    /// What the requests that try to book add to a line, the one that
    /// asks among them ([`Self::book`]). No line's use counts it
    /// ([`Self::added`]).
    fn tried(&self, rule: &LineRule) -> f64 {
        let tried = &self.tried[rule.pool];
        let (requests, tokens) = (tried.requests.load(Acquire), tried.tokens.load(Acquire));
        requests as f64 * rule.terms.sent_requests + tokens as f64 * rule.terms.sent_tokens
    }

    /// The sends counted to a line's pool since its workers' restates:
    /// all that this host added to a line no part is booked on
    /// ([`Self::added`], less the booked parts).
    fn sent(&self, rule: &LineRule) -> f64 {
        let since = &self.since[rule.pool];
        let (requests, tokens) = (since.requests.load(Acquire), since.tokens.load(Acquire));
        requests as f64 * rule.terms.sent_requests + tokens as f64 * rule.terms.sent_tokens
    }

    /// Whether every line holds with `part` booked on the lines of
    /// `pools`. `own` says whether the part stands among the tried ones,
    /// as [`Self::book`] puts it there. Where it does not
    /// ([`Self::fits`]), the part is counted beside what the line holds,
    /// and no tried or booked part is read: the lines hold none. In line
    /// at its two callers, each with its own word settled: one rule in
    /// the source, and the booking's road reads no word of the other.
    #[inline(always)]
    fn holds_booked(&self, part: impl Booked, pools: u8, own: bool) -> bool {
        let mut holds = true;
        for (rule, sums) in self.rules.iter().zip(&self.sums) {
            // A line of a pool the request books nothing on reads no part.
            let asked = if pools & (1 << rule.pool) == 0 {
                0.0
            } else {
                rule.asked(part.whole())
            };
            // The stations in the order a part passes them: tried, then
            // booked and sent ([`Self::added`]), then what the workers
            // held and the limit as one restate left the two
            // ([`Self::used`]). A part moves on by an add to the next
            // station ahead of its end at the one it leaves.
            let (tried, added) = if own {
                (self.tried(rule), self.added(rule))
            } else {
                (0.0, self.sent(rule))
            };
            // The line's own term beside the three, where the part's
            // lines read the tokens left to prefill.
            let (asked, tried, added) = if part.sized() {
                let left = self.left_of(rule, part.whole(), pools, own);
                (asked + left[0], tried + left[1], added + left[2])
            } else {
                (asked, tried, added)
            };
            let (held, limit) = sums.whole();
            // The line's use, as the judge reads it: no tried part.
            let used = held + added;
            let full = used >= limit;
            // The mark is a counted line's: its limit is above zero. A mark
            // stored behind an empty line's first worker would hold that
            // line to its reopen mark: an empty pool's crossing is its
            // pass's.
            if full && limit > 0.0 && !sums.crossed.swap(true, Relaxed) {
                // The close releases the mark: a pass whose open writes
                // over this close reads the flag set behind it.
                self.latch.fetch_or(CROSSED, Release);
            }
            holds &= !full
                && if asked > limit {
                    // The parts that the other requests try.
                    let others = if own {
                        used + tried - asked
                    } else {
                        used + tried
                    };
                    others <= rule.reopen * limit
                } else {
                    let with = if own {
                        added + tried
                    } else {
                        added + tried + asked
                    };
                    with <= self.hold.share * (limit - held)
                };
        }
        holds
    }

    /// What the line's own term adds to a judgment's three numbers on
    /// `rule` ([`Self::holds_booked`]): to what the part asks, to what
    /// the requests that try to book add, and to what this host added.
    /// Each is the tokens left to prefill at the station of its whole
    /// tokens, by the term's coefficient: the booked ones are read ahead
    /// of the sent, as [`Self::added`] reads its own.
    fn left_of(&self, rule: &LineRule, part: Part, pools: u8, own: bool) -> [f64; 3] {
        let by = |left: i64| left as f64 * rule.uncached;
        let asked = if pools & (1 << rule.pool) == 0 {
            0
        } else {
            i64::from(part.uncached)
        };
        let (tried, booked) = if own {
            let (tried, booked) = (&self.left.tried, &self.left.booked);
            (tried.load(Acquire), booked.load(Acquire))
        } else {
            (0, 0)
        };
        let sent = self.left.since.load(Acquire);
        [by(asked), by(tried), by(booked + sent)]
    }
}

/// A part as the lines book and judge it ([`Lines::book`],
/// [`Lines::fits`]): its numbers, and the word of its lines that says
/// whether they read the tokens left to prefill ([`Lines::sized`]). The
/// word is the part's type, which its caller states in its source: a part
/// as it stands is of lines that read none, and [`Left`] is of lines that
/// read them. So the booking of a part of the first kind holds no
/// instruction of the second.
pub(crate) trait Booked: Copy {
    /// The part's numbers.
    fn whole(self) -> Part;

    /// Whether the part's lines read the tokens left to prefill.
    fn sized(self) -> bool;
}

impl Booked for Part {
    #[inline(always)]
    fn whole(self) -> Part {
        self
    }

    #[inline(always)]
    fn sized(self) -> bool {
        false
    }
}

/// A part of lines that read the tokens left to prefill
/// ([`Lines::sized`]): the third sum moves with it, and each line is
/// judged with that sum, whatever the part states of it.
///
/// A part that states none of those tokens beside its prompt's was sized
/// by lines of another term: a ticket's, kept across a pushed document.
/// It counts at its whole prompt here, as a request with no estimate
/// does. No part that such lines sized states so, since the floor of
/// their count is above zero ([`Lines::left`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Left(pub(crate) Part);

impl Booked for Left {
    #[inline(always)]
    fn whole(self) -> Part {
        let Part { tokens, uncached } = self.0;
        let uncached = if uncached == 0 { tokens } else { uncached };
        Part { tokens, uncached }
    }

    #[inline(always)]
    fn sized(self) -> bool {
        true
    }
}

/// Moves the tokens left to prefill of `part` into the station `at`, or
/// out of it under a sign below zero, where the part's lines read them
/// ([`Booked::sized`]): one word of the part's type, so the booking of a
/// part of any other lines holds no instruction of it.
#[inline(always)]
fn move_left(part: impl Booked, at: &AtomicI64, sign: i64) {
    if part.sized() {
        at.fetch_add(sign * i64::from(part.whole().uncached), Release);
    }
}

/// The pools a part books on: a single request's one, and a pair's two.
/// They are the pools ahead of the encoders' ([`Lines::ENCODERS`]), which
/// is the last: no part books on it ([`ENCODERS`]).
const BOOKED_POOLS: usize = Lines::ENCODERS;
// A pool behind the encoders' would be one that no booking walks.
const _: () = assert!(BOOKED_POOLS + 1 == POOLS);

/// The sums of `sums` that the pools of `pools` name, among the pools a
/// part books on. A walk of every pool cost a pair that books its part 16
/// instructions, counted with Callgrind: the encoders' sums were passed
/// three times a booking, and no part is ever theirs.
fn of_pools(sums: &[Sums; POOLS], pools: u8) -> impl Iterator<Item = &Sums> {
    let named = move |(pool, _): &(usize, &Sums)| pools & (1 << pool) != 0;
    let booked = &sums[..BOOKED_POOLS];
    booked
        .iter()
        .enumerate()
        .filter(named)
        .map(|(_, sums)| sums)
}

/// How many locks the bookings stand under: a request takes the one of
/// its key.
const SHARDS: usize = 16;

/// One part that stands booked: the lines it is booked on, the pools
/// that still book it, whether its decodes' part books on to the
/// decode's send ([`Admitted::books_to_send`]), and whether a decode call
/// issued the side ([`Admitted::asked_by_call`]).
#[derive(Debug)]
struct Booking {
    lines: Arc<Lines>,
    part: Part,
    pools: u8,
    to_send: bool,
    /// A decode call issued the pair's decode, and no other word of the
    /// pair came since but a release of that side alone. The record then
    /// stands with no pool left too: a call that takes no decode books
    /// the part again from it ([`Admitted::books_again`]).
    asked: bool,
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

/// The parts that stand booked under one engine, by the key of each one's
/// request.
#[derive(Debug, Default)]
pub(super) struct Bookings([Mutex<FxHashMap<Key, Booking>>; SHARDS]);

impl Bookings {
    fn of(&self, key: Key) -> &Mutex<FxHashMap<Key, Booking>> {
        // A seed's low bits are drawn, and a lease's number counts up.
        let (Key::Seed(number) | Key::Lease(number)) = key;
        let at = usize::try_from(number % SHARDS as u64).unwrap_or(0);
        &self.0[at % SHARDS]
    }
}

impl Admitted {
    /// Whether an admission of the document keeps a booking
    /// ([`Hold::keeps`]): such a document takes the release of a lease,
    /// which ends a booking.
    pub(crate) fn holds(&self) -> bool {
        self.held_bands().is_some()
    }

    /// Whether an admission of the document holds requests
    /// ([`Hold::enforce`]).
    #[cfg(feature = "follower")]
    pub(crate) fn enforces(&self) -> bool {
        self.admissions.iter().any(|of| of.hold.enforce)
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

    /// Keeps the booking of `part` on `lines`' pools `pools` under `key`,
    /// so that the words of its request's lease end it
    /// ([`Self::unbook`]). The answer is whether it is kept: no, where a
    /// booking stands under the key already, as under a host that states
    /// one seed for two requests. Its caller ends a booking that is not
    /// kept at once.
    pub(crate) fn record(&self, key: Key, lines: &Arc<Lines>, part: Part, pools: u8) -> bool {
        match self.bookings.of(key).lock().entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(free) => {
                free.insert(Booking {
                    lines: Arc::clone(lines),
                    part,
                    pools,
                    to_send: false,
                    asked: false,
                });
                true
            }
        }
    }

    /// The decodes' part of the booking under `key` books on to its
    /// decode's send: the side was issued, with its prefill or by a
    /// decode call, and no count of sends took it there, since its
    /// sessions rule keeps it from the profile. The admissions' own count
    /// takes it at its send, which ends the part ([`Self::unbook`]), as
    /// its release does. Its prefill's end leaves it ([`Self::left`]).
    pub(crate) fn books_to_send(&self, key: Key) {
        if let Some(booking) = self.bookings.of(key).lock().get_mut(&key) {
            booking.to_send = true;
        }
    }

    /// Ends the booking under `key` on those of `pools` it still books:
    /// its part leaves their lines. A pool ends once, whatever word says
    /// it again, and a key that keeps no booking ends nothing: a lease of
    /// an earlier document's engine, or a request that booked none.
    pub(crate) fn unbook(&self, key: Key, pools: u8) {
        self.end(key, pools, false);
    }

    /// [`Self::unbook`], by a word that is the release of the decode alone
    /// where `released`. Behind a decode call such a release may be the
    /// call's own, of a side it issued and could send to nobody: the
    /// record of a pair that a call asked stays then, off the lines, for
    /// the part to stand again ([`Self::books_again`]). Every other word
    /// ends that wait, and a record with no pool left goes with it. The
    /// prefill's last word always comes, so no record outlives its pair.
    fn end(&self, key: Key, pools: u8, released: bool) {
        let mut kept = self.bookings.of(key).lock();
        let Some(booking) = kept.get_mut(&key) else {
            return;
        };
        booking.lines.unbook(booking.part, booking.pools & pools);
        booking.pools &= !pools;
        booking.asked &= released;
        if booking.pools == 0 && !booking.asked {
            kept.remove(&key);
        }
    }

    /// Moves the booking kept under the seed `seed` to the number `lease`
    /// of its request's lease. A controller keeps a request's booking
    /// under its seed at the decision ([`Self::record`]). From the filing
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
        let Some(booking) = self.bookings.of(from).lock().remove(&from) else {
            return;
        };
        match self.bookings.of(to).lock().entry(to) {
            Entry::Occupied(_) => booking.lines.unbook(booking.part, booking.pools),
            Entry::Vacant(free) => {
                free.insert(booking);
            }
        }
    }

    /// A decode call issued the decode of the pair booked under `key`. A
    /// count of sends took the side at that issue where its stages hear
    /// of it: its part leaves the decodes' lines. A side `kept` from the
    /// profile books on to its send ([`Self::books_to_send`]). Either way
    /// the record stays until the pair's next word: the call may take no
    /// decode, and the part then stands again ([`Self::books_again`]).
    /// One lock, the one this word took before it kept the record.
    pub(crate) fn asked_by_call(&self, key: Key, kept: bool) {
        let mut records = self.bookings.of(key).lock();
        let Some(booking) = records.get_mut(&key) else {
            return;
        };
        if kept {
            booking.to_send = true;
        } else {
            booking.lines.unbook(booking.part, booking.pools & DECODES);
            booking.pools &= !DECODES;
        }
        booking.asked = true;
    }

    /// Behind a decode call that took no decode: the pair stands as it
    /// stood before the call, its decode chosen again, and its part
    /// stands on the decodes' lines again. It is booked with no test of
    /// room: the request passed once, and no line holds it a second time.
    /// A decode that stands chosen leaves with its prefill, so the mark of
    /// a side that goes at its own instant is cleared. A pair that no call
    /// asked, or that keeps no record under this engine, books nothing.
    pub(crate) fn books_again(&self, key: Key) {
        let mut kept = self.bookings.of(key).lock();
        let Some(booking) = kept.get_mut(&key) else {
            return;
        };
        if !booking.asked {
            return;
        }
        booking.asked = false;
        booking.to_send = false;
        if booking.pools & DECODES == 0 {
            booking.lines.book_again(booking.part, DECODES);
            booking.pools |= DECODES;
        }
    }

    /// Ends, on the pools `pools`, the booking of the request `held`
    /// lends, where its pick bears the word of one
    /// ([`lease_events::booked`]): a side of the request was given up, or
    /// left with its prefill. Out of line and cold: a release reads the
    /// held decision here alone.
    #[cold]
    #[inline(never)]
    pub(crate) fn ended(&self, held: &HeldDecision<'_>, pools: u8) {
        if let Some(key) = lease_events::booked(held.decision, held.lease) {
            // A release that ends the prefill is the pair's last word.
            self.end(key, pools, pools & FIRST == 0);
        }
    }

    /// Ends the decodes' part of the booking of the request `held` lends
    /// at its prefill's end, or at the release of a prefill that never
    /// went: a decode that never went leaves with its prefill. A part
    /// that books on to its decode's send stays
    /// ([`Self::books_to_send`]): that decode goes at its own later
    /// instant, and the lines read it until then. Out of line and cold,
    /// as [`Self::ended`] is.
    #[cold]
    #[inline(never)]
    pub(crate) fn left(&self, held: &HeldDecision<'_>) {
        let Some(key) = lease_events::booked(held.decision, held.lease) else {
            return;
        };
        // The record's one lock holds the read of a part that stays and
        // the end of one that leaves. The prefill's end is no release of
        // the decode: a call's wait ends here.
        let mut kept = self.bookings.of(key).lock();
        let Some(booking) = kept.get_mut(&key) else {
            return;
        };
        booking.asked = false;
        if booking.to_send && booking.pools & DECODES != 0 {
            return;
        }
        booking.lines.unbook(booking.part, booking.pools & DECODES);
        booking.pools &= !DECODES;
        if booking.pools == 0 {
            kept.remove(&key);
        }
    }

    /// The lines of the admission named `name` for `model`, where the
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
    ) -> Option<Arc<Lines>> {
        let (admission, ..) = engine.admission_for(model, phase)?;
        let of = self.admissions.get(admission)?;
        if *of.name != *name || !of.hold.enforce {
            return None;
        }
        self.lines(admission, model)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/booked/tests.rs"]
pub(crate) mod tests;
