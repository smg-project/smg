//! Each worker has a crossing and a reopen mark per limit and priority level.
//! Placement reads all limits. The queue counts only limits that read sends.
//! A pool has room while more workers have room than there are turns out.
//! The use ratio sums workers only at scrape time.
//!
//! A report, a change of membership or an upkeep pass restates a worker.
//! Between passes, picks add to the worker's tally. A dispatch transfers
//! its booking to the sent count, adjusting the size if necessary. An
//! unsent release removes the booking. Sent work stays until the next
//! restate reads the dispatch credit, net of the ends it tracks.
//!
//! A worker publishes all its marks in one word. Only the transitions
//! actually written move the signed free counts. Each publication of the
//! latch advances its revision so a concurrent close invalidates an older
//! attempt to reopen it, even when the level was closed already.
//!
//! Ordinary arrivals read the latch without reserving turns. Only a
//! waiting ticket takes a turn. It gives it back at the pick or on
//! cancellation. The profile still chooses the worker. Before the first
//! count, automatic shares have one pass across the gateway.
//!
//! A send writes dispatch credit before reading the table of members.
//! A join publishes the table before reading credit. A send concurrent
//! with a restate can appear on both sides until the next restate.
//! A booking that outlives its original member credits the current ones.
//!
//! **What stands as a bound.** None loses a count for good, and each
//! names what ends it.
//!
//! - *A pick that lands on a worker over its mark.* A turn counts a
//!   worker with room and names none. The profile may pick a worker that
//!   stands over its mark: that worker's load rises by the part. The
//!   worker's next restates end it.
//! - *The three words of one restate* are read one by one. A pick or a
//!   send may read them of two restates, and mark its worker by a load
//!   that no restate stated. The worker's next restate writes the word
//!   whole.
//! - *A close that stands over counts which opened.* A turn's close may
//!   land behind the pass that opened its level. A request that reads it
//!   goes to the file of tickets, which judges it by the counts under its
//!   lock. The next pass opens the level.
//! - *A list asked behind its successor*, where an address registered
//!   again. The entry takes that list's object, the one that left. Where
//!   that object is not ready, no load limit counts the address while
//!   the list stands. The pass behind its fall gives the entry the standing
//!   object. Where that pass is the upkeep's it reads no report, and the
//!   worker is counted from the next snapshot.
//! - *A list that falls between a pass's two reads of it* keeps its
//!   members for that pass. The next whole pass lets them go.
//! - *An end ahead of a report* is forgotten at the count's first
//!   release through that report. A send the release leaves in the row,
//!   one dated behind the report's sample or inside the count's report
//!   delay, counts again from there until a later report states it: the
//!   use reads high. So does a send whose worker's report was sampled
//!   between its lease's issue and its dispatch: its end takes nothing.
//!   Where no report follows, both stand to the worker's next membership
//!   change.
//! - *A send that a row's far bound let go* counts on across a report
//!   that falls short of the newest such send, ended or not, until a
//!   report reaches that send: the use reads high.
//! - *A send decided ahead of a membership change that names its worker
//!   and sent behind the change's removal of its rows*, as across a
//!   leave and a return or a resize, is counted on the row that stands
//!   again, and its end takes nothing there: the use reads one part
//!   high, to the worker's next report or its next membership change.
//! - *A push whose count reads its sends as ended.* Four pushes lay a load
//!   limit's count so. One that turns the first load limit on, and one that
//!   states a load limit again behind a document with none: no end reached
//!   the count meanwhile, and which of its sends ended is known to nobody.
//!   One that lifts the time limit of a load limit's count: a count under a
//!   time limit took no end. One that states a load limit anew beside load
//!   limits that stood, under a report delay that no standing count is read
//!   under: that load limit read no count ahead of the push. Each of the
//!   last two lays the count so only where the push leaves no whole count
//!   under no time limit behind: a load limit's count goes on with one that
//!   is left ([`Engine::keep_from`]). In those two the count's rows are a
//!   copy that no count tells on: a word told to the engine that stood
//!   behind the copy's read reaches none of them. A load limit's count of
//!   whole sends stands under its time limit and its report delay alone:
//!   the least a send to a holder counts is a setting of a profile's own
//!   count, and of the count that a load limit's own term reads
//!   ([`LoadLimitRule::left`]). A push that turns it moves no count of
//!   whole sends. The term's count credits a remainder, so no count that is
//!   left takes it on: under no time limit, a push that leaves no standing
//!   count under its settings lays it so too. The count reads each
//!   send as ended, and takes the ends of the next document's leases and
//!   of the sends said under it with no lease, and of no other
//!   ([`DispatchCredit::ends_from`]). A send under a lease that was decided
//!   ahead of the push and sent behind it joins the ended sends at its
//!   dispatch. A send that no lease states is recorded whole, whichever
//!   document decided it. Said behind the push, it counts from its send to
//!   its request's end, as a send decided behind the push does: its
//!   placement tells that end while the document that counted it stands
//!   ([`Engine::sent_ended`]). So a load
//!   limit starts empty at such a push and reads the sends decided from it
//!   on: the use reads low by each earlier send, until that send ends or a
//!   release through its worker's next report. Under `enforce` such a load
//!   limit may pass up to its ceiling beside the earlier sends until then.
//!   The other read, each send the count holds until a report states it,
//!   would keep a send whose end the count never takes: one that ended
//!   ahead of the load limit, or whose end a copy missed. Under a worker
//!   that reports nothing that send would stand until the worker leaves,
//!   and a load limit of sends alone would hold its requests by it. The low
//!   read ends with the last earlier send. A release through a report
//!   starts the row's ended sends anew: it runs where the report is sampled
//!   at least the count's report delay behind the oldest send the row
//!   holds. An earlier send that it leaves in the row counts again from
//!   there, past its own end, until a later report states it: the use reads
//!   high. Under a worker with no report nothing starts anew. A count under
//!   a time limit takes no end and reads none of its sends as ended: its
//!   load limit starts with the sends it holds. Where the term's count is a
//!   copy there, each send stands at the size the copied count gave it:
//!   whole, where that count counts whole.
//! - *A push that changes the report delay of a load limit's count alone*,
//!   where both documents state a load limit and the count stands under no
//!   time limit: the count goes on ([`Engine::keep_from`]), and the
//!   load limit reads each earlier send until its end, by the next delay.
//!   It goes on too where a profile that no load limit reads keeps the
//!   settings before: that profile is built anew over a count of its
//!   own, which takes a copy. A load limit that a later push states on that
//!   copy reads its earlier sends as ended, as a load limit reads any copy.
//!   A raised delay reads low by the sends that a read under the delay
//!   before let go: those made between a report's sample less the next
//!   delay and that sample less the delay before. The count let them
//!   go ahead of the push, and a decision still running under the
//!   document before lets go by its own delay once more. The end of
//!   such a send takes nothing, and a report sampled the difference
//!   later states it. A lowered delay opens nothing.
//! - *A push that changes the report delay of one of two load limits on a
//!   count*, or of both to two delays, under no time limit. The
//!   standing count stays with the load limit whose settings stand, or goes
//!   on with the first of the two: two counts of a document share no
//!   rows under two delays. The other load limit's count takes a copy of
//!   that count with its ended sends, and the count hands it each word
//!   that the standing engine tells it from the copy's read on
//!   ([`DispatchCredit::copy_told`]). A row is read and marked under
//!   one hold of its locks: a word is in the copy or is handed on, and
//!   never both. So the load limit reads each earlier send until its end, by
//!   the next delay, and a raised delay reads low as above. A pick
//!   that a sessions rule keeps from its profile stands outside: the
//!   admissions' own count takes a copy under a changed delay, and no
//!   word is handed on to it. A count hands a word to each count that
//!   descends from it itself: a copy that fell between takes nothing
//!   with it. Each count reckons a word by its own cutoff. An entry of
//!   a document with no load limit names no teller and hands nothing on: its
//!   send would be born ended in the copy, which reads the same
//!   without it.
//! - *A word that races the store of a push.* A thread may enter under
//!   the document that stood until the push's document and its number
//!   both stand, and an entry that read that document speaks to its
//!   engine to the entry's end. A count that goes on with a standing
//!   count is that count itself ([`Engine::keep_from`]): a word told
//!   to either engine reaches the one set of rows, and a send's end
//!   finds the row that counted it.
//!   Under a load limit the push has a count that starts taking ends read
//!   its sends as ended once more as its last step, ahead of the store
//!   that puts its document in force ([`Engine::succeed_again`]). A
//!   send told to the engine that stood behind that step counts on:
//!   one part high, to its worker's next report or its next
//!   membership change. A copy that is told on takes such a word from
//!   the count it was read of. Any other copy's load limits read nothing of
//!   it.
//!   The admissions' own counts take over at that step too
//!   ([`Admitted::succeed_untold`]). One under the settings the push
//!   keeps reads and writes the standing own count's entries from the
//!   push's first step on: a pick kept from its profile lands in the
//!   one set of them, whichever engine is told it, and its end finds
//!   its row. Where the push changes the count's settings, such a pick
//!   told to the engine that stood behind this step lands in that
//!   engine's count alone: the use reads low by it until its request
//!   ends, and that end takes nothing of the next count.
//! - *A send read twice.* A send that lands between a restate's take of
//!   the sends so far and its read of the worker's part stands in that
//!   part and in what the host put on the worker since. The worker's load
//!   reads one part high, to its next restate.
//! - *A send that the count lets go with no report*, by its time limit,
//!   or at its far bound under a count that takes no end, leaves the
//!   host's side at its worker's next restate and stands on neither
//!   side of the share's rule. Under a count that takes ends, a send
//!   that the far bound let go stays in the use and on the host's side
//!   until its request ends, or as the item on such a send says.
//!
//! **An admission's rate limits.** An admission that states rate limits has
//! them kept here too, apart from its load limits ([`Limited`]): one that
//! states no load limit holds no request and keeps no load limit. A request
//! is charged in the limits of its own binding's admission
//! ([`Admitted::limits_of`]). The upkeep's pass drops the counters that
//! have filled again and says what a limit has to say
//! ([`Admitted::swept`]).

use std::{
    cell::{Cell, RefCell},
    fmt, hint,
    sync::{
        atomic::{
            fence, AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, AtomicU8, AtomicUsize,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
        Arc, OnceLock, Weak,
    },
    thread,
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::{
    identity::basic::Worker,
    load::state::LoadSnapshot,
    runtime::{LoadObserverGuard, WorkerLoadObserver},
};

use super::{
    limits::{self, Limit, SLACK},
    Engine, ADMISSIONS, PUTS_OUT,
};
use crate::{
    document::spec::{RateLimitBy, LOAD_LIMIT_MAX, LOAD_LIMIT_MIN},
    engine::{
        records::{
            object_stated, stated_rank, stated_ranks, stated_report, stated_role, stated_signals,
            DecisionClock,
        },
        view::{Candidate, LoadRow, Phase, RequestFacts, Role, SignalSource, WorkerId},
    },
    load::{
        load_report::{report_samples, ReportSample},
        signals::{SignalCell, SignalCells, SignalColumn, SignalTerm},
    },
    stages::cost_terms::Coefficients,
    tracking::{
        dispatch_credit::{left, DispatchCredit, SentSettings},
        rank_credit::SendSize,
    },
};

mod bands;
pub(crate) mod booked;
pub(crate) mod edges;
pub(crate) mod put_out;
mod worker;

pub(crate) use bands::{BandEntries, BandTerms, Hold};
pub(crate) use booked::{FirstPass, DECODES, ENCODERS, FIRST};
pub(crate) use worker::Verdicts;

/// The bit of a model's latch that says no worker of some pool has room
/// ([`LoadLimits::closed`]): for a band of the highest level, which reads
/// each load limit's whole mark. A band under an entry's reserve reads the
/// bit of its own level ([`crossed_for`]).
const CROSSED: u64 = 1;
/// The bit of a model's latch that says a ticket of the admission waits
/// for the model ([`LoadLimits::waits`]): a request of a held band that reads
/// it goes to the file of tickets, and passes no ticket there. It stands
/// over the bits of the levels.
const WAITS: u64 = 1 << BandEntries::LEVELS;
/// The bit of a model's latch that says a queue of the admission's scheduler
/// reserves room, or may put a placed request out
/// ([`BandEntries::banded`]). It stands as long as the load limits do, over
/// [`WAITS`]: the latch of such an admission is never zero, so its request
/// is judged by its band behind the one word every request reads first
/// ([`LoadLimits::open`]), and an admission that states neither pays no
/// test for it there.
const BANDED: u64 = WAITS << 1;
const BEFORE_COUNT: u64 = BANDED << 1;
/// Each publication advances the high bits, even a close over an already closed level.
const REVISION: u64 = BEFORE_COUNT << 1;

/// The bit of a model's latch that says no worker of some pool has room
/// for the bands of `level` ([`BandEntries::level_of`]): each worker is
/// judged for them by the level's own mark ([`BandEntries::ceiling_of`]).
/// An admission that reserves nothing has the one level, of [`CROSSED`].
const fn crossed_for(level: usize) -> u64 {
    CROSSED << level
}

/// The bit of a pool's count of members that says no list of the pool
/// stands ([`LoadLimits::unlisted`]): its host dropped the list that was
/// asked, and no request was judged over the next one yet.
const UNLISTED: u32 = 1 << 31;

/// The bit of a member's word that says its worker stands over the mark
/// of the load limit at `rule`, among its load limits' rules, for the
/// bands of `level` ([`WorkerLoad::over`]): from the moment the worker's load
/// reaches the level's mark until it is back under the level's reopen
/// mark ([`LoadLimitRule::marks`]).
const fn over_bit(rule: usize, level: usize) -> u64 {
    1 << (rule * BandEntries::LEVELS + level)
}

/// [`over_bit`] of every load limit for the bands of the highest level:
/// shifted by a level, the bits of that level.
const OVER: u64 = {
    let (mut bits, mut rule) = (0, 0);
    while rule < put_out::RULES {
        bits |= over_bit(rule, 0);
        rule += 1;
    }
    bits
};

/// The bit of a member's word that says the load limit at `rule` does not
/// count its worker ([`WorkerLoad::over`]): the worker is not ready, or its
/// report is missing, stale or lacks a value that the load limit names
/// ([`LoadLimitRule::part`]). Such a worker has room for no band.
const fn uncounted_bit(rule: usize) -> u64 {
    1 << (put_out::RULES * BandEntries::LEVELS + rule)
}

/// Health excludes a worker from counts without changing its load verdict.
const NOT_READY: u64 = uncounted_bit(put_out::RULES);
const UNCOUNTED: u64 =
    NOT_READY | (((1 << put_out::RULES) - 1) << (put_out::RULES * BandEntries::LEVELS));
/// The engine holds no load record of the worker: the overload veto leaves
/// out the load limits that read one ([`LoadLimits::report_rules`]).
const UNREPORTED: u64 = uncounted_bit(put_out::RULES + 1);

const _: () = assert!(put_out::RULES * (BandEntries::LEVELS + 1) + 1 < 64);

/// Whether a worker whose word is `word` has room for the bands of
/// `level`: every load limit of its pool counts it, and none reads it
/// over that level's mark.
const fn has_room(word: u64, level: usize) -> bool {
    word & (UNCOUNTED | OVER << level) == 0
}

/// How many load limits the engines of this process made so far: the next
/// one's number ([`LoadLimits::number`]).
static MADE: AtomicU64 = AtomicU64::new(0);

/// The bands a count is kept by, in the contract's order. A request of any
/// other band is counted with the others of its kind.
const BANDS: [i32; 4] = [200, 100, 0, -100];

/// How many pools a model's load limits may read: a plan's one pool or a pair's
/// prefills, a pair's decodes, and the encoders of the plan `epd`
/// ([`LoadLimitRule::pool`]).
pub(crate) const POOLS: usize = 3;

/// What a request adds to a load limit's `sent.` terms: one request and its
/// prompt's tokens, stated or estimated, as a count of sends takes them.
/// A part is one request's, so it states no count of requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Part {
    pub(crate) tokens: u32,
    /// The tokens left to prefill, as load limits that read them book the part
    /// ([`LoadLimits::sized`]): the request's estimate of them. Zero in a part
    /// of any other load limits.
    pub(crate) uncached: u32,
}

impl Part {
    /// The part of the request `facts` state.
    pub(crate) const fn of(facts: &RequestFacts<'_>) -> Self {
        Self {
            tokens: facts.prompt_size(),
            uncached: 0,
        }
    }
}

/// Requests, their tokens, and the tokens of them left to prefill, as one
/// member counts them ([`Since`]). Each write and each read is
/// sequentially consistent: a pick and a send add and then read what the
/// member's last restate stated, and a restate states and then reads the
/// tally, so one of the two reads the other's write.
#[derive(Debug, Default)]
struct Tally {
    requests: AtomicI64,
    tokens: AtomicI64,
    left: AtomicI64,
}

/// `percent` (1 to 100) of `value`; at 100 the value as written. A result
/// that is a whole number a double can hold comes out exactly: the product
/// goes first under two to the 53rd, and past it the division by the
/// percent's lowest terms does. Any other result is within two steps.
pub(crate) fn percent_of(value: f64, percent: u8) -> f64 {
    // Two to the 53rd: every whole number under it is a double.
    const EXACT: f64 = 9_007_199_254_740_992.0;
    if percent == 100 {
        return value;
    }
    let product = value * f64::from(percent);
    if product < EXACT {
        return product / 100.0;
    }
    // The largest number that divides both 100 and the percent.
    let (mut shared, mut rest) = (100, percent);
    while rest != 0 {
        (shared, rest) = (rest, shared % rest);
    }
    value / f64::from(100 / shared) * f64::from(percent / shared)
}

/// As far under 1 as [`SLACK`] stands over it. A use within one part in two
/// to the 40th of a bound is at it, in each of the three tests of a bound,
/// which every compare of a use with a ceiling, a level or a mark is. No
/// test subtracts: what lowers the use stands `beside` the bound and takes
/// no slack, since a slack of it would grow with its size.
const UNDER_SLACK: f64 = 2.0 - SLACK;

/// Whether `total` is at or under `bound`, with `beside` on the bound's
/// side: a request's fit, and a use that has fallen to the reopen mark.
pub(crate) fn fits(total: f64, bound: f64, beside: f64) -> bool {
    total <= bound * SLACK + beside
}

/// Whether `used` is at or over `bound`, with `beside` on the bound's
/// side: the crossing of a ceiling or of a level.
pub(crate) fn reaches(used: f64, bound: f64, beside: f64) -> bool {
    used >= bound * UNDER_SLACK + beside
}

/// Whether `used` is under `bound` and not at it, with `beside` on the
/// bound's side: a worker that stands under its limit again.
pub(crate) fn under(used: f64, bound: f64, beside: f64) -> bool {
    used < bound * UNDER_SLACK + beside
}

/// What each worker states of its own limit, where a load limit's `limit`
/// is no number.
#[derive(Clone, Debug)]
pub(crate) enum OwnLimit {
    /// The value of a signal the document declares, as the worker's report
    /// states it. A worker with no fresh value is not counted.
    Signal(SignalColumn),
    /// The worker's running window, the most requests it runs at once
    /// (`load.max_running`), by [`running_window`]. A worker that states
    /// none is counted, and no ceiling binds it.
    RunningWindow,
}

/// A worker's running window: what its report no older than
/// `max_age_micros` states (a zero states none), else its labels'
/// (`WorkerMetadata::running_window`), which have no age; `None` where
/// neither states one. Not `Worker::max_running_requests`: it keeps the
/// window of a report of any age. Out of line: only a load limit of the window asks it.
#[inline(never)]
fn running_window(
    worker: &dyn Worker,
    report: Option<&(LoadRow, u64)>,
    now_micros: u64,
    max_age_micros: u64,
) -> Option<u32> {
    let fresh = report.filter(|(_, sampled_at_micros)| {
        now_micros.saturating_sub(*sampled_at_micros) <= max_age_micros
    });
    let reported = fresh.map(|(row, _)| row.max_running);
    let reported = reported.filter(|&window| window != 0);
    reported.or_else(|| worker.metadata().running_window.map(u32::from))
}

/// One load limit as its document writes it.
#[derive(Debug)]
pub(crate) struct LoadLimitRule {
    /// The role the spec writes the load limit under, and its index in that
    /// role's list: the load limit's labels.
    pub(crate) role: &'static str,
    pub(crate) index: usize,
    /// The pool the load limit reads: `0` the plan's one pool or a pair's
    /// prefills, `1` a pair's decodes, `2` the encoders of the plan `epd`
    /// ([`LoadLimits::ENCODERS`]). A load limit of the encoders only gates:
    /// no count takes an encoder's send, so its sum names no `sent.` term,
    /// no request books on it, and it reads what its workers report.
    pub(crate) pool: usize,
    /// The multipliers of the load limit's metrics, kept as `has-room`
    /// keeps its coefficients.
    pub(crate) terms: Coefficients,
    /// Whether a term reads a load report. Such a load limit counts a worker
    /// under a fresh report alone.
    pub(crate) loads: bool,
    /// One worker's ceiling under a limit that is a number: the limit at
    /// the percent that the headroom leaves of it ([`Self::rest`]).
    pub(crate) bound: f64,
    /// The percent of a limit that the headroom leaves: 100 less the
    /// headroom.
    pub(crate) rest: u8,
    /// The percent of a ceiling at which a crossed load limit clears.
    pub(crate) reopen: u8,
    /// The side's count of sends, where a term reads it.
    pub(crate) sent: Option<Arc<DispatchCredit>>,
    /// The admission's own count of the side's sends that count does not
    /// take: those of picks a sessions rule keeps from the profile
    /// (a rule's `rule_placed: untold`). It stands under the same two
    /// settings wherever a term reads the sends, whatever the document's
    /// bindings say of such a rule. The load limit reads the two as one sum.
    pub(crate) untold: Option<Arc<DispatchCredit>>,
    /// The coefficient of the load limit's own term, the tokens of the side's
    /// sends that are left to prefill (`sent.uncached_tokens`), and zero
    /// where the load limit names none.
    pub(crate) uncached: f64,
    /// The side's count of sends that credits a send's remainder, where
    /// the load limit names its own term: a send stands there at the tokens
    /// left to prefill, never under the count's floor. It is no profile's
    /// count: a send of text stands there by its text's bytes over four
    /// less the tokens held, and a profile's own count leaves such a send
    /// whole. The admission's own count beside it counts whole
    /// ([`Self::untold`]): no profile's stage named what such a send's
    /// worker holds.
    pub(crate) left: Option<Arc<DispatchCredit>>,
    /// The signals the sum names, each with its coefficient, in the order
    /// of their names, as the rule of `has-room` holds them: the sum adds
    /// them in that order. Such a load limit counts a worker under a fresh
    /// value of each alone.
    pub(crate) signals: Box<[SignalTerm]>,
    /// What each worker states of its own limit, where the load limit's
    /// `limit` names such a value and no number. A worker's ceiling is then
    /// its own value at the percent that the headroom leaves
    /// ([`Self::rest`]), worked at each read.
    pub(crate) capacity: Option<OwnLimit>,
}

impl LoadLimitRule {
    const ENCODERS: usize = 2;

    /// The pool a load limit of the side `side` reads ([`Self::pool`]): a
    /// pair's decodes, the encoders of the plan `epd`, and for every other
    /// side the plan's one pool or a pair's prefills.
    pub(crate) fn pool_of(side: &str) -> usize {
        match side {
            "decode" => 1,
            "encode" => Self::ENCODERS,
            _ => 0,
        }
    }

    /// What the load limit holds of one worker and what that worker can hold,
    /// or `None` where the load limit does not count it: its report is missing,
    /// lacks a named value or is older than `max_age_micros` at
    /// `now_micros`. `ranks` are the worker's, each a row of the count of
    /// sends: every send to the worker is counted, whichever rank took it.
    /// `cells` are the worker's named values, as its report states them:
    /// a load limit that names a signal reads them ([`Self::by_own`]).
    /// `worker` is read by a load limit of the running window alone.
    ///
    /// Each of the two counts, the side's and the admissions' own, is
    /// read where it takes ends as each rank's sends less its ended
    /// ones, the sends in flight ([`DispatchCreditPass::flying`]): the
    /// count holds an ended send until the worker's next report. So is
    /// the count that the load limit's own term reads ([`Self::left`]): an end
    /// gives back there what its send put in, the remainder. A term
    /// never reads under zero.
    ///
    /// The third value is the host's own sends in the first: what the
    /// counts of sends added over the worker's ranks, as the use has
    /// them. The share's rule keeps it on the host's side
    /// ([`LoadLimits::book`]).
    ///
    /// [`DispatchCreditPass::flying`]: crate::tracking::dispatch_credit::DispatchCreditPass::flying
    fn part(
        &self,
        id: WorkerId,
        ranks: (u16, u16),
        (worker, report): (&Arc<dyn Worker>, Option<&(LoadRow, u64)>),
        cells: &[SignalCell],
        (now_micros, max_age_micros): (u64, u64),
        before_end: Option<&put_out::Restated>,
    ) -> Option<(f64, f64, f64)> {
        let mut used = 0.0;
        if self.loads {
            let (row, sampled_at_micros) = report?;
            if now_micros.saturating_sub(*sampled_at_micros) > max_age_micros {
                return None;
            }
            used = self.terms.report_sum(row)?;
        }
        let reported = used;
        let mut sends = 0.0;
        let mut units = [0_i128; 3];
        // The side's count and the admission's own, one sum: a send is in
        // one of the two, by whether its pick's stages heard of it, and
        // its end is told to that one. The load limit's own term reads the
        // side's count that credits a remainder, and the admission's own,
        // which counts each send whole.
        let own = self.uncached != 0.0;
        let counts = [
            (&self.sent, true, false),
            (&self.left, false, true),
            (&self.untold, true, own),
        ];
        // A starting record, which no engine stated, ends no send.
        let stated = report.filter(|(row, _)| row.source != SignalSource::None);
        for (sent, whole, left) in counts {
            let Some(sent) = sent else {
                continue;
            };
            let facts = RequestFacts {
                now_micros,
                ..RequestFacts::default()
            };
            let pass = sent.pass(&facts);
            let ends = sent.takes_ends();
            let mut row = Candidate {
                id,
                load: stated.map(|(row, _)| *row),
                load_sampled_at_micros: stated.map_or(0, |(_, at)| *at),
                ..Candidate::default()
            };
            for rank in ranks.0..ranks.0.saturating_add(ranks.1) {
                row.dp_rank = rank;
                let counted = if ends {
                    pass.flying(&row)
                } else {
                    pass.counts(&row)
                };
                if whole {
                    self.terms.add_sent(&mut used, counted);
                    self.terms.add_sent(&mut sends, counted);
                    units[0] += i128::from(counted.requests);
                    units[1] += i128::from(counted.tokens);
                }
                if left {
                    units[2] += i128::from(counted.tokens);
                    let remainder = counted.tokens as f64 * self.uncached;
                    used += remainder;
                    sends += remainder;
                }
            }
        }
        let (used, bound, reported) = if !self.signals.is_empty() || self.capacity.is_some() {
            let window = || running_window(&**worker, report, now_micros, max_age_micros);
            self.by_own((used, reported), cells, now_micros, window)?
        } else {
            (used, self.bound, reported)
        };
        if let Some(before_end) = before_end {
            before_end.state(reported, units);
        }
        Some((used, bound, sends))
    }

    /// Add the signals to both the total load and the report alone. A missing
    /// or stale signal, or a nonpositive capacity, leaves the worker uncounted.
    /// A missing running window instead gives it an infinite ceiling.
    fn by_own(
        &self,
        (mut used, mut reported): (f64, f64),
        cells: &[SignalCell],
        now_micros: u64,
        window: impl FnOnce() -> Option<u32>,
    ) -> Option<(f64, f64, f64)> {
        let facts = RequestFacts {
            now_micros,
            ..RequestFacts::default()
        };
        for (signal, coefficient) in &*self.signals {
            // A load is a sum of parts that are not negative.
            let value = signal.among(cells, signal.oldest(&facts))?;
            let value = if value < 0.0 { 0.0 } else { value };
            used += value * coefficient;
            reported += value * coefficient;
        }
        let capacity = match &self.capacity {
            None => return Some((used, self.bound, reported)),
            Some(OwnLimit::Signal(signal)) => signal.among(cells, signal.oldest(&facts))?,
            Some(OwnLimit::RunningWindow) => {
                let bound = |window| percent_of(f64::from(window), self.rest);
                return Some((used, window().map_or(f64::INFINITY, bound), reported));
            }
        };
        let bound = percent_of(capacity.clamp(LOAD_LIMIT_MIN, LOAD_LIMIT_MAX), self.rest);
        (capacity > 0.0).then_some((used, bound, reported))
    }

    /// Whether the load limit counts a worker by its report alone
    /// ([`Self::part`]): its sum names a field of a load report or a
    /// signal, or its capacity is a signal's. Not the running window: the
    /// worker's registration states it too.
    fn reads_report(&self) -> bool {
        let by_signal = matches!(self.capacity, Some(OwnLimit::Signal(_)));
        self.loads || !self.signals.is_empty() || by_signal
    }

    /// The two marks of the load limit for the bands of `level`, on a
    /// worker that can hold `cap` under it ([`Self::part`]): the load at
    /// which the worker is overloaded for those bands, and the load at or
    /// under which it has room for them again. The first is the band's
    /// part of `cap` ([`BandEntries::ceiling_of`]), and the second is that
    /// mark's reopen share ([`Self::reopen`]). Every reader of a worker's
    /// marks takes them here: the worker's restate, and a send to it.
    fn marks(&self, entries: &BandEntries, level: usize, cap: f64) -> (f64, f64) {
        if cap.is_infinite() {
            return (cap, cap);
        }
        let over = entries.ceiling_of(level, cap);
        (over, percent_of(over, self.reopen))
    }

    /// Whether the load limit's sum names a `sent.` term, the tokens left
    /// to prefill among them: a request on a worker moves that worker's
    /// load under such a load limit, and under no other.
    pub(super) fn reads_sends(&self) -> bool {
        self.terms.sent_requests != 0.0
            || self.terms.sent_tokens != 0.0
            || self.terms.in_flight != 0.0
            || self.uncached != 0.0
    }

    /// What the requests that the host put on a worker add to its load
    /// under the load limit: `requests` of them with `tokens` tokens, of
    /// which `left` are left to prefill.
    #[inline(always)]
    fn added(&self, (requests, tokens, left): (i64, i64, i64)) -> f64 {
        self.weighed_units([requests as f64, tokens as f64, left as f64, requests as f64])
    }

    /// [`Self::added`] on `load` as it stands now: `load.on` for
    /// `sent.requests`, `sent.tokens`, and `sent.uncached_tokens`, and the live
    /// `worker.load() + unsent_in_flight` of the member for `sent.in_flight`
    /// ([`WorkerLoad::in_flight`]). Reads no extra word where the rule does not
    /// name `sent.in_flight`.
    #[inline(always)]
    fn added_on(&self, load: &WorkerLoad) -> f64 {
        let (requests, tokens, left) = load.on.read();
        let in_flight = if self.terms.in_flight == 0.0 {
            0.0
        } else {
            load.in_flight() as f64
        };
        self.weighed_units([requests as f64, tokens as f64, left as f64, in_flight])
    }

    /// Weighs the four restated send units (`sent.requests`, `sent.tokens`,
    /// `sent.uncached_tokens`, `sent.in_flight`) independently, for eviction
    /// lookahead ([`put_out::Restated`]).
    #[inline(always)]
    pub(super) fn weighed_units(&self, [requests, tokens, left, in_flight]: [f64; 4]) -> f64 {
        requests * self.terms.sent_requests
            + tokens * self.terms.sent_tokens
            + left * self.uncached
            + in_flight * self.terms.in_flight
    }

    /// Lowers `most`, the counts of a member's tally at which a pick or a
    /// send has its worker judged ([`Since::judged`]), to those of this
    /// load limit. `near` is what the host may put on the worker under it
    /// ([`LoadLimits::near`]), and each term that weighs a count takes an
    /// equal share of that: a count under its share adds less than the
    /// share, so the counts together add less than `near`. Under a load
    /// limit of one such term the worker is judged where `near` is
    /// reached, and under one of two from half of it on. A term of no
    /// weight, and one that lowers the load, bounds no count: a count is
    /// never under 0. A `near` past every count bounds none, and one under
    /// every count has each part judged.
    fn nears(&self, near: f64, most: &mut (i64, i64, i64)) {
        let weights = [
            self.terms.sent_requests + self.terms.in_flight,
            self.terms.sent_tokens,
            self.uncached,
        ];
        let terms = weights.iter().filter(|weight| **weight > 0.0).count() as f64;
        let lower = |most: &mut i64, weight: f64| {
            if weight > 0.0 {
                *most = (*most).min((near / (terms * weight)).ceil() as i64);
            }
        };
        let [requests, tokens, left] = weights;
        lower(&mut most.0, requests);
        lower(&mut most.1, tokens);
        lower(&mut most.2, left);
    }
}

/// What the load limits keep of one pool's workers, each judged by
/// itself: a pool is a role of the model's plan.
#[derive(Debug, Default)]
struct PoolRoom {
    /// The counted workers that have room for the bands of each level
    /// ([`has_room`]). Each write of a member's word moves the count
    /// ([`LoadLimits::moved`]): the worker's restate, and a send that
    /// brings it over a mark. Signed: where one worker's clear and its
    /// next mark cross, the mark's step may land first, and the count
    /// reads one under nothing for that instant, not a pool of workers
    /// with room.
    free: [AtomicI32; BandEntries::LEVELS],
    /// The turns out: the waiting requests whose turn came and that have
    /// no worker yet. Each counts from its ticket's turn
    /// ([`LoadLimits::book`]) until its placing call picks its worker or
    /// gives it up ([`LoadLimits::unbook`]). An arrival counts in none. A
    /// request passes while they are fewer than the workers that have
    /// room for its band.
    turns_out: AtomicU32,
    /// Only sized ticket orders consult the members. Weak links let a pool
    /// and its workers go together when their document leaves.
    sizing: Option<Box<Sizing>>,
}

/// What one load limit held of a worker at its last restate.
#[derive(Debug)]
struct Stated {
    /// The worker's load under the load limit, with nothing that the host
    /// put on the worker since ([`LoadLimitRule::part`]).
    load: AtomicU64,
    /// The host's own sends in that load: a host that keeps to a share
    /// reads them ([`LoadLimits::reaches`]).
    sends: AtomicU64,
    /// What the worker can hold under the load limit: the mark of the
    /// highest level. Infinite while the load limit does not count the
    /// worker: no send brings such a worker over a mark.
    cap: AtomicU64,
    before_end: Option<Box<put_out::Restated>>,
}

/// How the engine judged a request of a held band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Judged {
    /// A worker of each pool has room for it. In either mode a request at
    /// a pool that holds no worker passes too.
    Passed,
    /// No worker of some pool has room for it, and each of its pools holds
    /// a worker. Under `count-only` it is counted and placed.
    WouldHold,
    /// Under `enforce`: it took a ticket.
    Held,
    /// Under `enforce`: the admission held as many tickets as its scheduler's
    /// cap, and the request was shed. A request of a host that holds none is
    /// counted here too, where it would have been held.
    Full,
    /// Under `enforce`: the step was closed, and the request was shed.
    Closed,
    /// Under `enforce`: the queue of the request's band held its own
    /// `size` of tickets while the admission's hold had room, and the
    /// request was shed. Where both stand at their caps the request is
    /// counted as [`Self::Full`]: a larger size of the queue's would not
    /// have held it. The last, so that each earlier answer keeps its cell.
    BandFull,
}

/// The answers a count is kept by, in [`Judged`]'s order.
const RESULTS: [AdmissionResult; 6] = [
    AdmissionResult::Passed,
    AdmissionResult::WouldHold,
    AdmissionResult::Held,
    AdmissionResult::Full,
    AdmissionResult::Closed,
    AdmissionResult::BandFull,
];

/// How a ticket ended: one end a ticket, in the order its counts are kept
/// by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TicketEnd {
    /// The ask that followed its turn took the turn up.
    Turn,
    /// Its longest wait passed.
    Waited,
    /// The close ended it.
    Closed,
    /// Its host gave it up: its client left, or its host placed its
    /// request no more.
    Client,
    /// Its turn came, and no ask took it up within the turn's bound.
    Abandoned,
    /// The ask that followed its turn took the turn up, and the turn came
    /// to it starved: past the age its queue states
    /// (`starvation_threshold_ms`), whether or not another ticket waited
    /// ahead of it. It stands in the place of [`Self::Turn`] for such a
    /// ticket.
    Aged,
}

/// How many ends a ticket has ([`TicketEnd`]).
pub(crate) const ENDS: usize = 6;

/// The upper bounds of the buckets a ticket's wait is counted by, in
/// microseconds: 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 300, 900 and 3600
/// seconds. A longer wait is counted behind the last. The longest wait a
/// spec may write is under an hour.
pub(crate) const WAIT_BOUNDS_MICROS: [u64; 12] = [
    10_000,
    50_000,
    100_000,
    500_000,
    1_000_000,
    5_000_000,
    10_000_000,
    30_000_000,
    60_000_000,
    300_000_000,
    900_000_000,
    3_600_000_000,
];

/// The requests of an admission's held bands by band and by how they were
/// judged, and its tickets by the same band and by their end. They are the
/// admission's, by its name: a later document that keeps the name goes on
/// from them ([`Admitted::succeed`]).
#[derive(Debug, Default)]
struct Counts {
    judged: [[AtomicU64; RESULTS.len()]; BANDS.len() + 1],
    /// The tickets that ended, by their requests' bands and by end.
    ended: [[AtomicU64; ENDS]; BANDS.len() + 1],
    /// Those tickets' waits: one cell a bound of [`WAIT_BOUNDS_MICROS`],
    /// and one behind the last.
    waits: [AtomicU64; WAIT_BOUNDS_MICROS.len() + 1],
    /// Those waits' sum, in microseconds.
    waited_micros: AtomicU64,
    /// The requests that an arrival put out, by their own band and by the
    /// band of that arrival.
    put_out: [[AtomicU64; BANDS.len() + 1]; BANDS.len() + 1],
}

impl Counts {
    /// One request of the band `priority` was put out by an arrival of the
    /// band `by`.
    fn put_out(&self, priority: i32, by: i32) {
        self.put_out[Self::band(priority)][Self::band(by)].fetch_add(1, Relaxed);
    }

    /// Where a count of the band `priority` is kept: the contract's four
    /// in their order, and every other band behind them.
    fn band(priority: i32) -> usize {
        let band = BANDS.iter().position(|&band| band == priority);
        band.unwrap_or(BANDS.len())
    }

    fn count(&self, priority: i32, judged: Judged) {
        let cell = &self.judged[Self::band(priority)][judged as usize];
        cell.fetch_add(1, Relaxed);
    }

    /// One ticket ended so after a wait of `waited`. Its request stated
    /// `priority`.
    fn ended(&self, priority: i32, end: TicketEnd, waited: Duration) {
        self.ended[Self::band(priority)][end as usize].fetch_add(1, Relaxed);
        let micros = u64::try_from(waited.as_micros()).unwrap_or(u64::MAX);
        let bucket = WAIT_BOUNDS_MICROS.iter().position(|&bound| micros <= bound);
        self.waits[bucket.unwrap_or(WAIT_BOUNDS_MICROS.len())].fetch_add(1, Relaxed);
        self.waited_micros.fetch_add(micros, Relaxed);
    }
}

/// Which bands an admission of the range `(least, most)` holds, as its
/// counts are kept: the contract's four in their order, and the others as
/// one. The range holds a band outside the four where it is wider than the
/// ones it names.
fn held_bands((least, most): (i32, i32)) -> [bool; BANDS.len() + 1] {
    let mut held = [false; BANDS.len() + 1];
    let mut named = 0_i64;
    for (holds, band) in held.iter_mut().zip(BANDS) {
        *holds = (least..=most).contains(&band);
        named += i64::from(*holds);
    }
    held[BANDS.len()] = i64::from(most) - i64::from(least) + 1 > named;
    held
}

/// One admission's load limits over one model's pools: what a request of a held
/// band reads. The engine keeps one for each model that was asked, and it
/// outlives every list of the model.
#[derive(Debug)]
pub(crate) struct LoadLimits {
    /// Level bits, the queue flags and the revision of the last publication.
    latch: AtomicU64,
    /// The gateway's one pass before its first count. Zero is free, a room number
    /// reserves it for a turn, and u64::MAX says a request took it.
    first: FirstPass,
    /// The bands the admission holds, both inclusive.
    bands: (i32, i32),
    rules: Arc<[LoadLimitRule]>,
    /// What the load limits keep of each pool's workers ([`PoolRoom`]).
    pools: [PoolRoom; POOLS],
    /// One bit per pool. Only limits with sends can hold a queue.
    filtered_pools: u8,
    local_pools: u8,
    queue_pools: u8,
    /// Crossing and uncounted bits of the limits that count sends.
    queue_rules: u64,
    /// Crossing and uncounted bits of the limits that read a load report.
    report_rules: u64,
    /// The workers that each load limit counts, one place a rule: the log
    /// and the series read them, and no request does.
    counted: Box<[AtomicU32]>,
    /// Whether an order of tickets is owed a wake: a turn ended, or a
    /// worker took room back, while a ticket waited ([`Self::owe`]). One
    /// word for all the load limits of their admissions: the engine's
    /// host takes it ([`Admitted::takes_owed`]).
    owes: Arc<AtomicBool>,
    /// For each pool, one more than the workers of its lists that stand,
    /// counted or not: 0 until a list of the pool is asked
    /// ([`LoadLimits::unstaffed`]). Where no list of the pool stands, the
    /// count is as the last list left it, under the bit [`UNLISTED`]
    /// ([`LoadLimits::unlisted`]). Load limits none of whose pools was
    /// asked bear the bit over their zero.
    members: [AtomicU32; POOLS],
    /// The floor of the count that the load limits' own term reads
    /// ([`LoadLimitRule::left`]): the least a send to a holder counts there,
    /// and the least a request is sized at. Zero where no load limit names that
    /// term ([`Self::sized`]).
    floor: u32,
    /// What the admission's document says of the requests it holds.
    hold: Hold,
    /// The part of each load limit's room this host may use, in force, as
    /// a float's bits: the hold's own `share` where the document writes a
    /// number. Where the hold follows the count of hosts
    /// ([`Hold::FOLLOWS`]) the word is that count itself, as the engine
    /// stated it last ([`Admitted::turn`]), and zero until it states one.
    /// A judgment under a share reads it, and multiplies by a count
    /// ([`Self::sides`]).
    share: AtomicU64,
    /// The admission's name in its document: a ticket stays with it.
    name: Box<str>,
    /// The number of these load limits, which no other load limits of the
    /// process have: a ticket's turn names the load limits it booked on by
    /// it ([`LoadLimits::number`]).
    number: u64,
    counts: Arc<Counts>,
    /// Whether the host of these load limits hears no load report: it asks
    /// a controller, which alone hears them ([`Admitted::hear_no_report`]).
    /// A load limit that reads a report counts nothing there
    /// ([`Self::counts_nothing`]).
    hears_no_report: AtomicBool,
    /// The placed requests that an arrival may put out
    /// ([`put_out::List`]): kept under entries that state the right
    /// (`can_preempt`), and `None` under any other.
    outs: Option<Box<put_out::List>>,
    listing: Weak<Self>,
    /// Number of first-pool `sent.in_flight` members whose `Worker` returns
    /// `runtime_state() == None` (no `WorkerRuntime` load observer). Zero
    /// for all `BasicWorker`s, so the admission fast path pays one `Acquire`
    /// load and rechecks only when unobservable custom workers are staffed.
    unobservable_in_flight: AtomicU32,
    /// Number of in-flight turn releases on unobservable `sent.in_flight`
    /// rooms waiting for their post-unbook refresh before the latch or room
    /// capacity may reopen. Zero whenever all workers have a `WorkerRuntime`.
    unbooking: AtomicU32,
    /// Nonzero stale generation set when a refresh unwinds during turn release
    /// or booking rollback on an unobservable `sent.in_flight` room; keeps the
    /// latch and room capacity closed until a subsequent full recheck or whole
    /// restate succeeds and clears the matching generation.
    unobservable_stale: AtomicU64,
}

impl LoadLimits {
    /// The pool of the encoders of the plan `epd` ([`LoadLimitRule::pool`]).
    pub(crate) const ENCODERS: usize = LoadLimitRule::ENCODERS;

    /// The load limits of `rules` over pools that hold nobody yet: every
    /// level stands closed until a worker is counted. A load limit of the
    /// encoders closes none: it counts no sends. `of` is the model they are
    /// made for, and the value that will hold them: the list of the requests
    /// an arrival may put out keeps both, where the entries state that right.
    fn new(
        name: &str,
        bands: (i32, i32),
        rules: &Arc<[LoadLimitRule]>,
        hold: Hold,
        (counts, owes, first): (&Arc<Counts>, &Arc<AtomicBool>, &FirstPass),
        of: (&str, &Weak<Self>),
    ) -> Self {
        // Closed for every level the entries make: one where none reserves.
        let every = hold.entries.every_level();
        // The latch's own word of the entries, which no pass takes down.
        let banded = if hold.entries.banded() { BANDED } else { 0 };
        let waiting = if hold.follows() { BEFORE_COUNT } else { 0 };
        let mut pools: [PoolRoom; POOLS] = Default::default();
        let (mut filtered_pools, mut local_pools, mut queue_pools, mut queue_rules) = (0, 0, 0, 0);
        let mut report_rules = 0;
        for (at, rule) in rules.iter().enumerate() {
            let pool = 1 << rule.pool;
            filtered_pools |= pool;
            if rule.loads {
                report_rules |= uncounted_bit(at) | (every * over_bit(at, 0));
            }
            if !rule.reads_sends() {
                continue;
            }
            if !rule.reads_report() {
                local_pools |= pool;
            }
            queue_pools |= pool;
            queue_rules |= NOT_READY | uncounted_bit(at) | (every * over_bit(at, 0));
            if hold.entries.sizes_tickets() {
                pools[rule.pool].sizing.get_or_insert_with(Box::default);
            }
        }
        let left = rules.iter().find_map(|rule| rule.left.as_ref());
        let floor = left.map_or(0, |count| count.floor());
        Self {
            latch: AtomicU64::new(every | banded | waiting),
            first: first.clone(),
            bands,
            rules: Arc::clone(rules),
            pools,
            filtered_pools,
            local_pools,
            queue_pools,
            queue_rules,
            report_rules,
            counted: rules.iter().map(|_| AtomicU32::new(0)).collect(),
            owes: Arc::clone(owes),
            members: Default::default(),
            floor,
            hold,
            // A hold that follows the count of hosts starts at zero, the
            // word its document's hold bears: its maker states the part in
            // force behind the making ([`Admitted::load_limits`]).
            share: AtomicU64::new(hold.share.to_bits()),
            name: name.into(),
            number: MADE.fetch_add(1, Relaxed) + 1,
            counts: Arc::clone(counts),
            hears_no_report: AtomicBool::new(false),
            outs: put_out::List::of(&hold.entries, of.0),
            listing: Weak::clone(of.1),
            unobservable_in_flight: AtomicU32::new(0),
            unbooking: AtomicU32::new(0),
            unobservable_stale: AtomicU64::new(0),
        }
    }

    /// Keeps the latch and room capacity closed across an unobservable
    /// `sent.in_flight` turn release until the post-unbook refresh completes.
    /// Returns `true` when a hold was acquired and must be paired with
    /// [`Self::end_unbook_hold`]. Zero cost when all workers have a
    /// `WorkerRuntime` observer and no rollback recovery is pending.
    pub(crate) fn begin_unbook_hold(&self) -> bool {
        if !self.needs_unobservable_recheck() {
            return false;
        }
        self.unbooking.fetch_add(1, SeqCst);
        self.latched();
        true
    }

    /// Releases a hold taken by [`Self::begin_unbook_hold`], republishing the
    /// latch and waking waiters once the last concurrent hold finishes.
    pub(crate) fn end_unbook_hold(&self) {
        if self.unbooking.fetch_sub(1, SeqCst) == 1 {
            self.latched();
            self.owe();
        }
    }

    /// Invalidates cached capacity on unwind so admission cannot reopen with
    /// stale counts or uncleared overload marks until a later recheck or whole
    /// restate succeeds.
    pub(crate) fn mark_unobservable_stale(&self) {
        let mut cur = self.unobservable_stale.load(SeqCst);
        loop {
            let next = cur.wrapping_add(1);
            let next = if next == 0 { 1 } else { next };
            match self
                .unobservable_stale
                .compare_exchange_weak(cur, next, SeqCst, SeqCst)
            {
                Ok(_) => break,
                Err(now) => cur = now,
            }
        }
        self.latched();
    }

    #[inline(always)]
    pub(crate) fn unbooking_closed(&self) -> bool {
        self.unbooking.load(SeqCst) != 0 || self.unobservable_stale.load(SeqCst) != 0
    }

    #[inline(always)]
    fn unobservable_stale_gen(&self) -> u64 {
        self.unobservable_stale.load(SeqCst)
    }

    /// Clears `expected` stale generation after a full recheck or whole restate
    /// succeeds, republishing the latch and waking waiters if it changed.
    fn clear_unobservable_stale(&self, expected: u64) -> bool {
        if self
            .unobservable_stale
            .compare_exchange(expected, 0, SeqCst, SeqCst)
            .is_ok()
        {
            self.latched();
            self.owe();
            return true;
        }
        false
    }

    /// Whether any first-pool `sent.in_flight` member of these load limits is
    /// backed by a worker without a `WorkerRuntime` load observer, or a prior
    /// unwind left stale capacity / rolled-back marks awaiting recovery.
    #[inline]
    pub(crate) fn needs_unobservable_recheck(&self) -> bool {
        self.unobservable_in_flight.load(Acquire) != 0 || self.unobservable_stale.load(Acquire) != 0
    }

    fn unobservable_joined(&self) {
        self.unobservable_in_flight.fetch_add(1, Release);
    }

    fn unobservable_left(&self) {
        self.unobservable_in_flight.fetch_sub(1, Release);
    }

    /// Whether a load limit of these reads the tokens left to prefill
    /// ([`LoadLimitRule::uncached`]): a request of such load limits is
    /// sized by its estimate of them, and each send to their first pool by
    /// what its worker holds. Under any other load limits no part states
    /// them.
    pub(crate) const fn sized(&self) -> bool {
        self.floor != 0
    }

    /// The tokens left to prefill of a prompt of `tokens` whose worker
    /// holds `held` of them, as the load limits' own term counts them: by the
    /// rule of the count that term reads, under that count's floor
    /// ([`left`]).
    pub(crate) fn left(&self, tokens: u32, held: u32) -> u32 {
        left(tokens, held, self.floor)
    }

    /// Whether the admission holds the band `priority`.
    pub(crate) const fn holds(&self, priority: i32) -> bool {
        self.bands.0 <= priority && priority <= self.bands.1
    }

    /// Whether a load limit reads the encoders' pool ([`Self::ENCODERS`]).
    pub(crate) fn reads_encoders(&self) -> bool {
        self.filtered_pools & (1 << Self::ENCODERS) != 0
    }

    /// Whether every limit that counts sends also reads a report: no pool
    /// holds a ticket by the host's own counts alone.
    pub(crate) fn needs_reports_to_hold(&self) -> bool {
        self.local_pools == 0
    }

    /// The pools whose queue this host checks: under a controller, only
    /// those it counts without a report ([`Self::hears_no_report`]). Where
    /// it counts none, every pool stands closed: the host holds no request
    /// that states no ticket ([`Self::needs_reports_to_hold`]).
    fn enforced_queue_pools(&self) -> u8 {
        if self.hears_no_report() && !self.needs_reports_to_hold() {
            self.local_pools
        } else {
            self.queue_pools
        }
    }

    /// Whether the host of these load limits hears no load report
    /// ([`Admitted::hear_no_report`]): it asks a controller. A request
    /// that states no ticket is then held under no load limit that reads a
    /// report, whichever call brings it (`hold::step`).
    pub(crate) fn hears_no_report(&self) -> bool {
        self.hears_no_report.load(Relaxed)
    }

    /// Tells these load limits that their host hears no load report
    /// ([`Self::hears_no_report`]): said once and for good, by the
    /// admissions that made them ([`Admitted::hear_no_report`]).
    fn hear_no_report(&self) {
        self.hears_no_report.store(true, Relaxed);
    }

    /// Whether `rule` counts nothing in this host: it reads a report, and
    /// the host hears none. Such a load limit is told nowhere. No turn of
    /// it is said ([`Self::edges`]), and no series shows it
    /// ([`Admitted::uses_told`]).
    fn counts_nothing(&self, rule: &LoadLimitRule) -> bool {
        rule.reads_report() && self.hears_no_report()
    }

    /// Counts `judged` for a request of the band `priority`: the answer
    /// its admission's step gave it.
    pub(crate) fn count(&self, priority: i32, judged: Judged) {
        self.counts.count(priority, judged);
    }

    /// Counts the end of a ticket whose request stated `priority`, behind a
    /// wait of `waited`: one end a ticket, where its waiting ended for good.
    pub(crate) fn ended(&self, priority: i32, end: TicketEnd, waited: Duration) {
        self.counts.ended(priority, end, waited);
    }

    /// The admission's name in its document.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Whether the encoders' pool holds no list with a worker: none of
    /// its lists was asked yet, none stands, or the one that stands holds
    /// no worker. The series and the edge log read it. No queue reads the
    /// encoders' pool: a load limit of the encoders counts no sends.
    ///
    /// The state is the pool's count of members alone
    /// ([`Self::members`]): zero, a list's count under the bit that says
    /// no list stands, or the one of a list with no worker. Nobody takes
    /// that bit of this pool at a read.
    fn encoders_absent(&self) -> bool {
        let members = self.members[Self::ENCODERS].load(Relaxed);
        members < 2 || members & UNLISTED != 0
    }

    /// Read the latch before the counts. A concurrent close invalidates that read
    /// before an arrival can see an obsolete open level.
    fn latched(&self) {
        let mut before = self.latch.load(SeqCst);
        while let Err(now) = self.publish_levels(before, self.closed()) {
            before = now;
        }
    }

    fn share_among(&self, among: u64) {
        self.share.store(among, Relaxed);
        if among != Hold::FOLLOWS.to_bits() {
            self.latch.fetch_and(!BEFORE_COUNT, SeqCst);
        }
    }

    fn publish_levels(&self, before: u64, closed: u64) -> Result<u64, u64> {
        let next = (before & !self.hold.entries.every_level()) | closed;
        self.latch
            .compare_exchange(before, next.wrapping_add(REVISION), SeqCst, SeqCst)
    }

    /// The levels for whose bands no worker has room now, one bit a level
    /// ([`crossed_for`]): in some pool that a load limit reads, the
    /// workers with room for the level are no more than the turns out.
    fn closed(&self) -> u64 {
        let mut closed = 0;
        for (pool, room) in self.pools.iter().enumerate() {
            if self.enforced_queue_pools() & (1 << pool) != 0 {
                closed |= self.closed_by_pool(room, true);
            }
        }
        closed
    }

    /// The pools in which no worker has room for a band of `level` now,
    /// one bit a pool, paired with whether an unobservable `sent.in_flight`
    /// unbook hold or stale refresh was active during the read.
    ///
    /// Uses the `SeqCst` three-load order (`turns_out` -> `unbooking_closed` ->
    /// `free`) so any read that pairs a decremented `turns_out` with a stale
    /// pre-refresh `free` is guaranteed to observe `saw_unbooking == true`,
    /// letting [`Self::put_out_checked`] defer the eviction decision until the
    /// refresh finishes.
    pub(super) fn lacking_checked(&self, level: usize) -> (u8, bool) {
        let mut lacking = 0;
        let mut saw_unbooking = false;
        for (pool, room) in self.pools.iter().enumerate() {
            if self.enforced_queue_pools() & (1 << pool) == 0 {
                continue;
            }
            let (closed, unbooking) = self.closed_by_pool_checked(room);
            saw_unbooking |= unbooking;
            if closed & crossed_for(level) != 0 {
                lacking |= 1 << pool;
            }
        }
        (lacking, saw_unbooking)
    }

    /// The levels that one pool closes ([`Self::closed`]).
    fn closed_by(&self, room: &PoolRoom) -> u64 {
        self.closed_by_pool(room, true)
    }

    fn closed_by_pool(&self, room: &PoolRoom, honor_unbook_hold: bool) -> u64 {
        let out = i64::from(room.turns_out.load(SeqCst));
        if honor_unbook_hold && self.unbooking_closed() {
            return self.hold.entries.every_level();
        }
        let free = room.free.iter().take(self.hold.entries.levels());
        let closed = |(level, free): (usize, &AtomicI32)| {
            if i64::from(free.load(SeqCst)) <= out {
                crossed_for(level)
            } else {
                0
            }
        };
        free.enumerate().map(closed).fold(0, |all, bit| all | bit)
    }

    fn closed_by_pool_checked(&self, room: &PoolRoom) -> (u64, bool) {
        let out = i64::from(room.turns_out.load(SeqCst));
        let unbooking = self.unbooking_closed();
        let free = room.free.iter().take(self.hold.entries.levels());
        let closed = |(level, free): (usize, &AtomicI32)| {
            if i64::from(free.load(SeqCst)) <= out {
                crossed_for(level)
            } else {
                0
            }
        };
        (
            free.enumerate().map(closed).fold(0, |all, bit| all | bit),
            unbooking,
        )
    }

    /// Closes the levels that `pool` closes now ([`Self::closed_by`]): the
    /// word of a write that took a worker's room or began a turn, said
    /// behind that write.
    fn close(&self, pool: usize) {
        if self.closed_by(&self.pools[pool]) != 0 {
            self.latched();
        }
    }

    /// Says that an order of tickets is owed a wake, where a ticket
    /// waits: a turn ended, or a worker took room back, and the order's
    /// next ticket may take its turn. The engine's host wakes its orders
    /// behind the call that says so ([`Admitted::takes_owed`]).
    fn owe(&self) {
        if self.latch.load(SeqCst) & WAITS != 0 {
            self.owes.store(true, SeqCst);
        }
    }

    /// Each load limit's rule beside the workers it counts, in the
    /// document's order.
    fn limits(&self) -> impl Iterator<Item = (&LoadLimitRule, &AtomicU32)> {
        self.rules.iter().zip(&self.counted)
    }

    fn readings<'a>(
        &'a self,
        load: &'a WorkerLoad,
    ) -> impl Iterator<Item = (&'a LoadLimitRule, &'a Stated)> {
        self.rules.iter().zip(&*load.stated)
    }

    fn size_on(&self, pool: usize, key: Key, load: Option<&Arc<WorkerLoad>>) {
        let Some(sizing) = self.pools.get(pool).and_then(|room| room.sizing.as_deref()) else {
            return;
        };
        let mut members = sizing.lock();
        match load {
            Some(load) => {
                members.insert(key, Arc::downgrade(load));
            }
            None => {
                members.remove(&key);
            }
        }
    }

    fn sized_pool(&self, pool: usize) -> bool {
        self.pools
            .get(pool)
            .is_some_and(|room| room.sizing.is_some())
    }

    fn resized(&self, pool: usize) -> bool {
        if self.sized_pool(pool) && self.latch.load(SeqCst) & WAITS != 0 {
            self.owes.store(true, SeqCst);
            return true;
        }
        false
    }

    /// What each load limit states of a member ahead of its first restate
    /// ([`Stated`]): no load, under a capacity that no send reaches.
    fn unstated(&self) -> Box<[Stated]> {
        let unstated = |rule: &LoadLimitRule| Stated {
            load: AtomicU64::new(0.0_f64.to_bits()),
            sends: AtomicU64::new(0.0_f64.to_bits()),
            cap: AtomicU64::new(f64::INFINITY.to_bits()),
            before_end: (self.outs.is_some() && rule.reads_sends()).then(Box::default),
        };
        self.rules.iter().map(unstated).collect()
    }

    /// What a member holds of each load limit ahead of its first restate:
    /// nothing, one place a load limit.
    fn no_parts(&self) -> Vec<Option<(f64, f64, f64)>> {
        vec![None; self.rules.len()]
    }

    /// Whether no pool of these load limits ever held a list: each count
    /// is its zero, under the word that no list stands or not.
    fn never_listed(&self) -> bool {
        let mut counts = self.members.iter();
        counts.all(|count| count.load(Relaxed) & !UNLISTED == 0)
    }

    /// States the workers of `pool` at a whole pass: `stand` of them, where
    /// a list of the pool stands. A pool none of whose lists stands keeps
    /// its count: one never asked its zero, and one between two lists of
    /// its host the last list's, under the word that has the next list
    /// asked ([`Self::unlisted`]). Load limits no request asked (`unasked`)
    /// say that word too: a ticket of theirs has a list asked. A pool never
    /// asked beside one that was says none: no request of its model asks
    /// it.
    fn staff(&self, pool: usize, stand: Option<usize>, unasked: bool) {
        let members = &self.members[pool];
        let Some(stand) = stand else {
            if members.load(Relaxed) & !UNLISTED != 0 || unasked {
                members.fetch_or(UNLISTED, Relaxed);
            } else {
                members.fetch_and(!UNLISTED, Relaxed);
            }
            return;
        };
        let stand = u32::try_from(stand).unwrap_or(u32::MAX);
        members.store(stand.min(UNLISTED - 2) + 1, Relaxed);
    }
}

/// What the restates, the picks and the sends keep of one member, a
/// worker in one pool of one admission's load limits: its word, what each
/// load limit held of it at its last restate, and what the host put on it
/// that the restate did not read. The member holds it, and so does every
/// table of senders that names it ([`Senders`]) and every booking that
/// stands on it: each writes it for as long as it holds it, and a member
/// that leaves waits for none of them.
#[derive(Debug)]
pub(super) struct Since {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    worker: (WorkerId, u16, u16),
    /// Updated before publishing the senders table. Zero retires this member permanently.
    memberships: AtomicUsize,
    load: Arc<WorkerLoad>,
    /// True when this first-pool `sent.in_flight` member has no
    /// `WorkerRuntime` observer and must be rechecked synchronously before
    /// admitting on its load limits.
    unobservable: bool,
    /// Last `sent.in_flight` count observed under `Admitted::kept` for an
    /// unobservable member, so steady-state sizing rechecks skip wake passes
    /// when no load fell.
    last_unobservable_in_flight: AtomicI64,
}

/// One membership's counters. A waiting ticket and a listing may observe
/// them without keeping the worker or its admission alive.
#[derive(Debug)]
struct WorkerLoad {
    /// What the host put on the worker that its last restate did not
    /// read: the picks that are not sent yet, and the sends since that
    /// restate. A load limit that names a `sent.` term reads it beside
    /// what the restate stated.
    on: Tally,
    /// The sends among [`Self::on`]: the worker's restate takes them out
    /// of both, since the part it reads behind that states them. A pick
    /// stays: no report states a request that was not sent.
    sent: Tally,
    /// The member's word: the marks its worker stands over, a bit for each
    /// load limit and level ([`over_bit`]), and the load limits that do
    /// not count it ([`uncounted_bit`]). The worker's restate writes the
    /// word whole ([`Since::restated`]), a pick or a send that brings the
    /// worker over a mark sets that mark's bit ([`Since::crossed`]), and a
    /// part that comes off the worker may clear one ([`Since::rejudged`]).
    over: AtomicU64,
    /// What each load limit held of the worker at its last restate
    /// ([`Stated`]), one place a rule of the load limits.
    stated: Box<[Stated]>,
    /// The counts of [`Self::on`] at which a pick or a send has the worker
    /// judged ([`Since::judged`]), as its last restate stated them: under
    /// each of them the worker's load reaches the lowest mark of no load
    /// limit ([`LoadLimitRule::nears`]). Past every count until the first
    /// restate: no load limit counts the worker by then.
    near: Tally,
    /// Odd while the worker's restate holds its sends in neither [`Self::on`]
    /// nor what it states: a look for a request to put out says no there.
    restating: AtomicU32,
    /// The worker object this member counts, where its load limits name
    /// `sent.in_flight` on the first pool: [`Self::in_flight`] reads its live
    /// `load()`. Weak, so a booking that outlives its worker keeps no departed
    /// worker alive.
    live_worker: Option<Weak<dyn Worker>>,
    /// This member's unsent bookings that no `WorkerLoadGuard` carries yet.
    /// [`Self::in_flight`] adds them to the worker's live guards: a pick adds
    /// one, and the primary guard, the send, or the end takes it off.
    unsent_in_flight: AtomicI64,
    /// Transfers between `worker.load()` and [`Self::unsent_in_flight`] under
    /// way ([`Self::begin_in_flight_tx`]): a read of [`Self::in_flight`] waits
    /// them out.
    tx_active: AtomicU32,
    /// Advanced at the end of each such transfer, so a read that overlapped one
    /// reads again.
    tx_epoch: AtomicU64,
    /// Set by a recheck that met a restate under way and left the worker
    /// to it ([`Since::rejudged`]): the restate rechecks it at its end.
    rejudge: AtomicBool,
}

type DeferredObserverEvent = (Weak<Since>, Option<InFlightWake>, bool);

thread_local! {
    /// Nesting depth of open [`defer_in_flight_observers`] scopes on this
    /// thread. While nonzero, [`InFlightMemberObserver`] defers callbacks
    /// instead of reading `in_flight()` or invoking host wakeups inside a lock
    /// or transfer.
    static OBSERVER_DEFER_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Fast-path flag indicating whether `DEFERRED_IN_FLIGHT_OBSERVERS` has any
    /// queued events so `ObserverDeferGuard::drop` avoids touching the
    /// `RefCell` when no observer fired inside the scope.
    static OBSERVER_HAS_DEFERRED: Cell<bool> = const { Cell::new(false) };
    /// Observer callbacks deferred while `OBSERVER_DEFER_DEPTH > 0` on this
    /// thread, drained when the outermost [`defer_in_flight_observers`] scope
    /// closes. That scope must outlive any [`InFlightTx`] it wraps: a drain
    /// inside an open change spins in [`WorkerLoad::in_flight`].
    static DEFERRED_IN_FLIGHT_OBSERVERS: RefCell<Vec<DeferredObserverEvent>> = const { RefCell::new(Vec::new()) };
    /// `InProcess` wake ids whose `GuardHold::release_with` is currently
    /// running `worker.decrement_load()` on this thread, deferring observer
    /// wakeups to `GuardHold::drop`'s single eviction handoff / restate.
    static IN_FLIGHT_DECREMENT_SUPPRESSED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// RAII guard suppressing [`InFlightMemberObserver::on_load_decremented`] for
/// `wake_id` on the current thread while `GuardHold::release_with` runs
/// `worker.decrement_load()` ahead of `GuardHold::drop`.
pub(crate) struct DecrementObserverGuard(usize);

impl Drop for DecrementObserverGuard {
    fn drop(&mut self) {
        let id = self.0;
        IN_FLIGHT_DECREMENT_SUPPRESSED.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(pos) = stack.iter().rposition(|&entry| entry == id) {
                stack.remove(pos);
            }
        });
    }
}

/// Suppresses `WorkerRuntime` load-decrement observer wakeups for `wake_id` on
/// the current thread until the returned guard drops.
pub(crate) fn suppress_in_flight_decrement(wake_id: usize) -> DecrementObserverGuard {
    IN_FLIGHT_DECREMENT_SUPPRESSED.with(|stack| stack.borrow_mut().push(wake_id));
    DecrementObserverGuard(wake_id)
}

fn in_flight_decrement_suppressed(wake_id: usize) -> bool {
    IN_FLIGHT_DECREMENT_SUPPRESSED.with(|stack| stack.borrow().contains(&wake_id))
}

/// RAII guard deferring [`InFlightMemberObserver`] callbacks on the current
/// thread until the scope (and any locks held inside it) exits.
pub(super) struct ObserverDeferGuard;

impl Drop for ObserverDeferGuard {
    #[inline(always)]
    fn drop(&mut self) {
        let should_drain = OBSERVER_DEFER_DEPTH.with(|depth| {
            let next = depth.get().saturating_sub(1);
            depth.set(next);
            next == 0 && OBSERVER_HAS_DEFERRED.with(|has| has.replace(false))
        });
        if should_drain {
            drain_deferred_in_flight_observers();
        }
    }
}

/// Defers [`InFlightMemberObserver`] execution on the current thread until the
/// returned guard drops. Open it before, and drop it after, any [`InFlightTx`]
/// it wraps.
#[inline(always)]
pub(super) fn defer_in_flight_observers() -> ObserverDeferGuard {
    OBSERVER_DEFER_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    ObserverDeferGuard
}

#[inline(always)]
fn observer_deferred() -> bool {
    OBSERVER_DEFER_DEPTH.with(|depth| depth.get() != 0)
}

#[cold]
#[inline(never)]
fn defer_in_flight_observer(since: Weak<Since>, wake: Option<InFlightWake>, incremented: bool) {
    OBSERVER_HAS_DEFERRED.with(|has| has.set(true));
    DEFERRED_IN_FLIGHT_OBSERVERS.with(|queue| queue.borrow_mut().push((since, wake, incremented)));
}

#[cold]
#[inline(never)]
fn drain_deferred_in_flight_observers() {
    loop {
        OBSERVER_HAS_DEFERRED.with(|has| has.set(false));
        let pending = DEFERRED_IN_FLIGHT_OBSERVERS.with(|queue| {
            let mut queue = queue.borrow_mut();
            if queue.is_empty() {
                Vec::new()
            } else {
                std::mem::take(&mut *queue)
            }
        });
        if pending.is_empty() {
            return;
        }
        for (since, wake, incremented) in pending {
            run_observer_event(&since, wake.as_ref(), incremented);
        }
    }
}

fn run_observer_event(since: &Weak<Since>, wake: Option<&InFlightWake>, incremented: bool) {
    let Some(since) = since.upgrade() else {
        return;
    };
    if incremented {
        if since.judged() {
            let Some(w) = wake else {
                return;
            };
            (w.wake)();
        }
        return;
    }
    if wake.is_some_and(|w| in_flight_decrement_suppressed(w.id)) {
        return;
    }
    let _ = since.rejudged();
    if let Some(w) = wake {
        (w.wake)();
    }
}

/// One change of `unsent_in_flight` under way, alone or beside one move of
/// `worker.load()` ([`WorkerLoad::begin_in_flight_tx`]). Its drop ends the
/// change, on unwind too.
pub(super) struct InFlightTx<'a>(&'a WorkerLoad);

impl Drop for InFlightTx<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.tx_epoch.fetch_add(1, SeqCst);
        self.0.tx_active.fetch_sub(1, SeqCst);
    }
}

impl WorkerLoad {
    /// Opens a change of `unsent_in_flight`, alone or beside one move of
    /// `worker.load()`: no read of [`Self::in_flight`] that overlaps it
    /// returns. A caller that moves `worker.load()` inside it holds a
    /// [`defer_in_flight_observers`] scope around it, so no
    /// [`WorkerLoadObserver`] reads [`Self::in_flight`] on this thread first.
    #[inline(always)]
    pub(super) fn begin_in_flight_tx(&self) -> InFlightTx<'_> {
        self.tx_active.fetch_add(1, SeqCst);
        // A read that sees a move of `worker.load()` made behind this, a
        // relaxed write, sees the open change too ([`Self::in_flight`]).
        fence(Release);
        InFlightTx(self)
    }

    /// Moves `by` unsent units on or off this member, inside a change that no
    /// read of [`Self::in_flight`] returns across.
    #[inline(always)]
    pub(super) fn add_unsent(&self, by: i64) {
        let _tx = self.begin_in_flight_tx();
        self.unsent_in_flight.fetch_add(by, SeqCst);
    }

    /// What `sent.in_flight` reads of this member now: the worker's live
    /// guards (`worker.load()`) and this member's unsent bookings, as both
    /// stood at the read of the guards. Every change of the unsent count, and
    /// every move between the two, runs inside a change
    /// ([`Self::begin_in_flight_tx`]): a read that overlaps one reads again,
    /// so no read counts one request twice, counts two that never stood
    /// together, or misses one.
    #[inline(always)]
    pub(super) fn in_flight(&self) -> i64 {
        let Some(worker) = self.live_worker.as_ref().and_then(Weak::upgrade) else {
            return self.unsent_in_flight.load(SeqCst);
        };
        let mut spins = 0_u32;
        loop {
            let epoch = self.tx_epoch.load(SeqCst);
            if self.tx_active.load(SeqCst) == 0 {
                let guards = i64::try_from(worker.load()).unwrap_or(i64::MAX);
                #[cfg(test)]
                run_the_in_flight_step();
                let unsent = self.unsent_in_flight.load(SeqCst);
                // Behind both reads: no change open now, then none closed
                // since `epoch`. In the other order, a change that closed
                // between the two tests would pass both.
                fence(Acquire);
                if self.tx_active.load(SeqCst) == 0 && self.tx_epoch.load(SeqCst) == epoch {
                    return guards + unsent;
                }
            }
            // A change is under way: wait it out, and give the thread up
            // now and then, should the change's own thread be off its core.
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(64) {
                thread::yield_now();
            } else {
                hint::spin_loop();
            }
        }
    }

    /// Whether the live `sent.in_flight` reaches the count at which a pick or
    /// a send has the worker judged ([`Since::judged`]). One test of no word
    /// where the member's load limits read no `sent.in_flight`.
    #[inline(always)]
    pub(super) fn in_flight_past_near(&self) -> bool {
        self.live_worker.is_some() && self.in_flight() >= self.near.requests.load(SeqCst)
    }
}

#[cfg(test)]
type AheadReleaseStep = Box<dyn FnOnce(&dyn Fn() -> bool)>;
#[cfg(test)]
type UnobservableRecheckStep = Box<dyn FnOnce(bool)>;

#[cfg(test)]
thread_local! {
    /// A case's step, run once inside the next read of a member's live
    /// `sent.in_flight` on this thread, between its read of the guards and
    /// its read of the unsent count ([`WorkerLoad::in_flight`]).
    static IN_FLIGHT_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// A case's step, run once after a later `ahead()` guard joins a standing
    /// booking's [`AheadState`] and before its guard raises `worker.load()`.
    static AHEAD_JOIN_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// A case's step, run once inside [`AheadState::release_guard`] after
    /// `worker.load()` decrements and before the booking's unit is restored;
    /// receives a probe reporting whether a racing booking end or takeover has
    /// flipped the state to `AHEAD_BOOKING_ENDING_DURING_RELEASE`.
    static AHEAD_RELEASE_STEP: RefCell<Option<AheadReleaseStep>> = const { RefCell::new(None) };
    /// A case's step, run once at the start of
    /// [`Admitted::recheck_unobservable_in_flight`] right before it acquires
    /// `self.kept`; receives whether `self.kept` is already locked (contended).
    static UNOBSERVABLE_RECHECK_STEP: RefCell<Option<UnobservableRecheckStep>> = const { RefCell::new(None) };
}

/// Runs `step` once, inside the next read of a member's live `sent.in_flight`
/// on this thread ([`WorkerLoad::in_flight`]).
#[cfg(test)]
pub(crate) fn at_the_in_flight_read(step: impl FnOnce() + 'static) {
    IN_FLIGHT_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

#[cfg(test)]
fn run_the_in_flight_step() {
    if let Some(step) = IN_FLIGHT_STEP.with(|slot| slot.borrow_mut().take()) {
        step();
    }
}

/// Runs `step` once, after a later `ahead()` guard joins a standing booking's
/// [`AheadState`] and before it acquires its `WorkerLoadGuard`.
#[cfg(test)]
pub(crate) fn at_the_ahead_join(step: impl FnOnce() + 'static) {
    AHEAD_JOIN_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

#[cfg(test)]
pub(super) fn run_the_ahead_join_step() {
    if let Some(step) = AHEAD_JOIN_STEP.with(|slot| slot.borrow_mut().take()) {
        step();
    }
}

/// Runs `step` once, inside [`AheadState::release_guard`] after the last
/// `ahead()` guard decrements `worker.load()` and before it restores the
/// booking's unsent unit.
#[cfg(test)]
pub(crate) fn at_the_ahead_release(step: impl FnOnce(&dyn Fn() -> bool) + 'static) {
    AHEAD_RELEASE_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

#[cfg(test)]
fn run_the_ahead_release_step(ended: &dyn Fn() -> bool) {
    if let Some(step) = AHEAD_RELEASE_STEP.with(|slot| slot.borrow_mut().take()) {
        step(ended);
    }
}

/// Runs `step` once at the start of [`Admitted::recheck_unobservable_in_flight`]
/// right before it acquires `self.kept`, passing whether `self.kept` is already
/// locked by a concurrent restate.
#[cfg(test)]
pub(crate) fn at_the_unobservable_recheck(step: impl FnOnce(bool) + 'static) {
    UNOBSERVABLE_RECHECK_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

#[cfg(test)]
fn run_the_unobservable_recheck_step(contended: bool) {
    if let Some(step) = UNOBSERVABLE_RECHECK_STEP.with(|slot| slot.borrow_mut().take()) {
        step(contended);
    }
}

/// Runs `step` once inside the next preemption look (`holds` re-check in
/// `LoadLimits::put_out_checked`).
#[cfg(test)]
pub(crate) fn at_the_put_out_look(step: impl FnOnce() + 'static) {
    tests::look::at_the_look(step);
}

const AHEAD_ACTIVE: u8 = 0;
const AHEAD_GUARD_RELEASING: u8 = 1;
const AHEAD_GUARD_RELEASED: u8 = 2;
const AHEAD_BOOKING_SENT: u8 = 3;
const AHEAD_BOOKING_CANCELLED: u8 = 4;
const AHEAD_BOOKING_ENDING_DURING_RELEASE: u8 = 5;

/// What became of a single booking's unsent `sent.in_flight` unit.
#[derive(Debug)]
pub(super) enum UnsentInFlight {
    /// A synchronous `Placed::guard` moved the unit into `worker.load()`.
    Taken,
    /// The booking's `Placed::ahead` guards carry the unit ahead of the send.
    Ahead(AheadState),
}

/// The pairing of the [`Placed::ahead`](crate::tracking::Placed::ahead)
/// guards of one unsent single booking with that booking, on one member.
///
/// The first guard moved the booking's unit from `unsent_in_flight` into
/// `worker.load()`, and each later `ahead()` guard of the booking joins the
/// pairing as an extra guard. Where the last of them drops unsent while the
/// booking stands, its release moves the unit back in the same change as its
/// load decrement, ahead of any completion sink: an earlier guard's drop moves
/// nothing back, since a guard that lives on carries the unit. Where the
/// booking is sent or ends first, no drop moves anything back.
#[derive(Clone, Debug)]
pub(crate) struct AheadState(Arc<AheadInner>);

#[derive(Debug)]
struct AheadInner {
    member: Arc<Since>,
    state: AtomicU8,
    /// The live `ahead()` guards of the booking that share the pairing.
    outstanding: AtomicU32,
}

impl AheadState {
    pub(super) fn new(member: Arc<Since>) -> Self {
        Self(Arc::new(AheadInner {
            member,
            state: AtomicU8::new(AHEAD_ACTIVE),
            outstanding: AtomicU32::new(1),
        }))
    }

    /// Joins one more `ahead()` guard of the booking to the pairing, where a
    /// guard of it still lives to carry the booking's unit.
    pub(super) fn join(&self) -> bool {
        self.0
            .outstanding
            .try_update(SeqCst, SeqCst, |guards| (guards > 0).then_some(guards + 1))
            .is_ok()
    }

    /// The booking was sent (`cancelled` false), taken over by a newer guard,
    /// or ended unsent (`cancelled` true). Answers whether the caller takes
    /// the unit off `unsent_in_flight`: only where the last guard had already
    /// moved it back.
    pub(super) fn finish_booking(&self, cancelled: bool) -> bool {
        let target = if cancelled {
            AHEAD_BOOKING_CANCELLED
        } else {
            AHEAD_BOOKING_SENT
        };
        loop {
            let (from, to, takes_unit) = match self.0.state.load(SeqCst) {
                AHEAD_ACTIVE => (AHEAD_ACTIVE, target, false),
                AHEAD_GUARD_RELEASED => (AHEAD_GUARD_RELEASED, target, true),
                AHEAD_GUARD_RELEASING => (
                    AHEAD_GUARD_RELEASING,
                    AHEAD_BOOKING_ENDING_DURING_RELEASE,
                    false,
                ),
                _ => return false,
            };
            if self
                .0
                .state
                .compare_exchange(from, to, SeqCst, SeqCst)
                .is_ok()
            {
                return takes_unit;
            }
        }
    }

    /// Runs one guard's load decrement (`decrement`) ahead of any completion
    /// sink. Where it is the pairing's last guard and the booking still stands
    /// unsent, moves the booking's unit back to `unsent_in_flight` in the same
    /// change, so no read sees the request in neither.
    pub(crate) fn release_guard(&self, decrement: &mut dyn FnMut()) {
        let load = &self.0.member.load;
        let ended = {
            let _defer = defer_in_flight_observers();
            let _tx = load.begin_in_flight_tx();
            let last = self.0.outstanding.fetch_sub(1, SeqCst) == 1;
            if last
                && self
                    .0
                    .state
                    .compare_exchange(AHEAD_ACTIVE, AHEAD_GUARD_RELEASING, SeqCst, SeqCst)
                    .is_ok()
            {
                decrement();
                #[cfg(test)]
                run_the_ahead_release_step(&|| {
                    self.0.state.load(SeqCst) == AHEAD_BOOKING_ENDING_DURING_RELEASE
                });
                load.unsent_in_flight.fetch_add(1, SeqCst);
                let ended = self.0.state.swap(AHEAD_GUARD_RELEASED, SeqCst)
                    == AHEAD_BOOKING_ENDING_DURING_RELEASE;
                if ended {
                    // The booking ended inside the release: its unit leaves.
                    load.unsent_in_flight.fetch_sub(1, SeqCst);
                }
                ended
            } else {
                decrement();
                false
            }
        };
        if ended {
            self.0.member.rejudged();
        }
    }
}

/// Host wakeup handle shared from `InProcess` to `Admitted` so
/// `WorkerRuntime` load-observer decrements can wake waiting tickets directly
/// even when the dropping `WorkerLoadGuard` was created before a reload
/// enabled `sent.in_flight` (e.g. `Placement::alone` or classic routes).
#[derive(Clone)]
struct InFlightWake {
    id: usize,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl fmt::Debug for InFlightWake {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InFlightWake")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// [`WorkerLoadObserver`] registered on a worker's `WorkerRuntime` while a
/// `sent.in_flight` admission staffs that worker. Updates the member's latch
/// immediately on any live load increment and rejudges + wakes waiters on any
/// live load decrement (including bare `Placement::alone` and classic guards).
#[derive(Debug)]
struct InFlightMemberObserver {
    since: Weak<Since>,
    wake: Option<InFlightWake>,
}

impl WorkerLoadObserver for InFlightMemberObserver {
    fn on_load_incremented(&self) {
        if observer_deferred() {
            defer_in_flight_observer(self.since.clone(), self.wake.clone(), true);
            return;
        }
        run_observer_event(&self.since, self.wake.as_ref(), true);
    }

    fn on_load_decremented(&self) {
        if self
            .wake
            .as_ref()
            .is_some_and(|w| in_flight_decrement_suppressed(w.id))
        {
            return;
        }
        if observer_deferred() {
            defer_in_flight_observer(self.since.clone(), self.wake.clone(), false);
            return;
        }
        run_observer_event(&self.since, self.wake.as_ref(), false);
    }
}

/// One pool a worker stands in: the load limits that count it, its sends since
/// its last restate, and what each load limit holds of it.
#[derive(Debug)]
struct Member {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    since: Arc<Since>,
    parts: Vec<Option<(f64, f64, f64)>>,
    /// The member's live `sent.in_flight` as its last restate read it: a
    /// sized pool's restate tells by it whether the worker gained room.
    last_in_flight: i64,
    /// A bit a load limit that warned of this worker's missing window, once.
    warned: u8,
    /// True while this member contributes to `load_limits.unobservable_in_flight`.
    unobservable: bool,
    /// RAII unregistration of this member's [`WorkerLoadObserver`] on the
    /// worker's shared runtime (`Some` only for `sent.in_flight` first-pool
    /// members backed by a `WorkerRuntime`).
    _observer: Option<LoadObserverGuard>,
}

impl Drop for Member {
    fn drop(&mut self) {
        if self.unobservable {
            self.load_limits.unobservable_left();
        }
    }
}

/// A worker object as a count of sends names its first row: its id and its
/// first rank. Two objects of one address, a rank each, are two.
type Key = (WorkerId, u16);
type Sizing = Mutex<FxHashMap<Key, Weak<WorkerLoad>>>;

/// A worker object by where it stands in memory: what tells the object a
/// list names from another that registered under its address.
fn object(worker: &Arc<dyn Worker>) -> *const () {
    Arc::as_ptr(worker).cast()
}

/// One worker object some load limit counts, as the restates keep it.
#[derive(Debug)]
struct Held {
    worker: Arc<dyn Worker>,
    role: Role,
    /// How many ranks the object stands for, from its first.
    ranks: u16,
    /// The summed row and its oldest rank's sample on the engine's clock.
    report: Option<(LoadRow, u64)>,
    publication: u64,
    /// The report and rank samples at full precision for detecting repeats.
    samples: Vec<ReportSample>,
    /// That report's named values, one row of them, where a load limit of the
    /// document names a signal: empty until a report is read.
    cells: SignalCells,
    valid_through: u64,
    of: Vec<Member>,
}

impl Held {
    /// The entry of `worker` as a list names it first: in no pool yet, with
    /// no report read.
    fn of(worker: &Arc<dyn Worker>) -> Self {
        let spec = &worker.metadata().spec;
        Self {
            worker: Arc::clone(worker),
            role: stated_role(spec),
            ranks: u16::try_from(stated_ranks(spec)).unwrap_or(u16::MAX),
            report: None,
            publication: 0,
            samples: Vec::new(),
            cells: SignalCells::default(),
            valid_through: u64::MAX,
            of: Vec::new(),
        }
    }

    fn forget_report(&mut self) {
        self.report = None;
        self.samples.clear();
        self.cells = SignalCells::default();
        self.valid_through = 0;
    }

    /// Only an explicit withdrawal clears the report. A gap leaves it to age.
    fn read(
        &mut self,
        given: Option<&LoadSnapshot>,
        published: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        columns: &[SignalColumn],
    ) -> bool {
        let snapshots = [given, published].into_iter().flatten();
        let updates = snapshots.filter_map(|loads| loads.update_for(&self.worker));
        let newest = updates.max_by_key(|update| update.publication());
        let Some(update) = newest.filter(|u| u.publication() > self.publication) else {
            return false;
        };
        self.publication = update.publication();
        let Some(sample) = update.sample() else {
            self.forget_report();
            return true;
        };
        let (report, sampled_at) = (sample.load, sample.sampled_at);
        if !sample.starting && !report_samples(report, sampled_at, &mut self.samples) {
            return false;
        }
        let (mut row, at) = stated_report(report, sampled_at, self.role, clock);
        if sample.starting {
            // A start supersedes previous rank samples and acknowledges no sends.
            self.samples.clear();
            row.source = SignalSource::None;
        }
        self.report = Some((row, at));
        if !columns.is_empty() {
            let (ranks, cells) = (usize::from(self.ranks), &mut self.cells);
            stated_signals(report, sampled_at, ranks, columns, clock, cells);
        }
        true
    }

    /// Restates the worker in every pool it stands in: under each load
    /// limit of the pool, what the load limit holds of it and what it can
    /// hold ([`LoadLimitRule::part`]), judged against the two marks of
    /// each level ([`LoadLimitRule::marks`]). The worker is overloaded for
    /// a level where its load reaches the level's mark, and where it was
    /// overloaded and its load stands over the reopen mark. A worker that
    /// a decision would not take ahead of its overload veto, and one whose
    /// report a load limit cannot read, is counted by no such load limit,
    /// and has room for no band.
    ///
    /// The order of a member's restate: the word is read; the sends so
    /// far leave what the host put on the worker; each load limit's part
    /// is read, which states those sends, and stated for the picks and
    /// the sends that follow ([`Stated`]); what the host put on the
    /// worker is read again, the picks not yet sent and the sends that
    /// came behind the take, and judged with the part; the word is
    /// written over the one read ([`Since::restated`]). A send between
    /// the take and the part's read is read twice, and never in neither.
    fn restate(
        &mut self,
        (id, first): Key,
        now_micros: u64,
        max_age_micros: u64,
        wake_sized: bool,
    ) -> bool {
        let worker = &self.worker;
        let (ranks, report) = ((first, self.ranks), self.report);
        let cells = self.cells.row(0).unwrap_or_default();
        let mut reopened_for_waiters = false;
        for member in &mut self.of {
            let (since, pool) = (&*member.since, member.pool);
            let load_limits = &*member.load_limits;
            let entries = &load_limits.hold.entries;
            let load = &since.load;
            let was = load.over.load(SeqCst);
            let sized_pool = load_limits.sized_pool(pool);
            load.restating.fetch_add(1, SeqCst);
            let prev_on = load.on.read();
            let prev_in_flight = if sized_pool && load.live_worker.is_some() {
                member
                    .last_in_flight
                    .max(since.last_unobservable_in_flight.load(SeqCst))
                    .max(load.in_flight())
            } else {
                0
            };
            load.on.less(load.sent.take());
            #[cfg(test)]
            tests::look::run_the_look_step();
            // `sent.in_flight` is read live, beside the part, at each judgment
            // ([`LoadLimitRule::added_on`]): the restate states none of it.
            let (health, _) = object_stated(&**worker);
            let ready = health.routable_ignoring_overload();
            let mut is = if ready { 0 } else { NOT_READY };
            let mut near = (i64::MAX, i64::MAX, i64::MAX);
            let mut prev_parts = [None; put_out::RULES];
            let rules = load_limits.readings(load);
            for (at, ((rule, stated), part)) in rules.zip(&mut member.parts).enumerate() {
                if rule.pool != pool {
                    continue;
                }
                if at < prev_parts.len() {
                    prev_parts[at] = part.map(|(u, c, _)| (u, c));
                }
                *part = rule.part(
                    id,
                    ranks,
                    (worker, report.as_ref()),
                    cells,
                    (now_micros, max_age_micros),
                    stated.before_end.as_deref(),
                );
                let Some((used, cap, sends)) = *part else {
                    stated.cap.store(f64::INFINITY.to_bits(), SeqCst);
                    if !load_limits.counts_nothing(rule) || load_limits.needs_reports_to_hold() {
                        is |= uncounted_bit(at) | (was & (entries.every_level() * over_bit(at, 0)));
                    }
                    if rule.loads && report.is_none() {
                        is |= UNREPORTED;
                    }
                    continue;
                };
                if ready && rule.unbound(cap) && member.warned & (1 << at) == 0 {
                    member.warned |= 1 << at;
                    worker::warn_of_no_window(load_limits.name(), rule, worker.url());
                }
                if rule.reads_sends() {
                    let lowest = rule.marks(entries, entries.levels() - 1, cap).0;
                    rule.nears(load_limits.near(lowest, (used, sends)), &mut near);
                }
                stated.load.store(used.to_bits(), SeqCst);
                stated.sends.store(sends.to_bits(), SeqCst);
                stated.cap.store(cap.to_bits(), SeqCst);
            }
            // Publish only the minimum over all rules, before rechecking the tally.
            load.near.state(near);
            let mut freed_sized_room = false;
            for (at, ((rule, _), part)) in load_limits.readings(load).zip(&member.parts).enumerate()
            {
                let Some((used, cap, sends)) = *part else {
                    continue;
                };
                #[cfg(test)]
                tests::run_the_set_step();
                // What the host put on the worker is read behind the
                // stores: a pick or a send that read an earlier word of
                // them is read here, and the live `sent.in_flight` beside it.
                let on = load.on.read();
                let in_flight = if rule.terms.in_flight == 0.0 {
                    0
                } else {
                    let live = load.in_flight();
                    member.last_in_flight = live;
                    if since.unobservable {
                        since.last_unobservable_in_flight.store(live, SeqCst);
                    }
                    live
                };
                let added =
                    rule.weighed_units([on.0 as f64, on.1 as f64, on.2 as f64, in_flight as f64]);
                if ready && sized_pool && rule.reads_sends() && at < prev_parts.len() {
                    let new_total = used + added;
                    let more_room = match prev_parts[at] {
                        None => true,
                        Some((prev_used, prev_cap)) => {
                            let prev_total = prev_used
                                + rule.weighed_units([
                                    prev_on.0 as f64,
                                    prev_on.1 as f64,
                                    prev_on.2 as f64,
                                    prev_in_flight as f64,
                                ]);
                            cap - new_total > prev_cap - prev_total || new_total < prev_total
                        }
                    };
                    if more_room {
                        freed_sized_room = true;
                    }
                }
                for level in 0..entries.levels() {
                    let (over, back) = rule.marks(entries, level, cap);
                    let bit = over_bit(at, level);
                    let held = (used, sends);
                    let overloaded = if was & bit != 0 {
                        !load_limits.is_back((over, back), held, added, 0.0)
                    } else {
                        load_limits.reaches(over, held, added)
                    };
                    if overloaded {
                        is |= bit;
                    }
                }
            }
            if !ready {
                member.parts.fill(None);
            }
            let mut cleared = since.restated(was, is);
            load.restating.fetch_add(1, SeqCst);
            if load.rejudge.swap(false, SeqCst) {
                cleared |= since.rejudged();
            }
            if (cleared || (sized_pool && (wake_sized || freed_sized_room)))
                && load_limits.latch.load(SeqCst) & WAITS != 0
            {
                reopened_for_waiters = true;
            }
        }
        reopened_for_waiters
    }

    /// Whether the entry holds the object `worker`.
    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        Arc::ptr_eq(&self.worker, worker)
    }

    /// The object held, by its address ([`object`]).
    fn object(&self) -> *const () {
        object(&self.worker)
    }

    /// Takes the object `worker` in the place of the one held, in the same
    /// pools: its report is read anew.
    fn stand_as(&mut self, worker: &Arc<dyn Worker>, key: Key, wake: Option<&InFlightWake>) {
        let old = std::mem::replace(self, Self::of(worker));
        for member in old.of {
            member.since.gone();
            self.join(&member.load_limits, member.pool, key, wake);
        }
    }

    /// Joins `pool` of `load_limits` where the worker stands in it not
    /// yet: with no send counted since and no part in a load limit.
    fn join(
        &mut self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        (id, first): Key,
        wake: Option<&InFlightWake>,
    ) {
        let stands =
            |member: &Member| member.pool == pool && Arc::ptr_eq(&member.load_limits, load_limits);
        if !self.of.iter().any(stands) {
            let load = Arc::new(WorkerLoad {
                on: Tally::default(),
                sent: Tally::default(),
                over: AtomicU64::new(UNCOUNTED | UNREPORTED),
                stated: load_limits.unstated(),
                near: Tally::default(),
                restating: AtomicU32::new(0),
                live_worker: (pool == 0 && load_limits.reads_in_flight())
                    .then(|| Arc::downgrade(&self.worker)),
                unsent_in_flight: AtomicI64::new(0),
                tx_active: AtomicU32::new(0),
                tx_epoch: AtomicU64::new(0),
                rejudge: AtomicBool::new(false),
            });
            load.near.state((i64::MAX, i64::MAX, i64::MAX));
            load_limits.size_on(pool, (id, first), Some(&load));
            let reads_if = pool == 0 && load_limits.reads_in_flight();
            let runtime = reads_if.then(|| self.worker.runtime_state()).flatten();
            let unobservable = reads_if && runtime.is_none();
            let since = Arc::new(Since {
                load_limits: Arc::clone(load_limits),
                pool,
                worker: (id, first, self.ranks),
                memberships: AtomicUsize::new(1),
                load,
                unobservable,
                last_unobservable_in_flight: AtomicI64::new(0),
            });
            let observer = runtime.map(|runtime| {
                let obs: Arc<dyn WorkerLoadObserver> = Arc::new(InFlightMemberObserver {
                    since: Arc::downgrade(&since),
                    wake: wake.cloned(),
                });
                runtime.register_load_observer(obs)
            });
            if unobservable {
                load_limits.unobservable_joined();
            }
            self.of.push(Member {
                load_limits: Arc::clone(load_limits),
                pool,
                since,
                parts: load_limits.no_parts(),
                last_in_flight: 0,
                warned: 0,
                unobservable,
                _observer: observer,
            });
        }
    }

    /// Keeps the pools the worker still stands in by `stands`, and hands
    /// out its members of the pools it leaves.
    fn leaving(&mut self, stands: impl FnMut(&Member) -> bool) -> Vec<Member> {
        let (stay, leave) = self.of.drain(..).partition(stands);
        self.of = stay;
        leave
    }

    /// The previous thresholds may let through too much under the new share.
    fn new_share(&self) {
        for member in &self.of {
            if member.load_limits.hold.follows() {
                member.since.load.near.state((0, 0, 0));
            }
        }
    }

    fn add_usage(
        &self,
        limits: &Arc<LoadLimits>,
        at: usize,
        rule: &LoadLimitRule,
        held: &mut (f64, f64, u32),
    ) {
        for member in self
            .of
            .iter()
            .filter(|member| member.since.stands_in(limits, rule.pool))
        {
            if let Some(Some((used, cap, _))) = member.parts.get(at) {
                if rule.unbound(*cap) {
                    held.2 += 1;
                } else {
                    held.0 += used + rule.added_on(&member.since.load);
                    held.1 += cap;
                }
            }
        }
    }

    fn in_a_pool(&self) -> bool {
        !self.of.is_empty()
    }

    /// Each rank the object stands for, from `first`, beside its member in
    /// every pool it stands in: where a send to that rank is counted.
    fn senders(
        &self,
        (id, first): Key,
    ) -> impl Iterator<Item = ((WorkerId, u16), Arc<[Arc<Since>]>)> {
        let pools = self.of.iter().map(|member| {
            let memberships = &member.since.memberships;
            if memberships.load(Relaxed) != self.of.len() {
                memberships.store(self.of.len(), SeqCst);
            }
            Arc::clone(&member.since)
        });
        let pools: Arc<[_]> = pools.collect();
        let ranks = first..first.saturating_add(self.ranks);
        ranks.map(move |rank| ((id, rank), Arc::clone(&pools)))
    }
}

/// A list's workers, as the list holds them.
type Workers = Arc<[Arc<dyn Worker>]>;

/// A list that stands for a pool: named, not held, with the key of each
/// worker of it that stands in the pool, beside the worker's place in the
/// list.
type Listed = (Weak<[Arc<dyn Worker>]>, Box<[(u32, Key)]>);

/// The load limits of one admission and one model, with the lists that stand
/// for each of its pools.
#[derive(Debug)]
struct Known {
    admission: usize,
    model: Box<str>,
    load_limits: Arc<LoadLimits>,
    lists: [Vec<Listed>; POOLS],
    /// What the log last said of each load limit ([`LoadLimits::say`]).
    said: Box<[edges::Said]>,
}

/// A list joins under the same lock that guards publication.
#[derive(Debug, Default)]
struct Kept {
    latest: Option<Arc<LoadSnapshot>>,
    known: Vec<Known>,
    workers: FxHashMap<Key, Held>,
}

enum Update<'a> {
    Join(Option<&'a LoadSnapshot>),
    Publication,
    /// A report or a named value aged out: restate those workers alone.
    Refresh,
    Sweep,
}

/// What a send adds to, by the worker and the rank it went to: that
/// worker object's member in each pool it stands in ([`Since`]). A table
/// holds each member it names: a member that left is written under it
/// still, and no load limit counts it.
type Senders = FxHashMap<Key, Arc<[Arc<Since>]>>;

/// One admission that is on and states a load limit, as its document writes it.
#[derive(Debug)]
struct Admission {
    name: Box<str>,
    bands: (i32, i32),
    rules: Arc<[LoadLimitRule]>,
    hold: Hold,
    /// The count in force of a hold that follows the count of hosts, as
    /// a float's bits ([`Admitted::turn`]): what the load limits made
    /// later start at. Zero until a count is stated, and unread under a
    /// hold that states a number.
    part: AtomicU64,
    counts: ArcSwap<Counts>,
}

/// The limits of one admission that is on, in its list's order. A limit's
/// place there names it, in its series and across a pushed document.
#[derive(Debug)]
struct Limited {
    name: Box<str>,
    limits: Box<[Limit]>,
    /// Whether a limit of the list enforces ([`Limit::enforces`]): said
    /// once, where the list is turned on.
    enforces: bool,
    /// Whether a limit of the list states an amount of tokens
    /// ([`Limit::counts_tokens`]): said once, where the list is turned on.
    trues: bool,
    /// Whether a limit of the list states a kind's budget
    /// ([`Limit::counts_by_kind`]): said once, as the word above is.
    by_kind: bool,
    /// Whether a limit of the list states the budget of a part of the input
    /// ([`Limit::takes_estimate`]): said once, as the words above are.
    estimates: bool,
}

/// The admissions of a document that are on, and what the engine keeps of
/// their load limits and of their rate limits. An engine whose document
/// turns none on holds none of it.
#[derive(Debug)]
pub(crate) struct Admitted {
    /// The admissions that state a load limit.
    admissions: Vec<Admission>,
    /// For each binding, in the document's order, the admission it names
    /// where that one is on and states a load limit: its place in
    /// [`Self::admissions`].
    of_binding: Vec<Option<usize>>,
    /// The admissions that state a limit.
    limited: Vec<Limited>,
    /// For each binding, in the document's order, the admission it names
    /// where that one is on and states a limit: its place in
    /// [`Self::limited`].
    limited_of_binding: Vec<Option<usize>>,
    /// Whether a limit states an amount of tokens ([`Self::trues_up`]).
    trues: bool,
    /// The age past which a report is stale (`view.max_report_age_ms`).
    max_age_micros: u64,
    valid_through: AtomicU64,
    senders: ArcSwap<Senders>,
    kept: Mutex<Kept>,
    /// What stands until a request's lease ends it, by the key of each
    /// one's request: the part it booked ([`Admitted::record`]), and what
    /// the limits charged it ([`Admitted::charged`]).
    bookings: booked::Bookings,
    /// The document's signals, where a load limit names one
    /// ([`Self::name_signals`]): none where no load limit does.
    columns: Box<[SignalColumn]>,
    /// The admissions' own counts of sends, each with its pool
    /// ([`Self::untold_count`]): one for a pool and a pair of settings.
    untold: Vec<(usize, Arc<DispatchCredit>)>,
    /// Whether a load limit of an admission reads the tokens left to prefill
    /// ([`LoadLimitRule::left`]): said once, where the admission is turned on.
    sized: bool,
    /// Whether any load limit of an admission reads a `sent.` metric
    /// ([`LoadLimitRule::reads_sends`]): report-only load limits do not need
    /// send tracking on the dispatch path.
    reads_sends: bool,
    /// Whether any load limit of an admission reads `sent.in_flight`: extra
    /// guards on a single placement notify admission only when this holds.
    reads_in_flight: bool,
    /// The workers that a pool ever took of a list ([`Self::staffed`]), by
    /// their ids: a list's workers, or its cut where the admission's
    /// bindings hold their workers to labels. They are the ones a load limit
    /// reads a count of sends over, now or when its pool's next list is
    /// asked. A member whose list fell stays here: between two lists of
    /// its host a pool is that pool still. An id leaves at its removal, at
    /// its replacement and at a snapshot that names it no more
    /// ([`Self::membership`]), and the set goes on across a pushed document
    /// ([`Self::succeed`]).
    ///
    /// Under a document whose counts of sends serve load limits alone, a place
    /// whose list names none of them owes no send
    /// ([`Self::lists_one`]): no load limit reads it. A worker that enters a
    /// pool for the first time is read without the sends such places put
    /// on it, until a report of it states them.
    listed: ArcSwap<FxHashSet<WorkerId>>,
    /// The number of the last time [`Self::listed`] took a worker. Such a
    /// change stores the set first and adds one here behind it, both ahead
    /// of the restate that reads its members' counts of sends: a call that
    /// reads the new number reads the new set, and one that read the
    /// number before placed its request ahead of the entry. A worker that
    /// leaves the set moves no number.
    listed_born: AtomicU64,
    /// Whether an admission keeps a booking ([`Hold::keeps`]): said once,
    /// where the admission is turned on ([`Self::holds`]).
    keeps: bool,
    /// Whether the engine's host hears no load report: it asks a controller
    /// ([`Self::hear_no_report`]). The load limits made behind the word
    /// bear it from their making ([`Self::load_limits`]).
    hears_no_report: AtomicBool,
    /// Whether an admission that is on has a `share` of `auto` in a host
    /// that states no count of hosts ([`Self::stand_alone`]): such a host
    /// is one host alone, and the admission is built at the whole.
    alone: bool,
    /// Whether an admission's part follows the count of hosts that decide
    /// alone (`share: auto`): a limit of it ([`Limit::follows`]), or its
    /// hold ([`Hold::follows`]). Said once, where the admission is turned
    /// on.
    follows: bool,
    /// The count of hosts that the amounts of those admissions stand at
    /// ([`Self::turn`]): zero from the build on, while no count was
    /// stated. Stored behind a turn's other writes, and read by a host's
    /// question whether the engine still awaits a count
    /// ([`Self::awaits_hosts`]): a thread that reads the count reads
    /// those writes too.
    hosts: AtomicU32,
    first: OnceLock<FirstPass>,
    /// The clock's micros at the first turn that found no count, and how long the document
    /// has waited for one since ([`Self::waited_micros`]).
    waits: (AtomicU64, AtomicU64),
    /// The turns' own lock: one turn runs at a time ([`Self::turn`]).
    turning: Mutex<()>,
    /// Whether an order of tickets is owed a wake ([`Self::takes_owed`]):
    /// each load limits of the admissions say it here ([`LoadLimits::owe`]).
    owes: Arc<AtomicBool>,
    /// Wakeup callback handed in by `InProcess` so `WorkerRuntime` load
    /// observers wake waiting tickets immediately when any live guard drops.
    in_flight_wake: OnceLock<InFlightWake>,
}

impl Admitted {
    /// No admission yet, under a document of `bindings` bindings whose
    /// reports are stale past `max_age_micros`.
    pub(crate) fn new(bindings: usize, max_age_micros: u64) -> Self {
        Self {
            admissions: Vec::new(),
            of_binding: vec![None; bindings],
            limited: Vec::new(),
            limited_of_binding: vec![None; bindings],
            trues: false,
            max_age_micros,
            valid_through: AtomicU64::new(u64::MAX),
            senders: ArcSwap::default(),
            kept: Mutex::default(),
            bookings: booked::Bookings::default(),
            columns: Box::default(),
            untold: Vec::new(),
            sized: false,
            reads_sends: false,
            reads_in_flight: false,
            listed: ArcSwap::default(),
            listed_born: AtomicU64::new(0),
            keeps: false,
            hears_no_report: AtomicBool::new(false),
            alone: false,
            follows: false,
            hosts: AtomicU32::new(0),
            first: OnceLock::new(),
            waits: (AtomicU64::new(u64::MAX), AtomicU64::new(0)),
            turning: Mutex::default(),
            owes: Arc::default(),
            in_flight_wake: OnceLock::new(),
        }
    }

    /// Shares the host engine's wakeup callback with `sent.in_flight` member
    /// observers registered on worker runtimes.
    pub(crate) fn share_in_flight_wake(&self, id: usize, wake: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.in_flight_wake.set(InFlightWake { id, wake });
    }

    /// Whether a load limit of an admission reads the tokens left to
    /// prefill: the load limits then take a send by the holding its
    /// decision states ([`Self::sent_left`]). Under any other document a
    /// send reaches the load limits whole ([`Self::sent`]), and pays one
    /// test for this word where a count of its profile credits a remainder.
    pub(crate) const fn sized(&self) -> bool {
        self.sized
    }

    /// Whether any load limit of an admission reads a `sent.` metric.
    pub(crate) const fn reads_sends(&self) -> bool {
        self.reads_sends
    }

    /// Whether any load limit of an admission reads `sent.in_flight`.
    pub(crate) const fn reads_in_flight(&self) -> bool {
        self.reads_in_flight
    }

    /// The number of the last worker a pool took among those it ever took
    /// ([`Self::lists_one`]): a list's kept no holds while the number it
    /// was read under stands, and a kept yes asks no number. Sequentially
    /// consistent, as the add behind a change is.
    #[inline]
    pub(crate) fn listed_born(&self) -> u64 {
        self.listed_born.load(SeqCst)
    }

    /// Whether a pool ever took one of `ids`, the workers of a list that
    /// asks. A list that names none of them shares no worker with a pool a
    /// load limit counts, and its sends move no load limit.
    pub(crate) fn lists_one(&self, ids: &[WorkerId]) -> bool {
        let listed = self.listed.load();
        ids.iter().any(|id| listed.contains(id))
    }

    /// Takes `ids` among the workers a pool took: the members a list's
    /// first ask enters. The set is stored first and its number moved
    /// behind it, under the restates' lock, which its callers hold: a list
    /// that enters no new worker writes neither.
    fn list(&self, ids: impl Iterator<Item = WorkerId>) {
        let listed = self.listed.load_full();
        let new: Vec<WorkerId> = ids.filter(|id| !listed.contains(id)).collect();
        if new.is_empty() {
            return;
        }
        let mut next = FxHashSet::clone(&listed);
        next.extend(new);
        self.relist(next);
    }

    /// Stores the workers a pool took, with a worker more, and moves their
    /// number: the one write of the two, in that order.
    fn relist(&self, next: FxHashSet<WorkerId>) {
        self.listed.store(Arc::new(next));
        self.listed_born.fetch_add(1, SeqCst);
    }

    /// Turns on the limits of the admission `name`, in its list's order,
    /// for the bindings at `bindings`.
    pub(crate) fn limit(
        &mut self,
        name: &str,
        limits: Vec<Limit>,
        bindings: impl IntoIterator<Item = usize>,
    ) {
        for binding in bindings {
            if let Some(of) = self.limited_of_binding.get_mut(binding) {
                *of = Some(self.limited.len());
            }
        }
        let trues = limits.iter().any(Limit::counts_tokens);
        self.trues |= trues;
        self.follows |= limits.iter().any(Limit::follows);
        self.limited.push(Limited {
            name: name.into(),
            enforces: limits.iter().any(Limit::enforces),
            trues,
            by_kind: limits.iter().any(Limit::counts_by_kind),
            estimates: limits.iter().any(Limit::takes_estimate),
            limits: limits.into(),
        });
    }

    /// Whether a limit of an admission that is on states the budget of a
    /// part of the input ([`Limit::takes_estimate`]). A request of such a list
    /// is charged by the estimate of its cached part, where its decision
    /// takes one ([`Self::estimates_at`]).
    pub(crate) fn takes_estimates(&self) -> bool {
        self.limited.iter().any(|limited| limited.estimates)
    }

    /// Whether a limit of the admission at `place`, among those that state
    /// a limit ([`Self::limited_place_of`]), states the budget of an input
    /// kind ([`Limit::takes_estimate`]): what the limits' step reads of a
    /// list under a document that takes estimates, beside what it reads
    /// of every list ([`Self::kept_of`]). A list with no such limit
    /// charges a request's whole body as it did.
    pub(crate) fn estimates_at(&self, place: usize) -> bool {
        let limited = self.limited.get(place);
        limited.is_some_and(|limited| limited.estimates)
    }

    /// The limits of the admission the binding at `at` names, where that
    /// one is on and states a limit, whether one of them enforces
    /// ([`Limit::enforces`]), and the admission's name. The judge is
    /// handed that word ([`limits::judge`]): under a list where no limit
    /// enforces it skips the walk of the limits that enforce. The limits'
    /// step asks the file of tickets by the name, of a ticket that still
    /// waits (`Tickets::own_for`).
    pub(crate) fn limited_of(&self, at: u32) -> Option<(&[Limit], bool, &str)> {
        let limited = self.limited_of_binding.get(at as usize).copied();
        let limited = limited.flatten().and_then(|at| self.limited.get(at))?;
        Some((&limited.limits, limited.enforces, &limited.name))
    }

    /// The limits of the admission the binding at `at` names, where that
    /// one is on: none where it states none.
    pub(crate) fn limits_of(&self, at: u32) -> &[Limit] {
        self.limited_of(at).map_or(&[], |(limits, ..)| limits)
    }

    /// The place, among the admissions that state a limit, of the one the
    /// binding at `at` names: what the word of a charge names its limits
    /// by ([`Self::trued_at`]).
    pub(crate) fn limited_place_of(&self, at: u32) -> Option<usize> {
        self.limited_of_binding.get(at as usize).copied().flatten()
    }

    /// The limits of the admission at `place` among those that state a
    /// limit ([`Self::limited_place_of`]), none past the last of them, and
    /// whether one of them states a kind's budget: what a lease's end
    /// trues a request up by ([`limits::true_up`]). A list with no such
    /// limit reads the one number its limits count.
    pub(crate) fn trued_at(&self, place: usize) -> (&[Limit], bool) {
        match self.limited.get(place) {
            Some(limited) => (&limited.limits, limited.by_kind),
            None => (&[], false),
        }
    }

    /// What the limits' step that keeps the word of a charge reads of the
    /// admission the binding at `at` names, where that one is on and states
    /// a limit: its limits, whether one of them enforces
    /// ([`Self::limited_of`]), and its place among the admissions that
    /// state a limit ([`Self::limited_place_of`]) where it states a limit
    /// of tokens ([`Self::trues_at`]). An admission that states none has no
    /// place here: no limit charges its request a token, and the step
    /// keeps no word of it.
    pub(crate) fn kept_of(&self, at: u32) -> Option<(&[Limit], bool, Option<usize>)> {
        let place = self.limited_place_of(at)?;
        let limited = self.limited.get(place)?;
        let kept = limited.trues.then_some(place);
        Some((&limited.limits, limited.enforces, kept))
    }

    /// Whether a limit states an amount of tokens. Such a document trues a
    /// request up at its lease's end ([`limits::true_up`]): it takes that
    /// end and the lease's release, and keeps what each request was
    /// charged until then ([`Self::charged`]).
    pub(crate) const fn trues_up(&self) -> bool {
        self.trues
    }

    /// Whether the admission that the binding at `at` names states a limit
    /// of tokens: [`Self::trues_up`] of that one admission. A request of
    /// any other binding is charged no token, so no end trues it up: it
    /// keeps the road of a document that states no limit of tokens.
    pub(crate) fn trues_at(&self, at: u32) -> bool {
        let limited = self.limited_place_of(at);
        let limited = limited.and_then(|place| self.limited.get(place));
        limited.is_some_and(|limited| limited.trues)
    }

    /// Whether a load limit of the admission that the binding at `at` names
    /// reads the tokens left to prefill: [`Self::sized`] of that one
    /// admission. The load limits of any other binding size no request by
    /// its estimate ([`LoadLimits::sized`]).
    pub(crate) fn sized_at(&self, at: u32) -> bool {
        let named = self.of_binding(at);
        let of = named.and_then(|admission| self.admissions.get(admission));
        of.is_some_and(|of| of.rules.iter().any(|rule| rule.left.is_some()))
    }

    /// Whether the binding at `at` names an admission that is on: one that
    /// states a load limit, or one that states a rate limit.
    pub(crate) fn named_at(&self, at: u32) -> bool {
        self.of_binding(at).is_some() || !self.limits_of(at).is_empty()
    }

    /// Whether any binding names an admission with load limits.
    pub(crate) fn has_load_limits(&self) -> bool {
        !self.admissions.is_empty()
    }

    /// Whether a load limit of an admission reads `count`, a count of sends
    /// that its document's build made, as its count of whole sends
    /// ([`LoadLimitRule::sent`]). The count that a load limit's own term reads
    /// ([`LoadLimitRule::left`]) is not asked: it credits a remainder, and
    /// goes on across a push under its own settings alone.
    pub(crate) fn reads(&self, count: &Arc<DispatchCredit>) -> bool {
        let mut rules = self.admissions.iter().flat_map(|of| &*of.rules);
        let reads = |sent: &Arc<DispatchCredit>| Arc::ptr_eq(sent, count);
        rules.any(|rule| rule.sent.as_ref().is_some_and(reads))
    }

    /// The count that `standing`'s load limit read in the place of a load
    /// limit of this document that reads `count`: the load limit under the
    /// admission of the same name, on the same pool. `None` where
    /// `standing` states no such load limit that reads a count: the load
    /// limit is new at this push, and read none before it. Both are counts
    /// of whole sends, as [`Self::reads`] asks them.
    pub(crate) fn read_before<'a>(
        &self,
        standing: &'a Self,
        count: &Arc<DispatchCredit>,
    ) -> Option<&'a DispatchCredit> {
        let reads = |sent: &Arc<DispatchCredit>| Arc::ptr_eq(sent, count);
        let read = |rule: &&LoadLimitRule| rule.sent.as_ref().is_some_and(reads);
        self.admissions.iter().find_map(|own| {
            let mut stood = standing.admissions.iter();
            let stood = stood.find(|stood| stood.name == own.name)?;
            own.rules.iter().filter(read).find_map(|rule| {
                let mut before = stood.rules.iter().filter(|before| before.pool == rule.pool);
                before.find_map(|before| before.sent.as_deref())
            })
        })
    }

    /// Whether an admission states a limit: a request is then charged
    /// ahead of its judge and of its hold.
    pub(crate) fn has_limits(&self) -> bool {
        !self.limited.is_empty()
    }

    /// Whether a load limit of an admission reads the encoders' pool
    /// ([`LoadLimits::ENCODERS`]): a request that lends three lists then has
    /// its encoders' list asked its word, where the load limits of its own
    /// model read that pool ([`LoadLimits::reads_encoders`]).
    pub(crate) fn reads_encoders(&self) -> bool {
        let mut rules = self.admissions.iter().flat_map(|of| &*of.rules);
        rules.any(|rule| rule.pool == LoadLimits::ENCODERS)
    }

    /// Whether a limit counts by tenant: the document then reads each
    /// request's tenant.
    pub(crate) fn limits_by_tenant(&self) -> bool {
        let mut limits = self.limited.iter().flat_map(|limited| &*limited.limits);
        limits.any(|limit| limit.by() == RateLimitBy::Tenant)
    }

    /// The admissions' own count of the sends of `pool` beside `sent`, that
    /// side's count of sends, made at its first ask: the count a load limit of
    /// the pool reads beside that one ([`LoadLimitRule::untold`]). It takes the
    /// sends that count does not: those of picks a sessions rule keeps
    /// from the profile ([`Self::dispatched_untold`]). It is a count of
    /// that kind under the same two settings, and lets a send go as that
    /// count does: at a report sampled at or after the send, at the time
    /// limit, and with its row. It takes a send's end as that count
    /// does too ([`Self::untold_ended`]): under no time limit a load limit
    /// reads each of its sends until the send's request completes. It
    /// counts every send whole, whatever `sent` credits: no profile's
    /// stage named what such a send's worker holds.
    pub(crate) fn untold_count(
        &mut self,
        pool: usize,
        sent: &DispatchCredit,
    ) -> Arc<DispatchCredit> {
        let settings = SentSettings {
            uncached_floor: None,
            credits_text: false,
            ..sent.settings
        };
        let stands =
            |(of, count): &&(usize, Arc<DispatchCredit>)| *of == pool && count.settings == settings;
        if let Some((_, count)) = self.untold.iter().find(stands) {
            return Arc::clone(count);
        }
        let count = Arc::new(DispatchCredit::new(settings));
        self.untold.push((pool, Arc::clone(&count)));
        count
    }

    /// Turns on the admission `name`, which holds the bands `bands` under
    /// the load limits `rules` and by the words `hold`, for the bindings at
    /// `bindings`.
    pub(crate) fn admit(
        &mut self,
        name: &str,
        bands: (i32, i32),
        rules: Vec<LoadLimitRule>,
        hold: Hold,
        bindings: impl IntoIterator<Item = usize>,
    ) {
        for binding in bindings {
            if let Some(of) = self.of_binding.get_mut(binding) {
                *of = Some(self.admissions.len());
            }
        }
        self.sized |= rules.iter().any(|rule| rule.left.is_some());
        self.reads_sends |= rules.iter().any(LoadLimitRule::reads_sends);
        self.reads_in_flight |= rules.iter().any(|rule| rule.terms.in_flight != 0.0);
        self.keeps |= hold.keeps();
        self.follows |= hold.follows();
        self.admissions.push(Admission {
            name: name.into(),
            bands,
            rules: rules.into(),
            hold,
            part: AtomicU64::new(Hold::FOLLOWS.to_bits()),
            counts: ArcSwap::default(),
        });
    }

    /// Keeps `columns`, the document's signals, for the load limits that name
    /// one: each worker's named values are made under them, at its report
    /// ([`Held::read`]). They are the document's whole list. A column's
    /// number is its place in that list, and a row made under a shorter
    /// one holds no cell for a later signal. A document none of whose
    /// load limits names a signal keeps none, and no cell is made.
    ///
    /// The values come with the load reports, and no word here asks for
    /// them ([`Self::needs`]). The validator holds every admission with
    /// load limits to one load limit that counts the engine's own sends,
    /// and that load limit asks the reports: a load limit that names
    /// signals alone is fed beside it.
    pub(crate) fn name_signals(&mut self, columns: &[SignalColumn]) {
        self.columns = columns.into();
    }

    /// The admission the binding at `at` names, where it is on.
    pub(crate) fn of_binding(&self, at: u32) -> Option<usize> {
        *self.of_binding.get(at as usize)?
    }

    /// What the load limits ask of the engine's host, as a stage states its
    /// needs: the load reports, and each request's size. A report ends the
    /// sends before it, so a load limit that counts sends needs the reports
    /// though it may read none. A load limit that prices the sends by their
    /// tokens needs each request's size counted, and so does a rate limit of
    /// tokens, which charges that size. A load limit that reads the tokens left
    /// to prefill counts sends and prices them by their tokens.
    pub(crate) fn needs(&self) -> (bool, bool) {
        let mut rules = self.admissions.iter().flat_map(|a| a.rules.iter());
        let sizes = rules.any(|rule| rule.terms.sizes_sends() || rule.left.is_some());
        let mut limits = self.limited.iter().flat_map(|limited| &*limited.limits);
        (
            self.has_load_limits(),
            sizes || limits.any(Limit::counts_tokens),
        )
    }

    /// The longest wait of `admission` (a queue's `timeout_ms`), where it holds
    /// requests of the band `priority` under `enforce`: the word of the
    /// band's entry, or the hold's own for a band that no
    /// entry names. `None` for any other band or mode, and for a place that
    /// holds no admission. Read off the document's own table: no load limit
    /// is made for it, and no lock taken ([`Self::load_limits`]).
    #[cfg(feature = "follower")]
    pub(crate) fn held_wait(&self, admission: usize, priority: i32) -> Option<Duration> {
        let of = self.admissions.get(admission)?;
        let holds = of.hold.enforce && of.bands.0 <= priority && priority <= of.bands.1;
        let own = of.hold.entries.of_band(priority);
        let wait = own.map_or(of.hold.queue_timeout_ms, |entry| entry.queue_timeout_ms);
        holds.then(|| Duration::from_millis(wait.into()))
    }

    /// What a host's file of tickets reads of `admission`: its name in
    /// the document, and what the document says of the requests it holds.
    /// `None` for a place that holds no admission. Read off the
    /// document's own table, as [`Self::held_wait`] is: no load limit is
    /// made for it, and no lock taken ([`Self::load_limits`]).
    #[cfg(feature = "follower")]
    pub(crate) fn hold_of(&self, admission: usize) -> Option<(&str, Hold)> {
        let of = self.admissions.get(admission)?;
        Some((&*of.name, of.hold))
    }

    /// Counts `judged` for a request of the band `priority` that
    /// `admission` answered by that table alone: a ticket of a host's
    /// own, or the shed that stands in its place at the cap and behind
    /// the close. The count is the one the admission's load limits count
    /// on ([`LoadLimits::count`]). A place that holds no admission counts
    /// nothing.
    #[cfg(feature = "follower")]
    pub(crate) fn judged(&self, admission: usize, priority: i32, judged: Judged) {
        if let Some(of) = self.admissions.get(admission) {
            of.counts.load().count(priority, judged);
        }
    }

    /// The engine's host hears no load report: it asks a controller, and a
    /// controller alone hears them. A load limit that reads a report then
    /// counts no worker for as long as its spec stands, so it counts
    /// nothing here. No series shows it ([`Self::uses_told`]), no turn of
    /// it is said ([`LoadLimits::edges`]), and it holds no request that
    /// states no ticket (`hold::step`). The load limits made so far are
    /// told, and those made later bear the word ([`Self::load_limits`]). A
    /// second call changes nothing.
    pub(crate) fn hear_no_report(&self) {
        let mut kept = self.kept.lock();
        if self.hears_no_report.swap(true, Relaxed) {
            return;
        }
        for known in &kept.known {
            known.load_limits.hear_no_report();
        }
        for held in kept.workers.values_mut() {
            held.forget_report();
        }
        self.valid_through.store(0, Release);
    }

    /// Whether `admission` holds requests of some band in a queue.
    pub(crate) fn schedules(&self, admission: usize) -> bool {
        self.admissions
            .get(admission)
            .is_some_and(|of| of.bands.0 <= of.bands.1)
    }

    /// The load limits of `admission` for `model`, made at the model's first
    /// ask: an admission keeps its load limits' counts for each model.
    pub(crate) fn load_limits(&self, admission: usize, model: &str) -> Option<Arc<LoadLimits>> {
        let of = self.admissions.get(admission)?;
        let mut kept = self.kept.lock();
        let named = |known: &&Known| known.admission == admission && *known.model == *model;
        if let Some(known) = kept.known.iter().find(named) {
            return Some(Arc::clone(&known.load_limits));
        }
        let counts = of.counts.load_full();
        let made = |own: &Weak<LoadLimits>| {
            LoadLimits::new(
                &of.name,
                of.bands,
                &of.rules,
                of.hold,
                (
                    &counts,
                    &self.owes,
                    self.first.get_or_init(FirstPass::default),
                ),
                (model, own),
            )
        };
        let load_limits = Arc::new_cyclic(made);
        // Under a host that hears no load report they bear the word from
        // their making: their first restate says no turn of a load limit
        // that reads one.
        if self.hears_no_report.load(Relaxed) {
            load_limits.hear_no_report();
        }
        // Under a hold that follows the count of hosts they start at the
        // part in force: a turn holds the lock held here, so none is
        // missed between the read and the entry below.
        if of.hold.follows() {
            load_limits.share_among(of.part.load(Relaxed));
        }
        kept.known.push(Known {
            admission,
            model: model.into(),
            load_limits: Arc::clone(&load_limits),
            lists: Default::default(),
            said: vec![edges::Said::default(); of.rules.len()].into(),
        });
        Some(load_limits)
    }

    /// A list's first request adds its workers and ids beside the pool's
    /// other standing lists. It sees each worker's latest publication across
    /// the request, the admission task and the pool.
    ///
    /// Only workers matching the binding's labels contribute reports and
    /// sends. `cut` gives their positions in ascending order, or `None`
    /// for the whole list.
    pub(crate) fn staffed(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        (workers, ids, cut): (&Workers, &[WorkerId], Option<&[u32]>),
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let mut kept = self.kept.lock();
        let Kept {
            known,
            workers: held,
            ..
        } = &mut *kept;
        let Some(known) = known
            .iter_mut()
            .find(|known| Arc::ptr_eq(&known.load_limits, load_limits))
        else {
            return false;
        };
        let ranks = workers
            .iter()
            .map(|worker| stated_rank(&worker.metadata().spec));
        let of_the_cut = |place: &u32| cut.is_none_or(|cut| cut.binary_search(place).is_ok());
        let keys = (0..).zip(ids.iter().copied().zip(ranks));
        let listed = keys.zip(workers.iter());
        let members: Vec<_> = listed.filter(|((place, _), _)| of_the_cut(place)).collect();
        let keys: Box<[(u32, Key)]> = members.iter().map(|(key, _)| *key).collect();
        let wake = self.in_flight_wake.get();
        for ((_, key), worker) in members {
            let held = held.entry(key).or_insert_with(|| Held::of(worker));
            if !held.holds(worker) {
                // The address registered again: the list asked last holds
                // the object that stands, and its report is read anew. A
                // list asked behind its successor holds it only while it
                // stands: a whole pass gives the entry of a list that fell
                // the object a standing list names.
                held.stand_as(worker, key, wake);
            }
            held.join(load_limits, pool, key, wake);
        }
        // The pool's members are listed ahead of the pass that reads their
        // counts of sends: a place over a list that names one of them
        // owes its send from the next number on ([`Self::lists_one`]).
        self.list(keys.iter().map(|(_, (id, _))| *id));
        // An empty list is lent with a cell of its request's own, so each
        // request asks it anew: one entry of it stands, however many ask.
        let listed = Arc::downgrade(workers);
        let standing = &mut known.lists[pool];
        if !keys.is_empty() || !standing.iter().any(|(list, _)| list.ptr_eq(&listed)) {
            standing.push((listed, keys));
        }
        self.restated(&mut kept, Update::Join(loads), clock, now)
    }

    /// Rechecks every first-pool `sent.in_flight` member of `load_limits`
    /// whose worker has no `WorkerRuntime` load observer, serialized under
    /// `self.kept` with restates through publication of both counts and
    /// `load_limits.latch` (only called when `load_limits.needs_unobservable_recheck()`
    /// is true; zero cost for `BasicWorker`s). When a prior unwind marked
    /// capacity stale (`unobservable_stale != 0`), also rejudges every
    /// observable member of `load_limits` before clearing the stale generation
    /// so rolled-back picks on observable workers in mixed pools reopen
    /// immediately. Returns whether this recheck reopened capacity (cleared an
    /// overload mark, flushed restored room, recovered from a stale refresh, or
    /// observed a load drop on a sized pool with waiting tickets).
    pub(crate) fn recheck_unobservable_in_flight(&self, load_limits: &LoadLimits) -> bool {
        #[cfg(test)]
        run_the_unobservable_recheck_step(self.kept.is_locked());
        let _kept = self.kept.lock();
        let stale_gen = load_limits.unobservable_stale_gen();
        let mut reopened = false;
        for members in self.senders.load().values() {
            for since in &**members {
                if !std::ptr::eq(&*since.load_limits, load_limits) {
                    continue;
                }
                if since.unobservable {
                    reopened |= since.recheck_unobservable();
                } else if stale_gen != 0 {
                    reopened |= since.rejudged();
                }
            }
        }
        if stale_gen != 0 && load_limits.clear_unobservable_stale(stale_gen) {
            reopened = true;
        }
        reopened
    }

    /// A new sample, a withdrawal or an expired measurement changes the count.
    pub(crate) fn reported(&self, loads: &Arc<LoadSnapshot>, clock: &DecisionClock, now: Instant) {
        let mut kept = self.kept.lock();
        kept.latest = self.has_load_limits().then(|| Arc::clone(loads));
        let _ = self.restated(&mut kept, Update::Publication, clock, now);
    }

    /// The upkeep's pass, once a second: every worker is restated, so a
    /// worker whose report grew stale, or that turned not ready, is counted
    /// no more. A worker no standing list names leaves its pool here.
    ///
    /// The limits' pass follows, outside the restates' lock: each limit
    /// drops the counters that have filled again, and says once why it
    /// passed a request uncounted ([`Limit::sweep`], [`Limit::say`]).
    ///
    /// Each list of the requests that an arrival may put out drops its
    /// ended entries behind the restates ([`put_out::List::sweep`]): a
    /// list that no listing comes to holds none past this pass.
    pub(crate) fn swept(&self, clock: &DecisionClock, now: Instant) {
        {
            let mut kept = self.kept.lock();
            let _ = self.restated(&mut kept, Update::Sweep, clock, now);
            for known in &kept.known {
                known.load_limits.sweep_put_out();
            }
        }
        let now_micros = clock.micros(now);
        for limited in &self.limited {
            for (place, limit) in limited.limits.iter().enumerate() {
                limit.sweep(now_micros);
                limit.say(&limited.name, place);
            }
        }
    }

    /// Says that an admission of the document has a `share` of `auto` in
    /// a host that states no count of hosts: the validator says it where
    /// it builds such an admission at the whole ([`Self::alone`]).
    pub(crate) fn stand_alone(&mut self) {
        self.alone = true;
    }

    /// Whether an admission that is on has a `share` of `auto` in a host
    /// that states no count of hosts. Such a host is one host alone and
    /// takes the whole of each amount, and the engine says so in one line
    /// at the document's start.
    pub(crate) fn alone(&self) -> bool {
        self.alone
    }

    /// Called before the document can answer its first request, including on a reload.
    pub(crate) fn share_first(&self, first: &FirstPass) {
        if self.follows {
            self.first.get_or_init(|| first.clone());
        }
    }

    /// Whether an admission's part follows the count of hosts that decide
    /// alone (`share: auto`) and its amounts stand at no count yet: each
    /// reads a share of 0 until the engine's first turn ([`Self::turn`]).
    /// `false` from that turn on, and for a document none of whose
    /// admissions follows.
    pub(crate) fn awaits_hosts(&self) -> bool {
        self.follows && self.hosts.load(Acquire) == 0
    }

    /// A positive count divides each worker's room and each rate limit's budget.
    /// Until then the gateway may pass one request under its auto load limits.
    /// Settle the rate limits before locking the workers. Invalidate the old
    /// thresholds before publishing the new shares. The sweep rebuilds them.
    pub(crate) fn turn(&self, stated: impl Fn() -> u32, clock: &DecisionClock, now: Instant) {
        let stands = |hosts: u32| hosts == 0 || self.hosts.load(Relaxed) == hosts;
        if !self.follows {
            return;
        }
        if self.hosts.load(Relaxed) == 0 {
            let at = clock.micros(now);
            let from = self.waits.0.fetch_min(at, Relaxed).min(at);
            self.waits.1.fetch_max(at - from, Relaxed);
        }
        if stands(stated()) {
            return;
        }
        let _turning = self.turning.lock();
        let hosts = stated();
        if stands(hosts) {
            return;
        }
        let now_micros = clock.micros(now);
        for limited in &self.limited {
            for limit in &limited.limits {
                limit.turn(hosts, now_micros);
            }
        }
        // The count itself, as a hold's word of its part.
        let among = f64::from(hosts).to_bits();
        {
            let kept = self.kept.lock();
            // Invalidate before changing the share. The following sweep installs new bounds.
            for worker in kept.workers.values() {
                worker.new_share();
            }
            for (at, of) in self.admissions.iter().enumerate() {
                if !of.hold.follows() {
                    continue;
                }
                of.part.store(among, Relaxed);
                let made = kept.known.iter().filter(|known| known.admission == at);
                for known in made {
                    known.load_limits.share_among(among);
                }
            }
        }
        self.hosts.store(hosts, Release);
    }

    /// How long the document waited for its first count of hosts, or has waited so far, as
    /// its turns measured it: zero where it never waited.
    pub(crate) fn waited_micros(&self) -> u64 {
        self.waits.1.load(Relaxed)
    }

    /// The count of hosts that the amounts of the admissions that follow
    /// one stand at ([`Self::turn`]): zero until a turn.
    #[cfg(test)]
    pub(crate) fn hosts(&self) -> u32 {
        self.hosts.load(Relaxed)
    }

    /// Settles the counters of every limit at `now`, each by its limit's
    /// own amounts ([`Limit::settle`]). The engine calls it on the
    /// standing document's admissions where it applies the next document,
    /// as its last step ahead of the swap: the next document's limits
    /// take these counters over ([`Self::succeed`]), and their amounts
    /// pay the time behind `now` alone.
    pub(crate) fn settle(&self, clock: &DecisionClock, now: Instant) {
        let now_micros = clock.micros(now);
        for limited in &self.limited {
            for limit in &limited.limits {
                limit.settle(now_micros);
            }
        }
    }

    /// A whole pass settles membership first. Other passes apply updates and expiries.
    /// Returns whether any worker reopened for waiting tickets (including deferred
    /// guard-release rechecks drained during restate).
    fn restated(
        &self,
        kept: &mut Kept,
        update: Update<'_>,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let now_micros = clock.micros(now);
        let (known, workers) = (&mut kept.known, &mut kept.workers);
        let latest = kept.latest.as_deref();
        let (whole, given, published) = match update {
            Update::Join(loads) => (true, loads, latest),
            Update::Publication => (false, None, latest),
            Update::Refresh => (false, None, None),
            Update::Sweep => (true, None, None),
        };
        if whole {
            // Each pool's workers: those of its lists that still stand.
            let mut standing = FxHashSet::default();
            for (at, known) in known.iter_mut().enumerate() {
                // Load limits no request asked yet: no list of theirs stands,
                // and none ever did. A ticket that waits across a pushed
                // document stands on such load limits.
                let mut every = known.lists.iter().flatten();
                let listed = every.any(|(list, _)| list.strong_count() != 0);
                let unasked = !listed && known.load_limits.never_listed();
                for (pool, lists) in known.lists.iter_mut().enumerate() {
                    lists.retain(|(list, _)| list.strong_count() != 0);
                    let keys = lists.iter().flat_map(|(_, keys)| keys.iter());
                    let before = standing.len();
                    standing.extend(keys.map(|(_, key)| (at, pool, *key)));
                    let stand = (!lists.is_empty()).then(|| standing.len() - before);
                    known.load_limits.staff(pool, stand, unasked);
                }
            }
            let at_of = |load_limits: &Arc<LoadLimits>| {
                let mut known = known.iter();
                known.position(|known| Arc::ptr_eq(&known.load_limits, load_limits))
            };
            // The lists that stand, and every object one of them names: the
            // workers that stand in its pool, each at its place. An object
            // that a list holds outside its cut is none of them, so such a
            // list keeps no entry on it.
            let lists = known.iter().flat_map(|known| known.lists.iter().flatten());
            let alive: Vec<_> = lists
                .filter_map(|(list, keys)| Some((list.upgrade()?, keys)))
                .collect();
            let objects = alive.iter().flat_map(|(list, keys)| {
                let places = keys.iter().map(|(place, _)| *place as usize);
                places.filter_map(move |place| list.get(place)).map(object)
            });
            let named: FxHashSet<_> = objects.collect();
            for (key, held) in workers.iter_mut() {
                let stands = |member: &Member| {
                    let at = at_of(&member.load_limits);
                    at.is_some_and(|at| standing.contains(&(at, member.pool, *key)))
                };
                let leave = held.leaving(stands);
                if !named.contains(&held.object()) {
                    // The address registered again and the list of the
                    // object held here fell: the entry takes the object a
                    // list that stands names, and reads its report anew.
                    let stands = alive.iter().find_map(|(list, keys)| {
                        let (at, _) = keys.iter().find(|(_, named)| named == key)?;
                        list.get(*at as usize)
                    });
                    if let Some(stands) = stands {
                        held.stand_as(stands, *key, self.in_flight_wake.get());
                    }
                }
                // A member that leaves is counted by no load limit from
                // here on. A pick or a send that holds it from before this
                // pass writes its tallies still, and moves no count.
                for member in leave {
                    member.since.gone();
                }
            }
            workers.retain(|_, held| held.in_a_pool());
            // A send names the rank it went to: each rank an object stands
            // for leads to the object's pools.
            let mut senders = Senders::default();
            for (key, held) in workers.iter() {
                senders.extend(held.senders(*key));
            }
            // The hand-over of a send against a worker that joins: this
            // store and each member's read of the count of sends, at its
            // restate below, against a send's write of that count and its
            // read of this table ([`Self::sent`]). The four are sequentially
            // consistent: the swap's own two on this table, and the count's
            // two on its held word. So a send that the member's first part
            // misses reads the table that names the member.
            self.senders.store(Arc::new(senders));
        }
        let (given, published) = if self.hears_no_report.load(Relaxed) {
            (None, None)
        } else {
            (given, published)
        };
        let mut through = u64::MAX;
        let mut reopened = false;
        let stale_gens: Vec<u64> = if whole
            && known
                .iter()
                .any(|k| k.load_limits.unobservable_stale_gen() != 0)
        {
            known
                .iter()
                .map(|k| k.load_limits.unobservable_stale_gen())
                .collect()
        } else {
            Vec::new()
        };
        for (key, held) in workers.iter_mut() {
            let new = held.read(given, published, clock, &self.columns);
            let (until, woke) = held.refresh_until(
                *key,
                now_micros,
                self.max_age_micros,
                &self.columns,
                new || whole,
            );
            through = through.min(until);
            reopened |= woke;
        }
        for (known, stale_gen) in known.iter().zip(stale_gens) {
            if stale_gen != 0 && known.load_limits.clear_unobservable_stale(stale_gen) {
                reopened = true;
            }
        }
        self.latched(known);
        self.valid_through.store(through, Release);
        reopened | self.takes_owed()
    }

    /// Where every restate ends: each load limits' latch is set by the
    /// counts as they stand, and a load limit's turn is said. It is said
    /// under the restates' lock, so its turns reach the log in order.
    fn latched(&self, known: &mut [Known]) {
        for known in known {
            known.load_limits.latched();
            if let Some(admission) = self.admissions.get(known.admission) {
                let (load_limits, said) = (&known.load_limits, &mut known.said);
                load_limits.say(said, &admission.name, &known.model);
            }
        }
    }

    /// Restates the workers that `went` names and no other: a single names one
    /// worker, and a pair its two.
    ///
    /// Called on three paths:
    /// 1. At the end of a request that an arrival put out, so the waiting
    ///    ticket sees the vacated worker before taking its turn.
    /// 2. On a normal guard drop for a listed `sent.in_flight` request, so
    ///    releasing a guard reopens capacity without waiting for the next
    ///    report or sweep.
    /// 3. Via [`Self::restated_of_added`] when an extra guard (2..N) is
    ///    registered on an already-sent `sent.in_flight` single placement
    ///    (such as a multi-guard batch), reconciling `worker.load()`
    ///    idempotently against any intervening load report and waking
    ///    sized-pool waiters only when an overload bit cleared or a sized pool
    ///    gained room (never for the added load alone).
    ///
    /// A dropped `Placed::ahead` guard and a single's end need no restate:
    /// they rejudge the worker's live `sent.in_flight` members at once
    /// ([`Self::rejudge_in_flight`]).
    ///
    /// Takes the restates lock (`self.kept`) and releases it ahead of the
    /// tickets lock, matching reports and the upkeep pass so none of them hold
    /// both.
    #[inline(never)]
    #[must_use]
    pub(crate) fn restated_of(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        self.restated_of_with(went, clock, now, true)
    }

    /// [`Self::restated_of`] for an added `sent.in_flight` guard: reports a
    /// waiter wake only where an overload bit cleared or a sized pool gained
    /// room (completed dispatch credits drained), never for the added load
    /// alone.
    #[inline(never)]
    #[must_use]
    pub(crate) fn restated_of_added(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        self.restated_of_with(went, clock, now, false)
    }

    fn restated_of_with(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
        wake_sized: bool,
    ) -> bool {
        let now_micros = clock.micros(now);
        let decode = went.pair.map(|pair| (pair.decode_id, pair.decode_dp_rank));
        let mut kept = self.kept.lock();
        let Kept { known, workers, .. } = &mut *kept;
        let mut reopened_for_waiters = false;
        for (id, rank) in [Some((went.id, went.dp_rank)), decode]
            .into_iter()
            .flatten()
        {
            // An object stands for its ranks from its first, and a send
            // names one of them: the worker's keys up to that rank are
            // read, and no other worker's entry is.
            for first in 0..=rank {
                let key = (id, first);
                let covers = |held: &&mut Held| rank - first < held.ranks;
                if let Some(held) = workers.get_mut(&key).filter(covers) {
                    reopened_for_waiters |=
                        held.restate(key, now_micros, self.max_age_micros, wake_sized);
                }
            }
        }
        self.latched(known);
        drop(kept);
        reopened_for_waiters | self.takes_owed()
    }

    /// Counts one send to the rank `rank` of `worker`: its part goes on
    /// that worker's member in each pool the object stands in, and each is
    /// judged by it ([`Since::sent`]). A worker no load limit counts adds
    /// nothing. The table read here is held until the adds are done: a
    /// member it names may leave meanwhile, and no load limit counts what
    /// is written of it then.
    pub(crate) fn sent(&self, worker: WorkerId, rank: u16, part: Part) {
        self.sent_as(worker, rank, part, None, None);
    }

    /// [`Self::sent`] for a send whose decision states that its worker
    /// holds `held` tokens of the prompt: the engine counts a send so
    /// where one of its counts credits a remainder. Load limits that read the
    /// tokens left to prefill take the send at them too, by the rule and
    /// the floor of the count they read ([`LoadLimits::left`]): what that count
    /// states of the send at its worker's next restate. A send that
    /// states no holding counts whole there, as in that count.
    pub(crate) fn sent_left(&self, worker: WorkerId, rank: u16, part: Part, held: u32) {
        self.sent_as(worker, rank, part, Some(held), None);
    }

    /// [`Self::sent`] or [`Self::sent_left`] for a send whose request's
    /// part stood on `booked` already, one member of the worker
    /// ([`Self::sent_booked`]): every other member of the worker takes the
    /// send. Out of line: a worker that one load limits' pool counts has
    /// no other member, and its send runs none of this.
    #[cold]
    #[inline(never)]
    fn sent_beside(
        &self,
        (worker, rank): (WorkerId, u16),
        part: Part,
        held: Option<u32>,
        booked: &Arc<Since>,
    ) {
        self.sent_as(worker, rank, part, held, Some(booked));
    }

    /// The one body of [`Self::sent`], [`Self::sent_left`] and
    /// [`Self::sent_beside`], built once for each: a send with no word of
    /// a holding moves its member's two counts of requests and of tokens,
    /// and no third. `but` is the one member that the send passes over.
    /// A send's tokens count as a count of sends holds them ([`SendSize`]),
    /// so a restate takes back what was added here, and a put-out
    /// listing's credit matches it.
    #[inline(always)]
    fn sent_as(
        &self,
        worker: WorkerId,
        rank: u16,
        part: Part,
        held: Option<u32>,
        but: Option<&Arc<Since>>,
    ) {
        if let Some(pools) = self.senders.load().get(&(worker, rank)) {
            let part = Part {
                tokens: SendSize::stated(part.tokens).tokens(),
                ..part
            };
            // A case's step runs here, between the table's read and the adds.
            #[cfg(test)]
            tests::run_the_set_step();
            for since in &**pools {
                if but.is_some_and(|but| Arc::ptr_eq(but, since)) {
                    continue;
                }
                since.sent(part, since.left_of(part, held));
            }
        }
    }

    /// Counts the dispatch of a side that no count of sends takes: one its
    /// sessions rule keeps from the profile
    /// ([`stages_hear`](crate::engine::lease_events::stages_hear)). Each of
    /// the admissions' own counts of the side's pool takes it once, as each
    /// count of sends takes a send its stages hear. Its caller puts the
    /// send on its worker's member behind this ([`Self::sent`]): a restate
    /// takes the member's sends first and reads the counts second, so it
    /// finds the send in one of the two.
    ///
    /// A send under a lease of a generation the count takes no end of
    /// is born ended there, as it is in a count of sends
    /// ([`DispatchCredit::ahead`]): it was decided ahead of the push
    /// that started the count's ends, and a load limit reads nothing of it.
    /// No copy of an own count is told on, so its words name no
    /// teller: none is handed to an heir.
    pub(crate) fn dispatched_untold(
        &self,
        lease: &crate::tracking::Lease,
        target: &crate::engine::Target,
        side: crate::tracking::Side,
        since_decision_micros: u32,
        present: &impl Fn() -> bool,
    ) {
        let pool = usize::from(side == crate::tracking::Side::Decode);
        let since = since_decision_micros;
        for (_, count) in self.untold.iter().filter(|(of, _)| *of == pool) {
            if count.ahead(lease) {
                count.dispatched_from::<true>((0, 0), lease, target, side, since, present);
            } else {
                count.dispatched(lease, target, side, since, present);
            }
        }
    }

    /// The end of a send that [`Self::dispatched_untold`] counted: the
    /// send of the side `side` under `lease`, to the worker and the
    /// rank `went`. Each of the admissions' own counts of the side's
    /// pool takes the end as a count of sends takes one
    /// ([`DispatchCredit::send_ended`]), by the size it took: the send
    /// whole. The other pool's counts hear nothing of it, and no heir
    /// does: the end names no teller, as the send named none.
    pub(crate) fn untold_ended(
        &self,
        lease: &crate::tracking::Lease,
        went: (WorkerId, u16),
        side: crate::tracking::Side,
    ) {
        let pool = usize::from(side == crate::tracking::Side::Decode);
        for (_, count) in self.untold.iter().filter(|(of, _)| *of == pool) {
            count.send_ended(0, went, lease, side, 0);
        }
    }

    /// The admissions' own counts hear a change of membership, as the
    /// counts of sends do: a row that leaves takes its sends with it.
    pub(crate) fn membership(&self, change: &crate::tracking::Membership<'_>) {
        for (_, count) in &self.untold {
            count.membership(change);
        }
        self.unlisted(change);
    }

    /// The workers a pool took hear a change of membership: an id that is
    /// removed or replaced leaves them, and a snapshot keeps its own ids
    /// alone, as a count of sends forgets such a worker's ranks. A worker
    /// that registers under an id that left is listed again where a pool
    /// takes it of its next list. Each write of the set is under the
    /// restates' lock. The set's number stands: a worker that leaves turns
    /// no list's kept no into a yes.
    ///
    /// A change that can take no id from the set returns ahead of the
    /// lock: every other kind of change, a removed or replaced id that no
    /// pool took (one lookup in the set as it stands) and a snapshot over
    /// an empty set. A pool that takes such an id behind the lookup lists
    /// it as it would behind the whole change. A snapshot is tested
    /// against a sorted copy of its ids: rare, so a sorted copy is cheaper
    /// than a scan of the snapshot for each listed worker.
    fn unlisted(&self, change: &crate::tracking::Membership<'_>) {
        use crate::tracking::Membership;
        match change {
            Membership::Removed(gone) | Membership::Replaced { old: gone, .. } => {
                if !self.listed.load().contains(gone) {
                    return;
                }
                let _kept = self.kept.lock();
                let listed = self.listed.load_full();
                if listed.contains(gone) {
                    let mut left = FxHashSet::clone(&listed);
                    left.remove(gone);
                    self.listed.store(Arc::new(left));
                }
            }
            Membership::Snapshot(ids) => {
                if self.listed.load().is_empty() {
                    return;
                }
                let mut sorted: Vec<u64> = ids.iter().map(|id| id.0).collect();
                sorted.sort_unstable();
                let stays = |id: &WorkerId| sorted.binary_search(&id.0).is_ok();
                let _kept = self.kept.lock();
                let listed = self.listed.load_full();
                if !listed.iter().all(stays) {
                    let left: FxHashSet<WorkerId> = listed.iter().copied().filter(stays).collect();
                    self.listed.store(Arc::new(left));
                }
            }
            Membership::Added(_)
            | Membership::Relabelled(_)
            | Membership::Resized(_)
            | Membership::Left { .. } => {}
        }
    }

    /// Goes on from the counts of `standing`, the engine this one takes
    /// the place of: an admission whose name stands there counts into that
    /// one's cells. So a request judged under either engine is in the one
    /// count, and no read of it goes down. Called ahead of this engine's
    /// first decision: its load limits take the cells at their making.
    ///
    /// A limit goes on from the limit at its place in the list of the
    /// admission of its name, where that one counts by the same key
    /// ([`Limit::succeed`]): what a tenant spent under the standing
    /// document is spent under this one, as the standing limits settled
    /// it at the push ([`Self::settle`]).
    ///
    /// The admissions' own counts of sends go on apart, at the
    /// engine's own call ([`Self::succeed_untold`]): they go on behind
    /// an engine that holds no admission too.
    pub(crate) fn succeed(&self, standing: &Self) {
        for own in &self.admissions {
            let mut stood = standing.admissions.iter();
            let Some(stood) = stood.find(|stood| stood.name == own.name) else {
                continue;
            };
            own.counts.store(stood.counts.load_full());
        }
        for own in &self.limited {
            let mut stood = standing.limited.iter();
            let Some(stood) = stood.find(|stood| stood.name == own.name) else {
                continue;
            };
            for (own, stood) in own.limits.iter().zip(stood.limits.iter()) {
                own.succeed(stood);
            }
        }
        // The workers the standing pools took go on too, as the counts of
        // sends do: a pushed document that names the same pools enters
        // nobody anew, and a place owes its sends for them from this
        // engine's first decision. A worker that a standing pool takes
        // behind this read is entered by its pool's first request under
        // this engine, as a worker that registers is.
        let stood = standing.listed.load_full();
        if !stood.is_empty() {
            let _kept = self.kept.lock();
            self.relist(FxHashSet::clone(&stood));
        }
    }

    /// The admissions' own counts of sends go on from those of
    /// `standing`, each as a count of sends that an engine keeps does
    /// (`Engine::keep_from`). One under the two settings of a standing
    /// count of its pool reads and writes that count's entries from here
    /// on ([`DispatchCredit::follow`]). So a kept pick told to either
    /// engine lands in the one set of them, and a rank first heard
    /// later stands once. The end of a send finds the row that counted
    /// it. The count follows the count the standing one follows, where
    /// that one follows ([`DispatchCredit::leader`]): no chain grows.
    /// One that finds none takes a copy of the sends that pool's
    /// standing counts hold. A push runs this twice, as it runs the
    /// counts of sends' part: where the engine takes over, and once
    /// more as its last step ([`Engine::succeed_again`]). The second
    /// run finds a count that follows as it left it, and makes a copy
    /// anew in the place of the first. A pick that the standing engine
    /// was told ahead of either run is counted once.
    ///
    /// `standing` is `None` behind an engine that holds no admission:
    /// each count then stands as one that finds none. `ends_behind` is
    /// the engine's rule for a count's ends behind a take-over, asked of
    /// each count with the generation the standing count that handed it
    /// rows took ends from (`Engine::ends_behind`).
    pub(crate) fn succeed_untold(
        &self,
        standing: Option<&Self>,
        ends_behind: impl Fn(&DispatchCredit, Option<u64>),
    ) {
        let stood = standing.map_or(&[][..], |standing| &standing.untold[..]);
        for (pool, count) in &self.untold {
            let of_pool = stood.iter().filter(|(of, _)| of == pool);
            let of_pool = of_pool.map(|(_, stood)| stood);
            let mut under = of_pool.clone();
            let handed = under.find(|stood| stood.settings == count.settings);
            match handed.map(DispatchCredit::leader) {
                // A push's second run: the count follows it already.
                Some(leader) if Arc::ptr_eq(count.leader(), leader) => {}
                Some(leader) => count.follow(leader),
                None => {
                    // A copy is of counts that follow none: each standing
                    // count by the count whose entries it reads.
                    let prior: Vec<_> = of_pool.map(|stood| Arc::clone(stood.leader())).collect();
                    count.copy_fullest(&prior);
                }
            }
            ends_behind(count, handed.map(|stood| stood.ends_since()));
        }
    }

    /// Tells `each` every limit of each admission that states one: the
    /// admission's name, the limit's place in its list, and what it has
    /// counted ([`limits::Counts`]): its counts in the order of
    /// [`limits::RESULTS`], a count of zero too, a refusal's two by the
    /// first amount with no room, the counters it holds now, and under a
    /// limit that states a kind the tokens its ends told, by kind.
    pub(crate) fn limit_counts(&self, mut each: impl FnMut(&str, usize, &limits::Counts)) {
        for limited in &self.limited {
            for (place, limit) in limited.limits.iter().enumerate() {
                each(&limited.name, place, &limit.read());
            }
        }
    }

    /// Tells `each` every count of each admission: for every band its
    /// range can hold, the contract's four by name and the others as one,
    /// by each answer, a count of zero too.
    pub(crate) fn counts(&self, mut each: impl FnMut(AdmissionCount<'_>)) {
        for admission in &self.admissions {
            let holds = held_bands(admission.bands);
            let bands = BANDS.iter().map(|band| Some(*band)).chain([None]);
            let kept = admission.counts.load();
            for ((band, counts), held) in bands.zip(&kept.judged).zip(holds) {
                // An admission under `count-only` gives two answers, and one
                // that holds requests the others. The answer of an entry's
                // own cap is told where the admission's hold keeps an entry: a
                // document whose queues give none reads no row of it.
                let hold = &admission.hold;
                let told = |result: &AdmissionResult| match result {
                    AdmissionResult::Passed => true,
                    AdmissionResult::WouldHold => !hold.enforce,
                    AdmissionResult::Held | AdmissionResult::Full | AdmissionResult::Closed => {
                        hold.enforce
                    }
                    AdmissionResult::BandFull => hold.enforce && !hold.entries.is_empty(),
                };
                let results = RESULTS.into_iter().zip(counts);
                for (result, count) in results.filter(|(result, _)| held && told(result)) {
                    each(AdmissionCount {
                        admission: &admission.name,
                        band,
                        result,
                        count: count.load(Relaxed),
                    });
                }
            }
        }
    }

    /// Tells `each` the tickets of each admission: those that ended, by
    /// band and by end, and their waits by bucket, a count of zero too. A
    /// band is told where the admission's range can hold it, and where a
    /// ticket of it was counted: a band that a later document's range
    /// leaves out keeps its counts, so the waits told are as many as the
    /// ends told. An admission under `count-only` issues no ticket: it reads
    /// zero, or what its name counted while an earlier document held
    /// requests under it, with the tickets a push to `count-only` freed.
    pub(crate) fn tickets(&self, mut each: impl FnMut(TicketCounts<'_>)) {
        for admission in &self.admissions {
            let counts = admission.counts.load();
            let holds = held_bands(admission.bands);
            let bands = BANDS.iter().map(|band| Some(*band)).chain([None]);
            let mut ended = [None; BANDS.len() + 1];
            for (told, ((band, cells), held)) in
                ended.iter_mut().zip(bands.zip(&counts.ended).zip(holds))
            {
                let cells = cells.each_ref().map(|cell| cell.load(Relaxed));
                if held || cells != [0; ENDS] {
                    *told = Some((band, cells));
                }
            }
            if ended.iter().all(Option::is_none) {
                continue;
            }
            each(TicketCounts {
                admission: &admission.name,
                ages: admission.hold.entries.ages(),
                ended,
                waits: counts.waits.each_ref().map(|cell| cell.load(Relaxed)),
                waited_micros: counts.waited_micros.load(Relaxed),
            });
        }
    }

    /// Tells `each` the requests of each admission that an arrival put out,
    /// by the request's own band and by the band of that arrival. A pair
    /// of bands is told, a count of zero too, where the admission's entries
    /// let it stand: both are bands of the contract's four that the
    /// admission holds, and the arrival's entry may put a request of the
    /// other band out. Any other pair is told where it counted a request:
    /// under an earlier document, or for a band outside the four. An
    /// admission whose entries state no such right, and whose name counted
    /// none, tells nothing.
    pub(crate) fn put_outs(&self, mut each: impl FnMut(PutOutCount<'_>)) {
        let bands = || BANDS.iter().map(|band| Some(*band)).chain([None]);
        for admission in &self.admissions {
            let counts = admission.counts.load();
            let entries = &admission.hold.entries;
            let holds = held_bands(admission.bands);
            for ((band, cells), held) in bands().zip(&counts.put_out).zip(holds) {
                for ((by, cell), by_held) in bands().zip(cells).zip(holds) {
                    let count = cell.load(Relaxed);
                    let under = |(band, by): (i32, i32)| {
                        let floor = entries.right_of(by);
                        floor.is_some_and(|floor| band < floor)
                    };
                    let stands = held && by_held && band.zip(by).is_some_and(under);
                    if stands || count != 0 {
                        each(PutOutCount {
                            admission: &admission.name,
                            band,
                            by,
                            count,
                        });
                    }
                }
            }
        }
    }

    /// Counts the end of a ticket of the admission `name` and of the band
    /// `priority`, behind a wait of `waited`: of a ticket the document
    /// holds no more, whose load limits may be gone. An admission that is on
    /// under the name counts it, in either mode: a name keeps its counts
    /// ([`Self::succeed`]). Where none is on under the name nothing is
    /// counted.
    pub(crate) fn ticket_ended(&self, name: &str, priority: i32, end: TicketEnd, waited: Duration) {
        let mut on = self.admissions.iter();
        if let Some(admission) = on.find(|admission| *admission.name == *name) {
            admission.counts.load().ended(priority, end, waited);
        }
    }

    /// Tells `each` every load limit of each model that was asked: its use, its
    /// ceiling and the workers it counts. A load limit that counts nothing
    /// in this host is told to nobody ([`LoadLimits::counts_nothing`]).
    pub(crate) fn uses(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>)) {
        self.uses_told(|load_limit, _| each(load_limit));
    }

    /// [`Self::uses`], with the word of a load limit that closes nothing
    /// beside each: a load limit of the encoders whose pool holds no list
    /// with a worker ([`LoadLimits::encoders_absent`]). The series' page
    /// reads that word: such a load limit's ratio reads 0, where every
    /// other load limit that counts no worker reads 1.
    pub(crate) fn uses_told(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>, bool)) {
        let kept = self.kept.lock();
        for known in &kept.known {
            let Some(admission) = self.admissions.get(known.admission) else {
                continue;
            };
            let load_limits = &known.load_limits;
            for (load_limit, (rule, counted)) in load_limits.limits().enumerate() {
                // A load limit that counts nothing in this host is told to
                // nobody.
                if load_limits.counts_nothing(rule) {
                    continue;
                }
                let (used, ceiling, without_window) = kept.held(load_limits, load_limit, rule);
                let workers = counted.load(Relaxed);
                let idle = workers == 0
                    && rule.pool == LoadLimits::ENCODERS
                    && load_limits.encoders_absent();
                let told = AdmissionLoadLimitUse {
                    admission: &admission.name,
                    model: &known.model,
                    role: rule.role,
                    load_limit: rule.index,
                    used,
                    ceiling,
                    workers,
                    without_window,
                };
                each(told, idle);
            }
        }
    }

    /// Takes the word that an order of tickets is owed a wake
    /// ([`LoadLimits::owe`]): whether one is. The engine's host asks it
    /// behind each call that may end a turn or take a part off a worker,
    /// and wakes its orders where it reads yes.
    #[inline(always)]
    pub(crate) fn takes_owed(&self) -> bool {
        self.owes.load(Relaxed) && self.owes.swap(false, SeqCst)
    }

    #[cfg(test)]
    fn member_of(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        picked: (WorkerId, u16),
    ) -> Option<Arc<Since>> {
        member_among(&self.senders.load(), load_limits, pool, picked).cloned()
    }
}

/// A pick and a listing each read one senders table for both pools.
#[inline(always)]
fn member_among<'s>(
    senders: &'s Senders,
    load_limits: &Arc<LoadLimits>,
    pool: usize,
    picked: (WorkerId, u16),
) -> Option<&'s Arc<Since>> {
    senders
        .get(&picked)?
        .iter()
        .find(|member| member.stands_in(load_limits, pool))
}

impl Kept {
    /// What the workers that the load limit at `at` of `load_limits`
    /// counts hold together, with what the host put on them since their
    /// restates, and what they can hold together: the two numbers of a
    /// load limit's series. No request reads them: each worker is judged
    /// by itself.
    fn held(
        &self,
        load_limits: &Arc<LoadLimits>,
        at: usize,
        rule: &LoadLimitRule,
    ) -> (f64, f64, u32) {
        let mut held = (0.0, 0.0, 0);
        for worker in self.workers.values() {
            worker.add_usage(load_limits, at, rule, &mut held);
        }
        held
    }
}

impl Engine {
    /// Turns on the document's admissions as `admitted` holds them: each
    /// binding that names one takes its requests to their whole decision,
    /// a pick is leased so its send is told by its dispatch, and each
    /// dispatch is counted out of line, to the tallies and then to the
    /// load limits. A send that no lease states is counted the same
    /// ([`Self::sent`]): a placement made under the document before may
    /// state its send under this one.
    ///
    /// The lease and the count out of line are the load limits': a document
    /// whose admissions state rate limits alone asks neither, and no band of a
    /// host. Its bindings that name one still take their requests to
    /// their whole decision, where each is charged
    /// ([`Admitted::named_at`]). A limit of tokens asks the lease of each
    /// request it charges, and no count out of line: that lease's end
    /// trues the request up ([`Admitted::trues_at`]).
    ///
    /// Where a queue of an admission's scheduler may put a placed request
    /// out, the generation's flags say so ([`PUTS_OUT`]).
    pub(crate) fn admit(&mut self, admitted: Admitted) {
        if admitted.has_load_limits() {
            self.seat_flags |= ADMISSIONS;
        }
        if admitted.puts_out() {
            self.seat_flags |= PUTS_OUT;
        }
        self.admitted = Some(Arc::new(admitted));
        self.count_sends();
    }

    /// Whether an admission of the document may put a placed request out
    /// ([`Admitted::puts_out`]), as the generation's flags keep the word. A
    /// controller stands in a host's place for such a request's wait: it
    /// reads the word where it files a booked pick and tells a booked
    /// lease's word.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) const fn puts_out(&self) -> bool {
        self.seat_flags & PUTS_OUT != 0
    }

    /// Whether a controller decides a single request's frame out of line.
    /// It does where a binding of the document matches by the estimate
    /// ([`Self::matches_by_estimate`]), and where an admission may put a
    /// placed request out ([`Self::puts_out`]). One test of the
    /// generation's flags answers for both.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) const fn decides_apart(&self) -> bool {
        self.seat_flags & (super::ESTIMATES | PUTS_OUT) != 0
    }

    /// What the engine keeps of the admissions that are on: `None` under
    /// a document that turns none on.
    #[inline]
    pub(crate) fn admitted(&self) -> Option<&Arc<Admitted>> {
        self.admitted.as_ref()
    }

    /// Takes the admissions `whole` keeps for its own. `whole` is the
    /// engine of the document this one is held beside, for a profile a
    /// request names: the two documents write the same admissions over
    /// the same bindings. A request that names its profile is then judged
    /// over the load limits every request of its binding reads. Its send is
    /// counted there, a load report restates them, and the words of its
    /// lease, which the engine in force hears, end the booking it keeps
    /// there. An engine that turns no admission on takes none.
    pub(crate) fn share_admitted(&mut self, whole: &Self) {
        if self.admitted.is_some() {
            self.admitted.clone_from(&whole.admitted);
        }
    }

    /// Whether a binding a request of `model` can take at `phase` names
    /// an admission that is on, one that states a load limit or one that states
    /// a rate limit ([`Admitted::named_at`]). Such a request is asked a word
    /// ahead of its decision: it is charged there, and judged. Where no
    /// binding of the model asks a fact of a request, its first binding
    /// takes every request of it.
    pub(crate) fn admits_for(&self, model: &str, phase: Phase) -> bool {
        let Some(admitted) = self.admitted.as_ref() else {
            return false;
        };
        let named = |at: usize| u32::try_from(at).is_ok_and(|at| admitted.named_at(at));
        let at_of = |taker: &super::Entry| {
            let mut bindings = self.bindings.iter();
            bindings.position(|entry| std::ptr::eq(entry, taker))
        };
        let mut takers = self.takers(model, phase).peekable();
        if takers.peek().is_none() {
            let first = self.binding_position(model, phase);
            return first.is_some_and(|at| named(at as usize));
        }
        takers.any(|(taker, _)| at_of(taker).is_some_and(named))
    }

    pub(super) fn admissions_with_queues_above(&self, band: i32) -> impl Iterator<Item = &str> {
        self.admitted
            .iter()
            .flat_map(|on| &on.admissions)
            .filter(move |of| of.hold.entries.queues_from(band) > 1)
            .map(|of| &*of.name)
    }

    /// Whether an admission that is on states a limit by tenant: the
    /// limit counts a request by its tenant, so the document reads one
    /// ([`Self::asks_of_callers`]).
    pub(crate) fn limits_by_tenant(&self) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.limits_by_tenant())
    }

    /// Whether an admission that is on orders a queue's tickets by tenant
    /// (`order: tenant-fair`): the order files a ticket by its request's
    /// tenant ([`BandEntries::by_tenant`]), so the document reads one
    /// ([`Self::asks_of_callers`]).
    pub(crate) fn orders_by_tenant(&self) -> bool {
        let mut admissions = self.admitted.iter().flat_map(|on| &on.admissions);
        admissions.any(|of| of.hold.entries.by_tenant())
    }

    /// The admission that the bindings of `model` at `phase` name, where
    /// it is on and states a load limit, and whether every binding a request
    /// of the model can take there names it. A document's check holds
    /// those bindings to one such admission among them: each names it, or
    /// names none. One that names an admission with no load limit names none
    /// here. Where one names none, a request is held by its own binding's
    /// word ([`Self::binding_position_of`]).
    ///
    /// The third word is the mask of labels the bindings that name it hold
    /// their workers to ([`Self::hold_to_labels`]), zero where they list
    /// none. The same check holds those bindings to the same labels, so
    /// the first of them answers for all.
    pub(crate) fn admission_for(&self, model: &str, phase: Phase) -> Option<(usize, bool, u64)> {
        let admitted = self.admitted.as_ref()?;
        let named = |at: usize| admitted.of_binding(u32::try_from(at).ok()?);
        let at_of = |taker: &super::Entry| {
            let mut bindings = self.bindings.iter();
            bindings.position(|entry| std::ptr::eq(entry, taker))
        };
        let takers = self.takers(model, phase);
        let (mut admission, mut every, mut any) = (None, true, false);
        for (taker, _) in takers {
            let name = at_of(taker).and_then(named);
            let held = name.map(|name| (name, taker.labels));
            (admission, every, any) = (admission.or(held), every && name.is_some(), true);
        }
        if !any {
            // No binding of the model asks a fact of a request: its first
            // binding takes every request of it.
            let at = self.binding_position(model, phase)?;
            admission = named(at as usize).map(|name| (name, self.labels_at(at)));
        }
        let (admission, labels) = admission?;
        Some((admission, every, labels))
    }
}

/// The tickets of one admission, as a scrape reads them
/// ([`Admitted::tickets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TicketCounts<'a> {
    /// The admission's name in its document.
    pub(crate) admission: &'a str,
    /// Whether a queue of the admission's scheduler ages
    /// ([`BandEntries::ages`]): its tickets may end as
    /// [`TicketEnd::Aged`]. An admission whose document states no such
    /// word shows that end only where its name counted one.
    pub(crate) ages: bool,
    /// For each band that is told, the contract's four by number and the
    /// others as `None`: its tickets that ended, by their end in
    /// [`TicketEnd`]'s order. `None` in the place of a band that is not
    /// told: the range cannot hold it, and no ticket of it was counted.
    pub(crate) ended: [Option<(Option<i32>, [u64; ENDS])>; BANDS.len() + 1],
    /// Those tickets' waits: how many fell at or under each bound of
    /// [`WAIT_BOUNDS_MICROS`] and over the bound before it, and how many
    /// behind the last.
    pub(crate) waits: [u64; WAIT_BOUNDS_MICROS.len() + 1],
    /// Those waits' sum, in microseconds.
    pub(crate) waited_micros: u64,
}

/// The requests of one admission that an arrival put out, for one pair of
/// bands, as a scrape reads them ([`Admitted::put_outs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PutOutCount<'a> {
    /// The admission's name in its document.
    pub(crate) admission: &'a str,
    /// The band of the requests put out: one of the contract's four, or
    /// `None` for every other band.
    pub(crate) band: Option<i32>,
    /// The band of the arrivals that put them out, told the same way.
    pub(crate) by: Option<i32>,
    /// How many were put out.
    pub(crate) count: u64,
}

/// How a request of a held band was judged, as a count names it
/// ([`AdmissionCount`]). Further answers add their cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdmissionResult {
    /// A worker of each of its pools had room for it. In either mode a
    /// request at a pool with no worker counts here too: it passes with
    /// no turn taken and is shed with no endpoint. Under `enforce` this is
    /// a request's first answer, one that passed at once: a request that
    /// passes at its ticket's turn was counted once, as [`Self::Held`].
    Passed,
    /// No worker of one of its pools had room for it, and each of its
    /// pools held a worker. Under `count-only` the request was placed all
    /// the same.
    WouldHold,
    /// Under `enforce`: the request took a ticket.
    Held,
    /// Under `enforce`: the admission held as many tickets as its scheduler's
    /// cap, and the request was shed under `admission`.
    Full,
    /// Under `enforce`: the step was closed, and the request was shed
    /// under `admission-closed`.
    Closed,
    /// Under `enforce`: the queue of the request's band held
    /// its own `size` of tickets while the admission's hold had room,
    /// and the request was shed under `admission`. A request that finds
    /// both at their caps is counted as [`Self::Full`]. An admission whose
    /// queues give no entry tells no count of it.
    BandFull,
}

/// One count of an admission's requests of a held band
/// ([`InProcess::admission_counts`](crate::engine::InProcess::admission_counts)).
/// The record gains fields: a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AdmissionCount<'a> {
    /// The admission's name in its document.
    pub admission: &'a str,
    /// The band, where it is one of the contract's four: 200, 100, 0 or
    /// -100. `None` counts every other band the admission holds.
    pub band: Option<i32>,
    /// How the counted requests were judged.
    pub result: AdmissionResult,
    /// The requests judged so, since the admission's name first stood.
    pub count: u64,
}

/// One load limit of one model's pools as it stands
/// ([`InProcess::admission_load_limits`](crate::engine::InProcess::admission_load_limits)).
/// The record gains fields: a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AdmissionLoadLimitUse<'a> {
    /// The admission's name in its document.
    pub admission: &'a str,
    pub model: &'a str,
    /// The role the spec writes the load limit under.
    pub role: &'a str,
    /// The load limit's index in its role's list, from zero.
    pub load_limit: usize,
    /// What the workers that the load limit counts hold together. No
    /// request is judged by it: each worker is judged by its own load. A
    /// load limit of the encoders whose pool holds no list with a worker
    /// reads zero of zero, and closes nothing.
    pub used: f64,
    /// What they can hold together: each one's capacity less the headroom.
    pub ceiling: f64,
    /// The workers the load limit counts. Zero says its reports are stale, or
    /// that the encoders' pool holds no list with a worker.
    pub workers: u32,
    /// Those of them that state no running window under a load limit that reads it: each
    /// always has capacity, and is in neither `used` nor `ceiling`.
    pub without_window: u32,
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/admission/tests.rs"]
mod tests;
