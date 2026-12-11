//! An admission's load limits, as the engine keeps them.
//!
//! A load limit is the rule of `has-room` read over one pool: what the
//! pool's workers hold, by the values a document names, against what they
//! can hold. The engine keeps each load limit's use and ceiling for an
//! admission and a model ([`LoadLimits`]) and restates them at four events:
//!
//! - **A load report lands** ([`Admitted::reported`]). A report restates
//!   its own worker's part alone.
//! - **A send is counted** ([`Admitted::sent`]), on its request's road:
//!   two adds a pool. It ends at its worker's next restate, where the
//!   side's count of sends lets it go, or where its request has ended
//!   and the count says so ([`DispatchCredit::send_ended`]).
//!   The send of a pick that a sessions rule keeps from the profile is in
//!   no side's count: the admissions keep a count of their own for it
//!   ([`Admitted::untold_count`]), and a restate reads the two as one.
//!   That count takes the pick's end where its request completes
//!   ([`Admitted::untold_ended`]).
//! - **A worker joins or leaves** ([`Admitted::staffed`]). A pool is the
//!   workers of the lists that stand for its model and side: under
//!   bindings that hold their workers to labels, those of them that carry
//!   the labels. A worker that leaves takes its part and its capacity out
//!   of the sums ahead of its sends.
//! - **A report grows stale** ([`Admitted::swept`]), at the engine's
//!   upkeep, once a second. That pass reads each worker's health too.
//!
//! A load limit can name a signal, in its sum or as its capacity. A worker's
//! named values come with its report, made by the crate's one conversion
//! of a report ([`Held::read`]). So a value lands at its report's
//! restate, and ends at the upkeep's pass by its signal's own age
//! ([`LoadLimitRule::by_own`]): no event of its own.
//!
//! A load limit's limit can be each worker's running window
//! ([`running_window`]). While a counted worker states none, the pool's
//! ceiling is infinity ([`LoadLimitSums::restated`]): the load limit
//! is never crossed and every request fits it.
//!
//! A request of a band the admission holds is judged against the load
//! limits ([`LoadLimits::book`], or [`LoadLimits::fits`] under an admission
//! that keeps no booking): one read of the latch, then each load limit's
//! use and ceiling, as one restate left the two. No request walks a pool,
//! and a request outside those bands reads nothing. Under `count-only` the
//! engine counts what it would hold and holds no request. Under `enforce`
//! it holds one, by the words of the admission's hold ([`Hold`]). A load
//! limit's turn is written to the log by the restate that finds it
//! ([`edges`]), and never by a request.
//!
//! **A send against a restate.** A send is told to the side's count of
//! sends first and added here second, and a restate takes what was added
//! here first and reads that count second. Here a send's part joins its
//! pool's sum ahead of its member's, and a restate lessens the pool by
//! what the member's sum held. So a send that races a restate is counted
//! twice until its worker's next restate, and never left out.
//!
//! **A send against a worker that joins** is handed over by four steps.
//! The send writes the count of sends and then reads the table of
//! senders. The pass stores the table and then reads that count, at the
//! member's first restate. All four are sequentially consistent, so one
//! side finds the other's word: the send adds to the member's sums, or
//! the member's first part states it.
//!
//! **A send that ends.** The side's count of sends holds a send until a
//! report of its worker states it. A load limit lets it go sooner, where its
//! request ends. The engine hears that end by the word of the request's
//! lease, or by its placement's word where the send holds no lease, and
//! tells each profile's count that took the send
//! ([`DispatchCredit::send_ended`], [`DispatchCredit::sent_ended`]). The
//! count keeps the ended sends of
//! a rank on that rank's own row, beside its sends. So they go where the
//! sends go: a push hands them on with the row, a row that a membership
//! change drops takes them with it, and what the row's far bound lets go
//! leaves them too. The count notes a membership change's instant beside
//! its worker: the end of a send decided ahead of the change takes
//! nothing of the row that stands for the worker behind it. An end moves
//! no load limit's use. Each restate of the worker reads the row's sends less
//! its ended ones ([`LoadLimitRule::part`]), at the upkeep's pass too. The
//! count's release starts them anew, at the first read of a new report:
//! it lets go the sends that report states, and their ends go with them.
//! So between two reports a load limit reads what the last report states and
//! the sends since it that are still in flight, and under a worker with
//! no report the sends in flight. No count of sends changes its answer:
//! a profile's stage reads every send until a report states it.
//!
//! A count with a time limit (`sent_ttl_ms`) takes no end: its load limit
//! reads each send to that limit, as it did. A host that tells no end
//! keeps that reading too. The send of a pick that a sessions rule
//! keeps from the profile leaves its load limit as any send does: the
//! admissions' own count took it, and takes its end.
//!
//! **A host's share.** A host books within its share of a load limit's
//! room ([`LoadLimits::book`]), and the room is the ceiling less what the
//! reports hold. A worker's part states the host's own sends beside its
//! report's values, so each load limit keeps the sum of those sends apart
//! ([`LoadLimitSums::whole_and_sent`]). A restate moves a send from what
//! the host added since into that sum, and the send stays on the host's
//! side of the rule: until a report states it, or its request ends. At
//! the whole `share` the rule reads no such sum.
//!
//! **The store that tightens goes first.** A request is judged under no
//! lock, while a restate writes. Where a change takes two stores of one
//! load limit, a judgment between them reads the tighter state: more use, less
//! ceiling, the latch closed. A request reads each load limit's room by itself,
//! as the design reads them: it may read one load limit behind a worker's
//! restate and another ahead of it. Every place that writes a load limit
//! holds to the rule:
//!
//! - *A send is counted.* The use rises, and nothing else moves.
//! - *A part is booked* ([`LoadLimits::book`]), under an admission that keeps
//!   a booking ([`Hold::keeps`]). It is tried first, and a part that is
//!   tried is in no load limit's use: it holds back the other bookings, and
//!   marks no load limit. A part that holds is booked ahead of the end of its
//!   try: the use rises there, and nothing else moves. A load limit it finds
//!   at its ceiling is marked as a judgment marks it. A booked part's send
//!   is counted first, and the part leaves behind it.
//! - *A worker's part is restated*, by a report or by the upkeep. A
//!   worker joins the sums or leaves them there too, as it turns ready
//!   or its report grows stale. What the workers hold, their ceiling and
//!   the host's own sends among what they hold are three words, written
//!   whole ([`LoadLimitSums::whole`]). The sends that the new part states
//!   leave the pool's sum behind it.
//! - *A worker leaves its pool*, as its list falls. Its part and its
//!   capacity leave as those words, and its sends leave behind them.
//! - *A worker is replaced, or registers again at its address.* No sum
//!   moves: the entry keeps its parts until its new object is restated.
//! - *A load limit crosses, or its pool empties.* The sums move first, and
//!   the pass sets the latch behind them. A request between the two finds
//!   the load limit at its ceiling and does not fit it
//!   ([`LoadLimits::book`]). Where the load limit counts a worker, the
//!   request marks it crossed and closes the latch itself: its mark only
//!   tightens. A pass writes neither word over a mark that set a load
//!   limit's flag behind its read ([`LoadLimits::latched`]). It stores a
//!   load limit's flag by an exchange from the value it read, and behind
//!   its open it reads the flags once more and closes the latch where one
//!   is set. Under queues that reserve a share, a load limit
//!   crosses and clears for each level of bands by that level's own
//!   ceiling: its flag and the latch keep one bit a level, and each bit is
//!   marked, stored and opened so.
//! - *A load limit reopens, or an empty pool counts its first worker.* The
//!   sums move first, and the pass opens the latch behind them. A
//!   request between the two reads the latch closed.
//! - *A send lands behind its member's leaving.* A send reads the table
//!   of senders and then adds its part, under no lock, and a leaving
//!   waits for no send. The send may write a member's sums for as long
//!   as it holds a table that names the member. The member and each such
//!   table hold those sums ([`Since`]). When the last of them lets go,
//!   the sums take what they hold out of the pool's. Until then the
//!   pool's sum counts the send: the use reads high, and never low.
//!
//! **What stands as a bound.** None loses a count for good, and each
//! names what ends it.
//!
//! - *Two load limits of one pool* are read one restate apart, as above. A
//!   request may pass where it fits neither the state before a restate
//!   nor the state behind it. The restate's last write ends it.
//! - *A mark on a flag that is set already*, while a pass reopens that
//!   load limit, is not seen. The next request that finds the load limit at its
//!   ceiling lays it again.
//! - *A load limit crossed by use whose last counted worker leaves the sums as
//!   another joins them, in one pass.* Where the leaver is restated
//!   first, the joiner ends the crossing as an empty pool's first worker
//!   does. Where the joiner is, the crossing stands to its reopen mark.
//! - *A list asked behind its successor*, where an address registered
//!   again. The entry takes that list's object, the one that left. Where
//!   that object is not ready, the address leaves both sums while the
//!   list stands. The pass behind its fall gives the entry the standing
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
//! - *A send on the host's side twice.* Between a restate's new part and
//!   its taking of the pool's sum, the share's rule reads a send in what
//!   the host added since and in its worker's part: the host's side
//!   reads high, for that instant.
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
    sync::{
        atomic::{
            AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize,
            Ordering::{Acquire, Relaxed, Release, SeqCst},
        },
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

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
        view::{Candidate, LoadRow, Phase, RequestFacts, Role, WorkerId},
    },
    load::signals::{SignalCell, SignalCells, SignalColumn, SignalTerm},
    stages::cost_terms::Coefficients,
    tracking::dispatch_credit::{left, DispatchCredit, SentSettings},
};

pub(crate) mod booked;
pub(crate) mod edges;
pub(crate) mod put_out;

pub(crate) use booked::{BandEntries, BandTerms, Hold, DECODES, ENCODERS, FIRST};

/// The bit of a model's latch that says a load limit is crossed
/// ([`LoadLimits::book`]): for a band of the highest level, which reads a
/// load limit's whole ceiling. A band under an entry's reserve reads the
/// bit of its own level ([`crossed_for`]).
const CROSSED: u32 = 1;
/// The bit of a model's latch that says a ticket of the admission waits
/// for the model ([`LoadLimits::waits`]): a request of a held band that reads
/// it goes to the file of tickets, and passes no ticket there. It stands
/// over the bits of the levels.
const WAITS: u32 = 1 << BandEntries::LEVELS;
/// The bit of a model's latch that says a queue of the admission's scheduler
/// reserves room, or may put a placed request out
/// ([`BandEntries::banded`]). It stands as long as the load limits do, over
/// [`WAITS`]: the latch of such an admission is never zero, so its request
/// is judged by its band behind the one word every request reads first
/// ([`LoadLimits::open`]), and an admission that states neither pays no
/// test for it there.
const BANDED: u32 = WAITS << 1;

/// The bit that says a load limit is crossed for the bands of `level`
/// ([`BandEntries::level_of`]), in the load limit's own flag and in its
/// model's latch: by the level's own ceiling ([`BandEntries::ceiling_of`]).
/// An admission that reserves nothing has the one level, of [`CROSSED`].
const fn crossed_for(level: usize) -> u32 {
    CROSSED << level
}

/// [`LoadLimits::own_sides`] at the share `share`.
#[inline(always)]
fn share_sides(share: f64, others: f64, held: f64, sent: f64, ceiling: f64) -> (f64, f64) {
    if share > 1.0 {
        (share * others + held + (share - 1.0) * sent, ceiling)
    } else {
        (
            others + share * held + (1.0 - share) * sent,
            share * ceiling,
        )
    }
}

/// The bit of a pool's count of members that says no list of the pool
/// stands ([`LoadLimits::unlisted`]): its host dropped the list that was
/// asked, and no request was judged over the next one yet.
const UNLISTED: u32 = 1 << 31;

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

/// The tokens left to prefill beside the three sums of the load limits'
/// first pool ([`LoadLimits::since`], [`LoadLimits::booked`],
/// [`LoadLimits::tried`]): what a send and a booked part add under load
/// limits that read them ([`LoadLimits::sized`]). Each stands where its sum
/// of whole tokens stands, moves behind it and is read behind it. Under any
/// other load limits the three stay at zero, and nobody reads them.
#[derive(Debug, Default)]
struct LeftSums {
    since: AtomicI64,
    booked: AtomicI64,
    tried: AtomicI64,
}

/// Requests and their tokens that requests add and a restate takes.
#[derive(Debug, Default)]
struct Sums {
    requests: AtomicI64,
    tokens: AtomicI64,
}

impl Sums {
    /// Adds a send's part. The add releases what its thread wrote ahead
    /// of it: a restate that takes the part out of a member's sums
    /// ([`Self::take`]) finds it in the pool's, which took it first
    /// ([`Admitted::sent`]).
    fn add(&self, part: Part) {
        self.requests.fetch_add(1, Release);
        self.tokens.fetch_add(i64::from(part.tokens), Release);
    }

    /// Takes what was added so far out of these sums, a member's. The
    /// swap acquires what each add released.
    fn take(&self) -> (i64, i64) {
        (self.requests.swap(0, Acquire), self.tokens.swap(0, Acquire))
    }

    /// Takes `taken`, what a member's sums held, out of these: its
    /// pool's. The subtraction releases what its thread wrote ahead of
    /// it: a read that finds the sum lessened finds the part that states
    /// those sends ([`LoadLimits::used`]).
    fn less(&self, (requests, tokens): (i64, i64)) {
        self.requests.fetch_sub(requests, Release);
        self.tokens.fetch_sub(tokens, Release);
    }

    /// Takes `part` back out of the sums: a booking's end. It releases as
    /// [`Self::less`] does: a read that finds a booked part gone finds
    /// the send that was counted ahead of that end ([`LoadLimits::added`]).
    fn end(&self, part: Part) {
        self.less((1, i64::from(part.tokens)));
    }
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
/// `max_age_micros` states (a zero states none), else its registration's
/// ([`Worker::max_running_requests`]), which has no age; `None` where
/// neither states one. Out of line: only a load limit of the window asks it.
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
    reported.or_else(|| worker.max_running_requests().map(u32::from))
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
    /// The pool a load limit of the side `side` reads ([`Self::pool`]): a
    /// pair's decodes, the encoders of the plan `epd`, and for every other
    /// side the plan's one pool or a pair's prefills.
    pub(crate) fn pool_of(side: &str) -> usize {
        match side {
            "decode" => 1,
            "encode" => LoadLimits::ENCODERS,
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
        now_micros: u64,
        max_age_micros: u64,
    ) -> Option<(f64, f64, f64)> {
        let mut used = 0.0;
        // The host's own sends in the use: the same products, summed
        // apart. The use is not made of this sum, so no rounding of it
        // moves the use.
        let mut sends = 0.0;
        if self.loads {
            let (row, sampled_at_micros) = report?;
            if now_micros.saturating_sub(*sampled_at_micros) > max_age_micros {
                return None;
            }
            used = self.terms.report_sum(row)?;
        }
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
                load: report.map(|(row, _)| *row),
                load_sampled_at_micros: report
                    .map_or(0, |(_, sampled_at_micros)| *sampled_at_micros),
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
                }
                if left {
                    let remainder = counted.tokens as f64 * self.uncached;
                    used += remainder;
                    sends += remainder;
                }
            }
        }
        if !self.signals.is_empty() || self.capacity.is_some() {
            let window = || running_window(&**worker, report, now_micros, max_age_micros);
            return self.by_own((used, sends), cells, now_micros, window);
        }
        Some((used, self.bound, sends))
    }

    /// [`Self::part`] of a load limit that reads what each worker states of
    /// its own: a signal, among its metrics or as its limit, or the running
    /// window as its limit. `used` is closed by the signals' terms, beside
    /// the worker's bound and the host's own sends in `used`, which no
    /// signal moves. `None` where a signal the load limit names holds no
    /// fresh value among `cells`. Fresh is the signal's own maximum age,
    /// counted from the value's own sample: the view's age reaches a
    /// report's fields alone, as in `has-room`. Under a signal's capacity
    /// the bound is worked a worker: the worker's capacity at the percent
    /// that the headroom leaves, read from [`LOAD_LIMIT_MIN`] to
    /// [`LOAD_LIMIT_MAX`] as a fixed limit is written. A capacity that reads
    /// zero or less states none, so
    /// that worker is not counted either: `has-room` says of such a row that
    /// it has no room, and its work is not what the pool's other workers
    /// wait for. Under the running window a worker that states none is
    /// counted, under a ceiling of infinity.
    fn by_own(
        &self,
        (mut used, sends): (f64, f64),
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
        }
        let capacity = match &self.capacity {
            None => return Some((used, self.bound, sends)),
            Some(OwnLimit::Signal(signal)) => signal.among(cells, signal.oldest(&facts))?,
            Some(OwnLimit::RunningWindow) => {
                let bound = |window| percent_of(f64::from(window), self.rest);
                return Some((used, window().map_or(f64::INFINITY, bound), sends));
            }
        };
        let bound = percent_of(capacity.clamp(LOAD_LIMIT_MIN, LOAD_LIMIT_MAX), self.rest);
        (capacity > 0.0).then_some((used, bound, sends))
    }

    /// Whether the load limit counts a worker by its report alone
    /// ([`Self::part`]): its sum names a field of a load report or a
    /// signal, or its capacity is a signal's. Not the running window: the
    /// worker's registration states it too.
    fn reads_report(&self) -> bool {
        let by_signal = matches!(self.capacity, Some(OwnLimit::Signal(_)));
        self.loads || !self.signals.is_empty() || by_signal
    }

    /// What `part` adds to the load limit's use.
    fn asked(&self, part: Part) -> f64 {
        self.terms.sent_requests + f64::from(part.tokens) * self.terms.sent_tokens
    }
}

/// What a load limit sums over its pool. The restates write the sums and
/// `workers`, one restate at a time: one lock orders them.
///
/// Laid out as written: what a judgment reads fills the first cache line,
/// and what the restates alone keep, the next.
#[derive(Debug, Default)]
#[repr(C, align(64))]
struct LoadLimitSums {
    /// What the counted workers hold, as each one's last restate left it,
    /// what they can hold, and the host's own sends in what they hold
    /// ([`LoadLimitRule::part`]): three `f64`s' bits, each made of its
    /// [`Exact`] sum and kept twice. The
    /// lowest bit of `turn` names the three that stand. A restate writes
    /// the other three whole and moves `turn` behind them.
    words: [[AtomicU64; 3]; 2],
    turn: AtomicUsize,
    /// The workers the load limit counts.
    workers: AtomicU32,
    /// The levels the load limit is crossed for, one bit a level
    /// ([`crossed_for`]): each while the load limit counts no worker, and
    /// from the moment its use reaches the level's ceiling until it is at
    /// or under that ceiling's reopen mark. An admission that reserves
    /// nothing has one level, of the whole ceiling.
    crossed: AtomicU32,
    /// The counted workers that state no running window under a load limit
    /// of the window: while one stands the ceiling of `words` is infinity.
    /// Written by restates alone, which the admission's `kept` lock orders.
    unbound: AtomicU32,
    /// The three sums of the counted parts, the ceiling's of finite parts.
    /// Restates alone read and write them, under the admission's `kept`
    /// lock, which orders them: no lock of their own.
    exact: [ExactWords; 3],
}

// A judgment reads one cache line; `turn` takes 8 bytes on 64-bit targets alone.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::offset_of!(LoadLimitSums, unbound) == 64);

impl LoadLimitSums {
    /// Marks the levels of `under` crossed: whether one was not marked yet.
    fn cross(&self, under: u32) -> bool {
        self.crossed.fetch_or(under, Relaxed) & under != under
    }

    /// What the counted workers hold and what they can hold, as one
    /// restate left the two. A removal lowers both: the lowered use under
    /// the ceiling that stood would pass a request that the pool passes
    /// neither ahead of the removal nor behind it. So a read that a
    /// restate overtakes is taken again. It waits for no restate: while
    /// one writes, the words that stood are whole.
    fn whole(&self) -> (f64, f64) {
        loop {
            // The turn's read acquires the words written ahead of it. A
            // word's read that finds a later write acquires the turn that
            // moved ahead of that write, so the turn's second read finds
            // it moved.
            let turn = self.turn.load(Acquire);
            let [held, ceiling, _] = &self.words[turn & 1];
            let held = f64::from_bits(held.load(Acquire));
            // A case's step runs here, between the reads of the first two
            // words.
            #[cfg(test)]
            tests::run_the_set_step();
            let ceiling = f64::from_bits(ceiling.load(Acquire));
            if self.turn.load(Acquire) == turn {
                return (held, ceiling);
            }
        }
    }

    /// [`Self::whole`] with the host's own sends in what the workers hold
    /// ([`LoadLimitRule::part`]), as one restate left the three: the
    /// share's rule reads them ([`LoadLimits::book`]). One pass of its
    /// own, in the order [`Self::whole`] reads by: the turn, the three
    /// words that stand, the turn again. A restate writes the three that
    /// do not stand and moves the turn behind them, so a turn that the
    /// second read finds unmoved names three words of one restate. Where
    /// the turn moved, the read is made again.
    fn whole_and_sent(&self) -> (f64, f64, f64) {
        loop {
            let turn = self.turn.load(Acquire);
            let [held, ceiling, sent] = &self.words[turn & 1];
            let held = f64::from_bits(held.load(Acquire));
            // A case's step runs here, between the reads of the first two
            // words.
            #[cfg(test)]
            tests::run_the_set_step();
            let ceiling = f64::from_bits(ceiling.load(Acquire));
            let sent = f64::from_bits(sent.load(Acquire));
            if self.turn.load(Acquire) == turn {
                return (held, ceiling, sent);
            }
        }
    }

    /// Puts `new` in the place of `old`: one worker's part, its capacity
    /// and the host's own sends in that part. Each word reads the parts
    /// counted now, whatever order they came, changed and left in.
    fn restated(&self, old: &mut Option<(f64, f64, f64)>, new: Option<(f64, f64, f64)>) {
        match (old.is_some(), new.is_some()) {
            (false, true) => {
                if self.workers.fetch_add(1, Relaxed) == 0 {
                    // The load limit counted nobody and was crossed by that
                    // alone. Its first worker ends that crossing: the
                    // pass's latch reads the load limit's use against its
                    // ceiling ([`LoadLimits::latched`]). The reopen mark
                    // clears a crossing by use.
                    self.crossed.store(0, Relaxed);
                }
            }
            (true, false) => {
                self.workers.fetch_sub(1, Relaxed);
            }
            _ => {}
        }
        let (was, is) = (old.unwrap_or_default(), new.unwrap_or_default());
        let unbound = |ceiling: f64| u32::from(ceiling == f64::INFINITY);
        let unbound = self.unbound.load(Relaxed) + unbound(is.1) - unbound(was.1);
        self.unbound.store(unbound, Relaxed);
        // A ceiling that is no number reads as 0: it refuses, never admits.
        let finite = |ceiling: f64| {
            if ceiling < f64::INFINITY {
                ceiling
            } else {
                0.0
            }
        };
        let sum = |at: usize, was: f64, is: f64| {
            let words = &self.exact[at];
            let now = words.load();
            // A part restated as it stood leaves its sum as it stands.
            if was.to_bits() == is.to_bits() {
                return now.value();
            }
            let moved = now.moved(Exact::of(was), Exact::of(is));
            words.store(moved);
            moved.value()
        };
        let held = sum(0, was.0, is.0);
        let ceiling = sum(1, finite(was.1), finite(is.1));
        let ceiling = if unbound == 0 { ceiling } else { f64::INFINITY };
        let sent = sum(2, was.2, is.2);
        let turn = self.turn.load(Relaxed);
        let next = &self.words[!turn & 1];
        next[0].store(held.to_bits(), Release);
        // A case's step runs here, between the writes of the first two
        // words.
        #[cfg(test)]
        tests::run_the_set_step();
        next[1].store(ceiling.to_bits(), Release);
        next[2].store(sent.to_bits(), Release);
        self.turn.store(turn.wrapping_add(1), Release);
        *old = new;
    }
}

/// The most one part counts for in a load limit's sums. Parts are at least
/// 0, and the largest ceiling a role states (2^32 workers at 1e12) is under
/// 5e21: a part over 1e27 reads as 1e27, over every ceiling either way.
const PART_MOST: f64 = 1e27;

/// Two to the 64th: the least double over every `u64`.
const TWO_TO_64: f64 = 18_446_744_073_709_551_616.0;

/// An [`Exact`] sum as four words, the low half of each integer first:
/// written by restates alone, under one lock, so each word goes `Relaxed`.
#[derive(Debug, Default)]
struct ExactWords([AtomicU64; 4]);

impl ExactWords {
    fn load(&self) -> Exact {
        let [a, b, c, d] = self.0.each_ref().map(|word| u128::from(word.load(Relaxed)));
        Exact {
            sixty_fourths: a | b << 64,
            steps: c | d << 64,
        }
    }

    fn store(&self, exact: Exact) {
        let Exact {
            sixty_fourths,
            steps,
        } = exact;
        let words = [sixty_fourths, sixty_fourths >> 64, steps, steps >> 64];
        for (word, value) in self.0.iter().zip(words) {
            word.store(value as u64, Relaxed);
        }
    }
}

/// A sum of parts kept exactly: each part's whole 64ths, and the rest in
/// steps of 2^-102 (about 2e-31), the rest under a step dropped.
///
/// A part reads at most [`PART_MOST`], under 2^90: under 2^96 64ths and
/// 2^96 steps. `workers` counts at most 2^32 parts, so each sum stays under
/// 2^128. The least ceiling a load limit states is 1% of 1e-12: a step is
/// under 2^-55 of it, far inside the 2^-40 that [`fits`] forgives.
#[derive(Clone, Copy, Debug, Default)]
struct Exact {
    sixty_fourths: u128,
    steps: u128,
}

impl Exact {
    /// Steps in a 64th.
    const STEPS: f64 = (1u128 << 96) as f64;

    /// The sum of `part` alone: a function of the part. Under 0 it reads 0.
    /// A use that is no number reads as [`PART_MOST`]: over every finite
    /// ceiling, so refused there, and under no ceiling admitted, as any use.
    fn of(part: f64) -> Self {
        let scaled = part.min(PART_MOST) * 64.0;
        if scaled < TWO_TO_64 {
            // The processor's own casts: the 128-bit ones and `trunc` are
            // calls. The cast truncates, and reads a part under 0 as 0. A
            // double from 2^53 is whole, so the rest is exact.
            let whole = scaled as u64;
            let rest = scaled - whole as f64;
            let steps = if rest > 0.0 {
                (rest * Self::STEPS) as u128
            } else {
                0
            };
            return Self {
                sixty_fourths: u128::from(whole),
                steps,
            };
        }
        let whole = scaled.trunc();
        Self {
            sixty_fourths: whole as u128,
            steps: ((scaled - whole) * Self::STEPS) as u128,
        }
    }

    /// This sum with `is` in the place of `was`, a part it holds.
    fn moved(self, was: Self, is: Self) -> Self {
        Self {
            sixty_fourths: self.sixty_fourths - was.sixty_fourths + is.sixty_fourths,
            steps: self.steps - was.steps + is.steps,
        }
    }

    /// The sum as a double, rounded once: a function of the two integers.
    fn value(self) -> f64 {
        // A whole number of 64ths under 2^53 is a double as it stands.
        if self.steps == 0 && self.sixty_fourths < 1 << 53 {
            return self.sixty_fourths as u64 as f64 / 64.0;
        }
        let whole = self.sixty_fourths + (self.steps >> 96);
        let steps = self.steps & ((1 << 96) - 1);
        // In 128 bits, the steps cut off kept as one bit under the round bit.
        let cut = (128 - whole.leading_zeros()).saturating_sub(32);
        let top = (whole << (96 - cut)) | (steps >> cut);
        let sticky = u128::from(steps & ((1 << cut) - 1) != 0);
        let scale = f64::from_bits(u64::from(1023 + cut - 102) << 52);
        (top | sticky) as f64 * scale
    }
}

/// How the engine judged a request of a held band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Judged {
    /// It fits every load limit, and no load limit is crossed. In either mode a
    /// request at a pool that holds no worker passes too.
    Passed,
    /// A load limit is crossed, or the request does not fit one, and each of
    /// its pools holds a worker. Under `count-only` it is counted and
    /// placed.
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
    /// Zero while every load limit is open: the one word a request of a held
    /// band reads first. A bit a level says that a load limit is crossed
    /// for it ([`crossed_for`]), and one over them that a ticket waits
    /// ([`WAITS`]). Under entries that reserve room, or that may put a
    /// request out, one more stands for good ([`BANDED`]): such an
    /// admission is never open by this word, and its request reads the
    /// bits of its own band.
    latch: AtomicU32,
    /// The bands the admission holds, both inclusive.
    bands: (i32, i32),
    rules: Arc<[LoadLimitRule]>,
    sums: Box<[LoadLimitSums]>,
    /// The sends counted to each pool's workers since each one's last
    /// restate. The encoders' stay zero: no send is counted to one.
    since: [Sums; POOLS],
    /// The parts booked on each pool's load limits and not yet ended: a request
    /// its admission passed, from its judgment until its send is counted
    /// or it is given up ([`LoadLimits::book`]). An admission that keeps no
    /// booking books none ([`Hold::keeps`]).
    booked: [Sums; POOLS],
    /// The parts that requests are trying to book on each pool's load limits:
    /// each from its try until it stands booked or is taken back
    /// ([`LoadLimits::book`]). No load limit's use counts one.
    tried: [Sums; POOLS],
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
    /// The tokens left to prefill beside the first pool's three sums.
    left: LeftSums,
    /// What the admission's document says of the requests it holds.
    hold: Hold,
    /// The part of each load limit's room this host may use, in force, as
    /// a float's bits: the hold's own `share` where the document writes a
    /// number. Where the hold follows the count of hosts
    /// ([`Hold::FOLLOWS`]) the word is that count itself, as the engine
    /// stated it last ([`Admitted::turn`]), and zero until it states one.
    /// A judgment under a share reads it: under a count it takes this
    /// host's side that many times ([`Self::own_sides`]).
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
}

impl LoadLimits {
    /// The pool of the encoders of the plan `epd` ([`LoadLimitRule::pool`]).
    pub(crate) const ENCODERS: usize = 2;

    /// The load limits of `rules` over pools that hold nobody yet: every
    /// load limit is crossed until a worker is counted. A load limit of the
    /// encoders is the one that is not, from the load limits' first pass on
    /// ([`Self::encoders_absent`]). `of` is the model they are made for,
    /// and the value that will hold them: the list of the requests an
    /// arrival may put out keeps both, where the entries state that right.
    fn new(
        name: &str,
        bands: (i32, i32),
        rules: &Arc<[LoadLimitRule]>,
        hold: Hold,
        counts: &Arc<Counts>,
        of: (&str, &Weak<Self>),
    ) -> Self {
        // Crossed for every level the entries make: one where none reserves.
        let every = hold.entries.every_level();
        // The latch's own word of the entries, which no pass takes down.
        let banded = if hold.entries.banded() { BANDED } else { 0 };
        // Each word starts at zero: the bits of `0.0`.
        let sums = rules.iter().map(|_| LoadLimitSums {
            crossed: AtomicU32::new(every),
            ..LoadLimitSums::default()
        });
        Self {
            latch: AtomicU32::new(every | banded),
            bands,
            rules: Arc::clone(rules),
            sums: sums.collect(),
            since: Default::default(),
            booked: Default::default(),
            tried: Default::default(),
            members: Default::default(),
            floor: rules
                .iter()
                .find_map(|rule| rule.left.as_ref())
                .map_or(0, |count| count.floor()),
            left: LeftSums::default(),
            hold,
            // A hold that follows the count of hosts starts at zero, the
            // word its document's hold bears: its maker states the part in
            // force behind the making ([`Admitted::load_limits`]).
            share: AtomicU64::new(hold.share.to_bits()),
            name: name.into(),
            number: MADE.fetch_add(1, Relaxed) + 1,
            counts: Arc::clone(counts),
            hears_no_report: AtomicBool::new(false),
            outs: put_out::List::of(&hold.entries, of.0, of.1),
        }
    }

    /// The two parts of a load limit's use, and its ceiling beside them:
    /// what its workers held at their restates, and what this host added
    /// to the load limit ([`Self::added`]). The host's part is read
    /// first. A restate takes a member's sends out of the pool's sum
    /// behind the part that states them ([`Sums::less`]), so a read that
    /// finds them gone finds that part too: a request reads a send once
    /// or twice, and never in neither. What the workers held and the
    /// ceiling are read as one restate left the two
    /// ([`LoadLimitSums::whole`]). Neither part is under 0: every multiplier
    /// is above 0, and a value under 0 reads as 0.
    fn parts(&self, rule: &LoadLimitRule, sums: &LoadLimitSums) -> (f64, f64, f64) {
        let added = self.added(rule) + self.added_left(rule);
        let (held, ceiling) = sums.whole();
        (held, added, ceiling)
    }

    /// The sum of [`Self::parts`], and the ceiling.
    fn used(&self, rule: &LoadLimitRule, sums: &LoadLimitSums) -> (f64, f64) {
        let (held, added, ceiling) = self.parts(rule, sums);
        (held + added, ceiling)
    }

    /// What this host added to a load limit's own term since its workers'
    /// restates, beside [`Self::added`]: the tokens left to prefill of
    /// the parts booked, read first, and of the sends counted since.
    /// Nothing on a load limit that names no such term.
    fn added_left(&self, rule: &LoadLimitRule) -> f64 {
        if rule.uncached == 0.0 {
            return 0.0;
        }
        let left = self.left.booked.load(Acquire) + self.left.since.load(Acquire);
        left as f64 * rule.uncached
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

    /// What this host added to a load limit since its workers' restates: the
    /// parts booked and not yet sent, and the sends counted since. The
    /// booked parts are read first. A dispatch counts its send and then
    /// ends its booking ([`Sums::end`]), so a read that finds the booking
    /// gone finds the send: a request reads a part once or twice, and
    /// never in neither. A send that a restate took out of here stands in
    /// its worker's part from there, and the load limit keeps the sum of
    /// such sends apart ([`LoadLimitSums::whole_and_sent`]).
    fn added(&self, rule: &LoadLimitRule) -> f64 {
        let (since, booked) = (&self.since[rule.pool], &self.booked[rule.pool]);
        let ahead = (booked.requests.load(Acquire), booked.tokens.load(Acquire));
        let requests = ahead.0 + since.requests.load(Acquire);
        let tokens = ahead.1 + since.tokens.load(Acquire);
        requests as f64 * rule.terms.sent_requests + tokens as f64 * rule.terms.sent_tokens
    }

    /// Whether the admission holds the band `priority`.
    pub(crate) const fn holds(&self, priority: i32) -> bool {
        self.bands.0 <= priority && priority <= self.bands.1
    }

    /// Whether a load limit reads the encoders' pool ([`Self::ENCODERS`]).
    pub(crate) fn reads_encoders(&self) -> bool {
        self.rules.iter().any(|rule| rule.pool == Self::ENCODERS)
    }

    /// Whether a load limit of these counts a worker by its report alone
    /// ([`LoadLimitRule::reads_report`]). A host that hears no load report
    /// counts no worker on such a load limit, which stands crossed there
    /// for as long as its spec stands.
    pub(crate) fn reads_reports(&self) -> bool {
        self.rules.iter().any(LoadLimitRule::reads_report)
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
    /// no worker. A load limit of the encoders closes nothing then. No pass
    /// closes the latch by it ([`Self::latched`]), no judge reads it
    /// ([`Self::book`], [`Self::fits`]), and no ticket takes its turn by
    /// it ([`Self::unstaffed`], [`Self::unlisted`]). A host lends the
    /// encoders' list with a request that states an item. So until one
    /// comes, and between two lists, a request of the held bands is
    /// judged by its pair's load limits alone.
    ///
    /// The state is the pool's count of members alone
    /// ([`Self::members`]): zero, a list's count under the bit that says
    /// no list stands, or the one of a list with no worker. Nobody takes
    /// that bit of this pool at a read.
    fn encoders_absent(&self) -> bool {
        let members = self.members[Self::ENCODERS].load(Relaxed);
        members < 2 || members & UNLISTED != 0
    }

    /// Sets the latch by the load limits as they stand: a load limit is
    /// crossed while it counts no worker, from the moment its use reaches
    /// its ceiling, and until its use is at or under its reopen mark and
    /// under its ceiling. A
    /// load limit of the encoders is not crossed by the first of those
    /// while its pool holds no list with a worker
    /// ([`Self::encoders_absent`]). Its flag clears there, so it opens at
    /// its next list while its use is under its limit. Every restate ends
    /// here. A request may mark a load limit while this pass runs
    /// ([`Self::book`]), and the pass writes neither word over a mark that
    /// set its flag. It stores a load limit's flag only where its own word
    /// differs from the flag it read: where the two agree it stores
    /// nothing, so a mark laid behind that read stands. Behind its open it
    /// reads the flags once more, and closes the latch where one is set.
    ///
    /// Under entries that reserve a share, each level is crossed and clears
    /// by its own ceiling ([`BandEntries::ceiling_of`]): one bit a level in
    /// a load limit's flag and in the latch ([`crossed_for`]). A load limit
    /// that is crossed for a band is crossed for every band under it, whose
    /// ceiling is the lower. An admission that reserves nothing has one
    /// level, and the pass is the one of a single flag.
    fn latched(&self) {
        let entries = &self.hold.entries;
        let every = entries.every_level();
        let mut crossed = 0;
        for (rule, sums) in self.rules.iter().zip(&self.sums) {
            // The flag is read ahead of the load limit: where the pass's
            // word is the flag it read, it stores nothing, and a mark laid
            // behind this read stands.
            let was = sums.crossed.load(Relaxed);
            let (held, added, ceiling) = self.parts(rule, sums);
            let used = held + added;
            let mut is = 0;
            if sums.workers.load(Relaxed) == 0 {
                // A load limit that counts no worker is crossed. A load
                // limit of the encoders whose pool holds no list with a
                // worker is not: it closes nothing, and its flag clears
                // with its list.
                if !(rule.pool == Self::ENCODERS && self.encoders_absent()) {
                    is = every;
                }
            } else {
                // From the highest level down: a level that is crossed
                // closes every level under it.
                let mut over = false;
                for level in 0..entries.levels() {
                    let ceiling = entries.ceiling_of(level, ceiling);
                    over |= if was & crossed_for(level) == 0 {
                        reaches(used, ceiling, 0.0)
                    } else {
                        let mark = percent_of(ceiling, rule.reopen);
                        let at_mark = fits(used, mark, 0.0);
                        let back = at_mark && under(used, ceiling, 0.0);
                        !back
                    };
                    is |= if over { crossed_for(level) } else { 0 };
                }
            }
            // Beside this pass a request alone writes the flag, and it only
            // sets bits: the exchange fails only where a mark set one
            // behind the pass's read, and the pass then adds its own word
            // to the flag. It is the guard against a later writer that
            // clears a bit: the load limit counts as crossed for this pass
            // at every level the flag held or the mark left.
            if is != was
                && sums
                    .crossed
                    .compare_exchange(was, is, Relaxed, Relaxed)
                    .is_err()
            {
                is |= was | sums.crossed.fetch_or(is, Relaxed);
            }
            crossed |= is;
        }
        if crossed != 0 {
            self.latch.fetch_or(crossed, Relaxed);
        }
        let open = every & !crossed;
        if open != 0 {
            // Every flag stood clear of these levels above. A bit that is
            // set behind the open is a request's mark, and its close may
            // stand under the open: the latch closes again. The open
            // acquires what that close released, so it reads the mark it
            // wrote over.
            self.latch.fetch_and(!open, Acquire);
            let marked = self.sums.iter().map(|sums| sums.crossed.load(Relaxed));
            let marked = marked.fold(0, |all, flag| all | flag) & open;
            if marked != 0 {
                self.latch.fetch_or(marked, Relaxed);
            }
        }
    }

    /// Each load limit's rule beside its sums, in the document's order.
    fn limits(&self) -> impl Iterator<Item = (&LoadLimitRule, &LoadLimitSums)> {
        self.rules.iter().zip(&self.sums)
    }

    /// What a member holds of each load limit ahead of its first restate:
    /// nothing, one place a load limit.
    fn no_parts(&self) -> Vec<Option<(f64, f64, f64)>> {
        vec![None; self.rules.len()]
    }

    /// Counts the `part` of one send to a worker of `pool` since the
    /// worker's last restate.
    #[inline]
    fn add_since(&self, pool: usize, part: Part) {
        self.since[pool].add(part);
    }

    /// Counts the tokens `left` to prefill of one send beside its part
    /// ([`Self::add_since`]), under load limits that read them
    /// ([`Self::sized`]).
    #[inline]
    fn add_left_since(&self, left: i64) {
        self.left.since.fetch_add(left, Release);
    }

    /// Takes a member's sends since its last restate out of the sum of
    /// `pool`: `taken`, as the member's own sums held them
    /// ([`Sums::take`]).
    fn less_since(&self, pool: usize, taken: (i64, i64)) {
        self.since[pool].less(taken);
    }

    /// Takes the tokens `left` to prefill of those sends out of the load
    /// limits' sum of them ([`Self::add_left_since`]).
    fn less_left_since(&self, left: i64) {
        self.left.since.fetch_sub(left, Release);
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

/// A member's sends since its last restate, beside the pool's sum that
/// holds them too. The member holds these sums, and so does every table
/// of senders that names it ([`Senders`]). A send writes them for as long
/// as it holds such a table, and a member that leaves waits for no send.
/// When the last holder lets go, the sums take what they still hold out
/// of the pool's: no send stays in a pool's sum behind its member.
#[derive(Debug)]
struct Since {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    sums: Sums,
    /// The tokens left to prefill of those sends, under load limits that read
    /// them ([`LoadLimits::sized`]): the member's part of [`LeftSums::since`].
    left: AtomicI64,
}

impl Since {
    /// Takes the sends added so far out of the pool's sum.
    fn settle(&self) {
        self.load_limits.less_since(self.pool, self.sums.take());
        self.settle_left();
    }

    /// Takes the tokens left to prefill of the sends added so far out of
    /// the load limits' sum of them, behind the sends themselves.
    fn settle_left(&self) {
        if self.load_limits.sized() {
            let taken = self.left.swap(0, Acquire);
            self.load_limits.less_left_since(taken);
        }
    }
}

impl Drop for Since {
    fn drop(&mut self) {
        self.settle();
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
}

/// A worker object as a count of sends names its first row: its id and its
/// first rank. Two objects of one address, a rank each, are two.
type Key = (WorkerId, u16);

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
    /// Its newest report as a list's record states it, with the sample's
    /// instant on the engine's clock.
    report: Option<(LoadRow, u64)>,
    /// The instant of that report's sample, which tells a new report.
    sampled_at: Option<Instant>,
    /// That report's named values, one row of them, where a load limit of the
    /// document names a signal: empty until a report is read.
    cells: SignalCells,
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
            sampled_at: None,
            cells: SignalCells::default(),
            of: Vec::new(),
        }
    }

    /// Takes the worker's report of `loads` where its sample is new, and
    /// its named values under `columns`: the document's, where a load limit
    /// names a signal, and none where no load limit does. The values are made
    /// by the crate's one conversion of a report, so a load limit reads what a
    /// decision reads of the same report.
    fn read(
        &mut self,
        loads: &LoadSnapshot,
        clock: &DecisionClock,
        columns: &[SignalColumn],
    ) -> bool {
        let Some((report, sampled_at)) = loads.report_or_kept(self.worker.url()) else {
            return false;
        };
        if self.sampled_at == Some(sampled_at) {
            return false;
        }
        self.sampled_at = Some(sampled_at);
        self.report = Some(stated_report(report, sampled_at, self.role, clock));
        if !columns.is_empty() {
            let (ranks, cells) = (usize::from(self.ranks), &mut self.cells);
            stated_signals(report, sampled_at, ranks, columns, clock, cells);
        }
        true
    }

    /// Restates the worker's part in every load limit that counts it: a worker
    /// a decision would not take ahead of its overload veto is in no sum.
    fn restate(&mut self, (id, first): Key, now_micros: u64, max_age_micros: u64) {
        let ready = object_stated(&*self.worker).0.routable_ignoring_overload();
        let worker = &self.worker;
        let (ranks, report) = ((first, self.ranks), self.report);
        let cells = self.cells.row(0).unwrap_or_default();
        for member in &mut self.of {
            // The member's sends so far are read by its new part. They
            // leave its pool's sum behind that part, so a request judged
            // between the two reads them twice, and never in neither.
            let taken = member.since.sums.take();
            let (load_limits, pool) = (&member.load_limits, member.pool);
            // The tokens left to prefill of those sends go the same way.
            let left = load_limits
                .sized()
                .then(|| member.since.left.swap(0, Acquire));
            let rules = load_limits.limits().zip(&mut member.parts);
            for ((rule, sums), part) in rules.filter(|((rule, _), _)| rule.pool == pool) {
                let part_now = || {
                    rule.part(
                        id,
                        ranks,
                        (worker, report.as_ref()),
                        cells,
                        now_micros,
                        max_age_micros,
                    )
                };
                sums.restated(part, ready.then(part_now).flatten());
            }
            load_limits.less_since(pool, taken);
            if let Some(left) = left {
                load_limits.less_left_since(left);
            }
        }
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
    fn stand_as(&mut self, worker: &Arc<dyn Worker>) {
        let of = std::mem::take(&mut self.of);
        *self = Self {
            of,
            ..Self::of(worker)
        };
    }

    /// Joins `pool` of `load_limits` where the worker stands in it not
    /// yet: with no send counted since and no part in a load limit.
    fn join(&mut self, load_limits: &Arc<LoadLimits>, pool: usize) {
        let stands =
            |member: &Member| member.pool == pool && Arc::ptr_eq(&member.load_limits, load_limits);
        if !self.of.iter().any(stands) {
            let since = Since {
                load_limits: Arc::clone(load_limits),
                pool,
                sums: Sums::default(),
                left: AtomicI64::new(0),
            };
            self.of.push(Member {
                load_limits: Arc::clone(load_limits),
                pool,
                since: Arc::new(since),
                parts: load_limits.no_parts(),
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

    /// Whether the worker stands in a pool.
    fn in_a_pool(&self) -> bool {
        !self.of.is_empty()
    }

    /// Each rank the object stands for, from `first`, beside the sums of
    /// its sends in every pool it stands in: where a send to that rank is
    /// counted.
    fn senders(
        &self,
        (id, first): Key,
    ) -> impl Iterator<Item = ((WorkerId, u16), Arc<[Arc<Since>]>)> {
        let pools = self.of.iter().map(|member| Arc::clone(&member.since));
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

/// What the restates keep, under one lock that no request waits for
/// beyond a list's first ask.
#[derive(Debug, Default)]
struct Kept {
    known: Vec<Known>,
    workers: FxHashMap<Key, Held>,
}

/// What a send adds to, by the worker and the rank it went to: that
/// worker object's pools, each as the member's own sums beside its pool's
/// ([`Since`]). A table holds the sums of each member it names: a member
/// that left is written under it still, and settled when it falls.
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
    /// Whether a limit of the list states the budget of an input kind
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
    /// The turns' own lock: one turn runs at a time ([`Self::turn`]).
    turning: Mutex<()>,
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
            senders: ArcSwap::default(),
            kept: Mutex::default(),
            bookings: booked::Bookings::default(),
            columns: Box::default(),
            untold: Vec::new(),
            sized: false,
            listed: ArcSwap::default(),
            listed_born: AtomicU64::new(0),
            keeps: false,
            hears_no_report: AtomicBool::new(false),
            alone: false,
            follows: false,
            hosts: AtomicU32::new(0),
            turning: Mutex::default(),
        }
    }

    /// Whether a load limit of an admission reads the tokens left to
    /// prefill: the load limits then take a send by the holding its
    /// decision states ([`Self::sent_left`]). Under any other document a
    /// send reaches the load limits whole ([`Self::sent`]), and pays one
    /// test for this word where a count of its profile credits a remainder.
    pub(crate) const fn sized(&self) -> bool {
        self.sized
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

    /// Whether a limit of an admission that is on states the budget of an
    /// input kind ([`Limit::takes_estimate`]). A request of such a list is
    /// charged by the estimate of its cached part, where its decision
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

    /// Whether an admission states a load limit: the load limits read each
    /// send.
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
        let rules = || {
            self.admissions
                .iter()
                .flat_map(|admission| admission.rules.iter())
        };
        let loads = rules().any(|rule| rule.loads || rule.sent.is_some() || rule.left.is_some());
        let mut limits = self.limited.iter().flat_map(|limited| &*limited.limits);
        let sizes = rules().any(|rule| rule.terms.sizes_sends() || rule.left.is_some());
        (loads, sizes || limits.any(Limit::counts_tokens))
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
        self.hears_no_report.store(true, Relaxed);
        for known in &self.kept.lock().known {
            known.load_limits.hear_no_report();
        }
    }

    /// The load limits of `admission` for `model`, made at the model's first
    /// ask: an admission keeps its load limits' sums for each model.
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
                &counts,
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
            load_limits.share.store(of.part.load(Relaxed), Relaxed);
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

    /// A list of `load_limits`' pool `pool` was asked first: its workers, known
    /// to decisions by the ids beside them, stand in the pool from here
    /// on, beside those of every other list of the pool that still stands.
    /// Each is read its report of `loads` and restated, so the request
    /// that asked first is judged over the pool it reads.
    ///
    /// `cut` are the places of the list that stand in the pool, ascending,
    /// where the admission's bindings hold their workers to labels: the
    /// workers a decision of theirs can take. No other worker of the list
    /// is a member, so no report and no send of one moves a load limit. `None`
    /// is the whole list.
    pub(crate) fn staffed(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        (workers, ids, cut): (&Workers, &[WorkerId], Option<&[u32]>),
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) {
        let mut kept = self.kept.lock();
        let Kept {
            known,
            workers: held,
        } = &mut *kept;
        let Some(known) = known
            .iter_mut()
            .find(|known| Arc::ptr_eq(&known.load_limits, load_limits))
        else {
            return;
        };
        let ranks = workers
            .iter()
            .map(|worker| stated_rank(&worker.metadata().spec));
        let of_the_cut = |place: &u32| cut.is_none_or(|cut| cut.binary_search(place).is_ok());
        let keys = (0..).zip(ids.iter().copied().zip(ranks));
        let listed = keys.zip(workers.iter());
        let members: Vec<_> = listed.filter(|((place, _), _)| of_the_cut(place)).collect();
        let keys: Box<[(u32, Key)]> = members.iter().map(|(key, _)| *key).collect();
        for ((_, key), worker) in members {
            let held = held.entry(key).or_insert_with(|| Held::of(worker));
            if !held.holds(worker) {
                // The address registered again: the list asked last holds
                // the object that stands, and its report is read anew. A
                // list asked behind its successor holds it only while it
                // stands: a whole pass gives the entry of a list that fell
                // the object a standing list names.
                held.stand_as(worker);
            }
            held.join(load_limits, pool);
        }
        // The pool's members are listed ahead of the pass that reads their
        // counts of sends: a place over a list that names one of them
        // owes its send from the next number on ([`Self::lists_one`]).
        self.list(keys.iter().map(|(_, (id, _))| *id));
        known.lists[pool].push((Arc::downgrade(workers), keys));
        self.restated(&mut kept, loads, clock, now, true);
    }

    /// A load snapshot was published: each worker whose report is new in
    /// `loads` is restated, and no other. A host calls it at each
    /// publication of its load channel; a snapshot told twice restates
    /// nothing the second time.
    pub(crate) fn reported(&self, loads: &LoadSnapshot, clock: &DecisionClock, now: Instant) {
        self.restated(&mut self.kept.lock(), Some(loads), clock, now, false);
    }

    /// The upkeep's pass, once a second: every worker is restated, so a
    /// stale report and a worker that turned not ready leave the sums. A
    /// worker no standing list names leaves its pool here.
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
            self.restated(&mut kept, None, clock, now, true);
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

    /// Whether an admission's part follows the count of hosts that decide
    /// alone (`share: auto`) and its amounts stand at no count yet: each
    /// reads a share of 0 until the engine's first turn ([`Self::turn`]).
    /// `false` from that turn on, and for a document none of whose
    /// admissions follows.
    pub(crate) fn awaits_hosts(&self) -> bool {
        self.follows && self.hosts.load(Acquire) == 0
    }

    /// States the amounts of the admissions that follow the count of
    /// hosts anew, for the hosts that decide alone as `stated` reads
    /// them, this one among them: each such admission's part is 1 over
    /// that count. A limit's amount is divided by the count itself
    /// ([`Limit::turn`]), and a load limit's test takes this host's side
    /// that many times ([`LoadLimits::own_sides`]). A count the amounts
    /// stand at already changes nothing,
    /// and neither does a document none of whose admissions follows.
    /// Zero says that no count is stated, and changes nothing either:
    /// until a first count the part is zero, as the admission was built.
    /// A rate limit then keeps each request out for one second
    /// ([`Limit::following`]), and a load limit passes one request where
    /// its room holds it and the host's own side is empty, as at any
    /// part; one under a ceiling of infinity passes every request.
    ///
    /// A rate limit's budget turns as a pushed document's does: its
    /// counters are settled at `now` by the amounts that stood, and keep
    /// what was spent ([`Limit::turn`]). A hold's load limits read the new
    /// part from their next judgment on, those of every model made so
    /// far and those made later ([`Self::load_limits`]). Nothing placed is
    /// taken back: a host that stands over a smaller part places nothing
    /// more until its own side has fallen.
    ///
    /// The engine calls it where it puts a document in force, ahead of
    /// the document's first request, and at its upkeep. No request does.
    /// A lock of the turns' own is held for the call, so one turn runs at
    /// a time. The limits turn outside the restates' lock, as the
    /// upkeep's pass walks them ([`Self::swept`]): a settle walks a table
    /// by tenant, and no report and no model's first request waits on it.
    /// That lock is held for the holds' parts alone.
    ///
    /// The count is read again under the turns' lock: of two turns that
    /// meet, the upkeep's and a new document's, the later one reads the
    /// count stated last, so no earlier count is put in force behind it.
    /// One order stays, since the count is tested ahead of the lock too: a
    /// count that moves to a second value and back while one turn settles
    /// its limits. The other turn then finds the first value standing
    /// and returns, and the first puts the second in force: it stands
    /// until the next upkeep, a second at the most.
    pub(crate) fn turn(&self, stated: impl Fn() -> u32, clock: &DecisionClock, now: Instant) {
        let stands = |hosts: u32| hosts == 0 || self.hosts.load(Relaxed) == hosts;
        if !self.follows || stands(stated()) {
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
            for (at, of) in self.admissions.iter().enumerate() {
                if !of.hold.follows() {
                    continue;
                }
                of.part.store(among, Relaxed);
                let made = kept.known.iter().filter(|known| known.admission == at);
                for known in made {
                    known.load_limits.share.store(among, Relaxed);
                }
            }
        }
        self.hosts.store(hosts, Release);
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

    /// Restates the workers: each whose report is new in `loads`, and
    /// every worker where `whole`. A whole pass settles membership first:
    /// a pool is the workers of its lists that stand.
    fn restated(
        &self,
        kept: &mut Kept,
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
        whole: bool,
    ) {
        let now_micros = clock.micros(now);
        let Kept { known, workers } = kept;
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
                        held.stand_as(stands);
                    }
                }
                // A member that leaves is in no sum from here on. Its part
                // and its capacity leave first, and its sends since its last
                // restate leave the pool's sum behind them: a request judged
                // between the two reads those sends still, under the limit
                // that counts the member no more. A send that holds a table
                // from before this pass lands on the member's sums still:
                // they settle it when the last such table falls.
                for mut member in leave {
                    let sums = member.load_limits.limits().zip(&mut member.parts);
                    sums.for_each(|((_, sums), part)| sums.restated(part, None));
                    member.since.settle();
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
        for (key, held) in workers.iter_mut() {
            let new = loads.is_some_and(|loads| held.read(loads, clock, &self.columns));
            if new || whole {
                held.restate(*key, now_micros, self.max_age_micros);
            }
        }
        self.latched(known);
    }

    /// Where every restate ends: each load limits' latch is set by the
    /// sums as they stand, and a load limit's turn is said. It is said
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

    /// Restates the workers that `went` names and no other: the target of
    /// a request that an arrival put out, at an end of its placement. A
    /// single names one worker, and a pair its two.
    ///
    /// The end of a send moves no load limit's use: the send stands in its
    /// worker's part until that worker is restated, by a report or by the
    /// upkeep's pass. A request that was put out leaves its room to a
    /// ticket in the call that ends it. So that call restates the
    /// request's own workers first, and the ticket is judged by sums that
    /// read the request no more.
    ///
    /// It takes the restates' lock and lets it go, as a report and the
    /// upkeep's pass do, ahead of the lock of the file of tickets: none of
    /// the three holds both. Out of line and cold: no other request runs
    /// it.
    #[cold]
    #[inline(never)]
    pub(crate) fn restated_of(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
    ) {
        let now_micros = clock.micros(now);
        let decode = went.pair.map(|pair| (pair.decode_id, pair.decode_dp_rank));
        let mut kept = self.kept.lock();
        let Kept { known, workers } = &mut *kept;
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
                    held.restate(key, now_micros, self.max_age_micros);
                }
            }
        }
        self.latched(known);
    }

    /// Counts one send to the rank `rank` of `worker`: its part is added
    /// to each pool that worker object stands in. A worker no load limit counts
    /// adds nothing. The table read here is held until the adds are done:
    /// a member it names may leave meanwhile, and its sums settle this
    /// send when the last table that names them falls ([`Since`]).
    pub(crate) fn sent(&self, worker: WorkerId, rank: u16, part: Part) {
        self.sent_as(worker, rank, part, None);
    }

    /// [`Self::sent`] for a send whose decision states that its worker
    /// holds `held` tokens of the prompt: the engine counts a send so
    /// where one of its counts credits a remainder. Load limits that read the
    /// tokens left to prefill take the send at them too, by the rule and
    /// the floor of the count they read ([`LoadLimits::left`]): what that count
    /// states of the send at its worker's next restate. A send that
    /// states no holding counts whole there, as in that count.
    pub(crate) fn sent_left(&self, worker: WorkerId, rank: u16, part: Part, held: u32) {
        self.sent_as(worker, rank, part, Some(held));
    }

    /// The one body of [`Self::sent`] and [`Self::sent_left`], built once
    /// for each: a send with no word of a holding moves the two sums of
    /// each pool and nothing else, as before.
    #[inline(always)]
    fn sent_as(&self, worker: WorkerId, rank: u16, part: Part, held: Option<u32>) {
        if let Some(pools) = self.senders.load().get(&(worker, rank)) {
            // A case's step runs here, between the table's read and the adds.
            #[cfg(test)]
            tests::run_the_set_step();
            for since in &**pools {
                // The pool's sum first, the member's second: a restate
                // lessens the pool by what the member's sum held, so it
                // takes this part only once the pool has it.
                since.load_limits.add_since(since.pool, part);
                since.sums.add(part);
                // The first pool's load limits alone name their own term.
                let load_limits = &since.load_limits;
                if let Some(held) = held.filter(|_| since.pool == 0 && load_limits.sized()) {
                    let left = i64::from(load_limits.left(part.tokens, held));
                    load_limits.add_left_since(left);
                    since.left.fetch_add(left, Release);
                }
            }
        }
    }

    /// Counts the dispatch of a side that no count of sends takes: one its
    /// sessions rule keeps from the profile
    /// ([`stages_hear`](crate::engine::lease_events::stages_hear)). Each of
    /// the admissions' own counts of the side's pool takes it once, as each
    /// count of sends takes a send its stages hear. Its caller adds the
    /// send to the load limits' sums behind this ([`Self::sent`]): a
    /// restate takes those sums first and reads the counts second, so it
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
        self.uses_told(|load_limit, _, _| each(load_limit));
    }

    /// [`Self::uses`], with the word of a load limit that closes nothing
    /// beside each: a load limit of the encoders whose pool holds no list
    /// with a worker ([`LoadLimits::encoders_absent`]). The series' page
    /// reads that word: such a load limit's ratio reads 0, where every
    /// other load limit that counts no worker reads 1. Then whether the use
    /// [`reaches`] the ceiling.
    pub(crate) fn uses_told(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>, bool, bool)) {
        for known in &self.kept.lock().known {
            let Some(admission) = self.admissions.get(known.admission) else {
                continue;
            };
            let load_limits = &known.load_limits;
            for (rule, sums) in load_limits.limits() {
                // A load limit that counts nothing in this host is told to
                // nobody.
                if load_limits.counts_nothing(rule) {
                    continue;
                }
                let (used, ceiling) = load_limits.used(rule, sums);
                let reached = reaches(used, ceiling, 0.0);
                let workers = sums.workers.load(Relaxed);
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
                };
                each(told, idle, reached);
            }
        }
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
    /// It fit every load limit, and no load limit was crossed. In either mode a
    /// request at a pool with no worker counts here too: it passes with
    /// nothing booked and is shed with no endpoint. Under `enforce` this
    /// is a request's first answer, one that passed at once with its
    /// part booked: a request that passes at its ticket's turn was
    /// counted once, as [`Self::Held`].
    Passed,
    /// A load limit was crossed, or the request did not fit one, and each of
    /// its pools held a worker. Under `count-only` the request was placed
    /// all the same.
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
    /// What the load limit's workers hold. At `ceiling` the load limit is
    /// crossed, as the engine's test of a bound reads the two: a sum of
    /// decimals can read a step under `ceiling` there. A load limit of the
    /// encoders whose pool holds no list with a worker reads zero of zero,
    /// and closes nothing.
    pub used: f64,
    /// What they can hold: each one's limit less the headroom. Infinity
    /// under a limit of `load.max_running` while a counted worker states
    /// no running window: such a load limit holds nobody.
    pub ceiling: f64,
    /// The workers the load limit counts. Zero says its reports are stale, or
    /// that the encoders' pool holds no list with a worker.
    pub workers: u32,
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/admission/tests.rs"]
mod tests;
