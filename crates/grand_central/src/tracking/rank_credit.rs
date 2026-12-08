//! The credit of the sends to one rank since its last report, and the table
//! that finds a rank's credit.
//!
//! `RankCredit` holds one rank's sends, `RankTable` finds a rank's entry and
//! `Credits` is the tally built of the two. The sent record beside this file
//! (`dispatch_credit`) keeps one tally for a profile's count of sends, and
//! the `resident-work` scorer keeps a tally of its own.

use std::{
    cell::Cell,
    collections::VecDeque,
    hash::BuildHasher,
    sync::{
        atomic::{AtomicI64, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
};

use arc_swap::ArcSwap;
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxBuildHasher;

#[cfg(feature = "in-process")]
use crate::engine::decision::Share;
use crate::{
    engine::{
        decision::Target,
        view::{tokens_or_text, WorkerId},
    },
    tracking::lease::{Lease, Membership, Side},
};

/// The dispatches credited to one rank since its last load report, oldest
/// first within each lane. What a decision reads (the held token-work and
/// requests) rides
/// one atomic word, so deciding threads read a row without a lock. The
/// dispatches themselves sit in [`DISPATCH_LANES`] lanes, each behind its own
/// lock and fed by the threads mapped to it: concurrent dispatches to one row
/// (deciders that read the same minimum book the same rank) rarely share a
/// lock. A row past its bound keeps its oldest dispatches as two folds
/// ([`Folds`]) and counts each of them still. `oldest_micros` tells a
/// decision whether a release through its report's sample has work, with
/// no lock taken.
///
/// The locks have one order: a lane's, then the folds'. A settle, a release,
/// a read of the row's dispatches one by one and a copy's read hold the
/// eight lanes in lane order, and fold what waits past the bound first
/// ([`RankCredit::settle_held`]). A release and a read one by one take the
/// folds' lock for that where two of the row's words say it holds a fold
/// or a dispatch past its bound ([`RankCredit::folds_idle`]: the folds'
/// count and the held word's). While the held word's count holds
/// ([`LANES_MOST`]), neither finds a dispatch that waits. A copy's read
/// takes the lock always, and finds none whatever the word counts. A
/// copy lays what it read on a row no thread shares yet: a lane's
/// dispatches under that lane's lock, the folds under the eight and the
/// folds' own. A copy that is told on lays it while it holds the row it
/// read ([`RankCredit::copy_marked`]): that order runs from the row read
/// to the copy's row, and never back. A record holds one lane alone.
/// None is taken behind the folds' lock.
#[derive(Debug)]
pub(crate) struct RankCredit {
    /// The held token-work in the high bits and the held requests in the low
    /// [`REQUEST_BITS`]: one word, so a reader never sees a torn pair.
    held: AtomicU64,
    /// How many of the held dispatches were recorded at no tokens: those
    /// of a lease that states no size, in a count of sends. As wide as the
    /// held word's count of requests, which bounds it. A word of its own,
    /// written behind the held word at a record and lowered ahead of it
    /// where dispatches go, at a release and at a settle
    /// ([`Self::unprice`], [`Self::take_fold_out`]), so it never counts a
    /// dispatch the held word does not. The held word's subtraction there
    /// is a `Release` and the read of both words loads the held word with
    /// `SeqCst`, so a reader finds that order on every target. A read
    /// loads the two words apart: across a record it may see one without
    /// the other for the dispatch in flight, and across a release or a
    /// settle for each dispatch that its held word counts and that goes
    /// between its two loads.
    unsized_held: AtomicU16,
    /// The estimates of the held dispatches that stated no size, summed:
    /// what a reader that prices such a send by its text adds to the
    /// stated token-work ([`Self::counts_through`]). A word of its own,
    /// kept as the count beside it is: raised behind the held word at a
    /// record, and lowered ahead of it at a release and at a settle,
    /// whose subtraction from the held word is a `Release`. A read loads
    /// the held word with `SeqCst` and this one behind it. Across a
    /// record it may see a dispatch in one word and not in the other: its
    /// request without its estimate, or the estimate of a dispatch that
    /// landed behind the read of the held word. Across a release or a
    /// settle it may miss the estimate of a dispatch the held word it
    /// loaded still counts, and reads that send at no tokens: each such
    /// dispatch that goes between its two loads. It never adds the
    /// estimate of a dispatch the held word has let go.
    estimated_held: AtomicU64,
    /// The lowest of the lanes' front instants and the folds';
    /// `u64::MAX` when none. A dispatch lowers it under its lane's lock; a
    /// release recomputes it under every lane's lock, so it never reads
    /// above any lane's front. Where a read is called for it holds no
    /// more than [`READ_CALLED_FOR`].
    oldest_micros: AtomicU64,
    /// The dispatches the folds hold: what a dispatch past the bound reads
    /// of the folds with no lock of theirs. Stored under every lane's lock
    /// and read under one lane's, so a reader finds it as the last settle
    /// or release left it.
    folded: AtomicU32,
    /// The row's oldest dispatches past its bound.
    folds: Mutex<Folds>,
    lanes: [DispatchLane; DISPATCH_LANES],
}

/// What a lane holds of one dispatch's size: the tokens its lease stated,
/// or, for a lease that stated none, an estimate of them. The mark of an
/// estimate is the top bit of the size's own 32, so a size is held under
/// that bit at the write, stated or estimated: a size of 2^31 and more is
/// held as the largest under it. A stated one is then neither read as an
/// estimate nor taken out of the estimates' word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SendSize(u32);

impl SendSize {
    /// The mark of an estimate.
    const ESTIMATE: u32 = 1 << 31;
    /// The largest size held, stated or estimated.
    const MOST: u32 = Self::ESTIMATE - 1;

    /// A dispatch whose lease stated `tokens`. One of no tokens stated no
    /// size: it is held as an estimate of none.
    pub(crate) const fn stated(tokens: u32) -> Self {
        match tokens {
            0 => Self(Self::ESTIMATE),
            tokens if tokens > Self::MOST => Self(Self::MOST),
            tokens => Self(tokens),
        }
    }

    /// A dispatch whose lease stated no token count, at `estimate` tokens.
    pub(crate) const fn estimated(estimate: u32) -> Self {
        let held = if estimate > Self::MOST {
            Self::MOST
        } else {
            estimate
        };
        Self(Self::ESTIMATE | held)
    }

    /// The size of `lease`'s dispatch in a count of sends: the tokens it
    /// states, and for a lease that states none its text's bytes over four
    /// as an estimate ([`Lease::prompt_size`]). A lease a frame's one count
    /// made states that count.
    pub(crate) const fn of(lease: &Lease) -> Self {
        Self::stating(lease.tokens, lease.bytes)
    }

    /// The size of a dispatch whose request stated `tokens`, and `bytes`
    /// of text where it stated none: what a lease states of its request
    /// ([`Self::of`]), for a send that no lease states.
    pub(crate) const fn stating(tokens: u32, bytes: u32) -> Self {
        match tokens {
            0 => Self::estimated(tokens_or_text(0, bytes)),
            tokens => Self::stated(tokens),
        }
    }

    /// Whether the dispatch stated no size.
    const fn is_unsized(self) -> bool {
        self.0 & Self::ESTIMATE != 0
    }

    /// The tokens the dispatch stated: none for one that stated no size.
    pub(crate) const fn tokens(self) -> u32 {
        if self.is_unsized() {
            0
        } else {
            self.0
        }
    }

    /// The estimate of a dispatch that stated no size: none for one that
    /// stated its size.
    pub(crate) const fn estimate(self) -> u32 {
        if self.is_unsized() {
            self.0 & Self::MOST
        } else {
            0
        }
    }

    /// The tokens a document's `sent.` terms read of the dispatch: the
    /// ones it stated, or its estimate where it stated none. What a row
    /// took of the send, and what the send's end gives back.
    #[cfg(feature = "in-process")]
    pub(crate) const fn read(self) -> u32 {
        self.0 & Self::MOST
    }
}

/// A lane's dispatches: the instant and the size of each, oldest first.
/// The one type that holds them: a record holds a dispatch here, and a
/// release and a settle let the oldest go. Its lane's lock guards it.
#[derive(Debug, Default)]
struct Dispatches(VecDeque<(u64, SendSize)>);

impl Dispatches {
    /// Holds one dispatch of `size` made at `at_micros`.
    ///
    /// It lands at its instant's place: a dispatch that waited for its
    /// lane's lock, or one a stepped clock dated earlier, lands behind a
    /// later one, and the release and the settle read a lane from its
    /// oldest. Instants mostly rise, so the newest is asked
    /// first: a dispatch no older than it is a push, and the place is
    /// searched for the one that is.
    // In line at its callers: as a call it costs each record of a send 12
    // instructions, counted with Callgrind.
    #[inline(always)]
    fn hold(&mut self, at_micros: u64, size: SendSize) {
        let newest = self.0.back().map(|&(held_at, _)| held_at);
        if newest.is_some_and(|newest| newest > at_micros) {
            let at = self.0.partition_point(|&(held_at, _)| held_at <= at_micros);
            self.0.insert(at, (at_micros, size));
        } else {
            self.0.push_back((at_micros, size));
        }
    }

    /// The instant of the oldest dispatch held.
    fn oldest(&self) -> Option<u64> {
        self.0.front().map(|&(at, _)| at)
    }

    /// The instant of the newest dispatch held.
    fn newest(&self) -> Option<u64> {
        self.0.back().map(|&(at, _)| at)
    }

    /// Lets the oldest dispatch go where it was made at or before
    /// `through_micros`, and hands back its instant and its size.
    fn let_go(&mut self, through_micros: u64) -> Option<(u64, SendSize)> {
        let &(at, size) = self.0.front()?;
        if at > through_micros {
            return None;
        }
        self.0.pop_front();
        Some((at, size))
    }

    /// How many dispatches it holds.
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// One lane of a row's dispatches, on a cache line of its own: the threads
/// mapped to it append here, and its traffic never invalidates another lane.
/// A lane's lock and its dispatches leave 24 bytes of the line, and the
/// row's head has no word to spare on its two lines: the first lane's
/// hold the row's ended sends ([`Ended`]), the second lane's what its far
/// bound let go ([`RankCredit::gone`]), and the third lane's the row's
/// mark ([`RankCredit::copied`]). A send and an end read that mark only
/// where a copy took the row's tally ([`Credits::copy_told`]): under any
/// other tally they read no word of the third lane's line. No other
/// lane's are read.
#[derive(Debug, Default)]
#[repr(align(64))]
struct DispatchLane {
    dispatches: Mutex<Dispatches>,
    ended: Ended,
}

/// A row's ended sends: the requests and the tokens of the sends whose
/// requests ended while the row held them, and the instant they count
/// behind ([`RankCredit::send_ended`]). An admission's load limit reads the
/// row's sends less these ([`RankCredit::ended_so_far`]), and no other
/// reader asks: a stage reads the row as it did.
///
/// The sums are signed. What the far bound lets go leaves them too, ended
/// or not, so the held sends less the ended ones stay the sends in flight
/// past that bound ([`RankCredit::settle_held`]). The row keeps what went
/// that way in a second set of these words, and a start lays it out of
/// the sums again while it falls short of those sends
/// ([`RankCredit::gone_behind`]).
///
/// The instant is the one the row's last release ran through
/// ([`RankCredit::start_ended`]), or the note of the worker's last
/// membership change where the row stands for a rank again
/// ([`Credits::forget`]). Zero for a row of neither: every send it
/// records ends here, in whatever order the decisions and the sends
/// came. It never goes back.
///
/// A release through that instant or an earlier one starts nothing, so
/// no part of the sums stands for a send that such a release lets go.
/// The end of one takes nothing, one born ended adds nothing
/// ([`RankCredit::record_told`]), and a row that reads its sends as
/// ended lets them go first ([`RankCredit::end_held`]). Of what the far
/// bound lets go, only a send made behind the instant takes its part
/// out ([`RankCredit::settle_held`]). The row then holds a send made no
/// earlier, and the release that reaches that one starts the sums.
#[derive(Debug, Default)]
struct Ended {
    since: AtomicU64,
    sends: [AtomicI64; 2],
}

/// Lanes per rank row. A deciding thread keeps the lane it drew first; a
/// host with more deciding threads than lanes shares them.
const DISPATCH_LANES: usize = 8;

/// Entries kept per rank row between reports: a dispatch in a lane is one
/// entry, and a fold is one ([`Folds`]). A row past the bound folds its
/// oldest dispatches, by instant across the lanes, and counts each of them
/// still: the newest keep an entry each, and a decision spreads its sends
/// by what every row was sent. The entries are counted at a settle. Between
/// two settles the dispatches past the bound wait in their lanes
/// ([`SETTLE_BATCH`]), and a settle of a row whose folds hold their most
/// lets go what its lanes hold past their newest 8,192 ([`FOLDED_MOST`]).
pub(crate) const RANK_CREDIT_KEPT: u64 = 8_192;

/// The low bits of [`RankCredit::held`] that count requests, with the
/// token-work above them: room for [`LANES_MOST`] dispatches in the lanes
/// and [`FOLDED_MOST`] in the folds.
const REQUEST_BITS: u32 = 16;
const REQUEST_MASK: u64 = (1 << REQUEST_BITS) - 1;

/// The dispatches a row's lanes hold at most: the bound, the ones that wait
/// for a settle ([`WAITING_MOST`]) and one dispatch a deciding thread. The
/// share leaves 7,168 for those threads: the held word's count fills for no
/// host whose threads that record into one row at once are fewer. The
/// row's folds take the rest of the count.
const LANES_MOST: u64 = 1 << 14;

/// The dispatches a row's two folds hold at most: the held word's count
/// less the lanes' share, 49,152, six times the bound. Folds that stand
/// there take no more: a settle then lets go what the lanes hold past
/// their newest 8,192 dispatches ([`RankCredit::settle_held`]), the ones a
/// row kept before it counted on. So such a row counts at most 57,344
/// dispatches behind a settle, and no fewer than a row that keeps its
/// newest 8,192 and no fold.
const FOLDED_MOST: u64 = (1 << REQUEST_BITS) - LANES_MOST;

/// How many dispatches a row's lanes hold past 8,192 ahead of one settle
/// ([`RankCredit::settle`]): the dispatch that makes them this many takes
/// the row's eight locks and the folds' and settles. The settle folds
/// them as far as the folds have room, and one more for each fold that
/// stands behind it, which is an entry of the bound itself: 257 or 258
/// dispatches where one thread feeds the row and the folds take them
/// all. A larger batch takes the locks less often and holds them
/// longer, since a settle moves its batch under them; this one is a
/// thirty-second of the bound.
const SETTLE_BATCH: u64 = 256;

/// The dispatches past the bound a row lets wait before every further
/// dispatch settles them itself: four batches. The dispatch whose turn it
/// was to settle takes the eight locks behind the dispatches that land
/// meanwhile, so under many callers more than one batch can wait. Past
/// four, each caller waits for the locks in its own turn: the lanes hold
/// this many past the bound and one dispatch a caller, and no more.
const WAITING_MOST: u64 = 4 * SETTLE_BATCH;

/// What a row's oldest instant holds where a read is called for: the lowest
/// value above the instant a read of no sample releases through.
///
/// The first dispatch past the bound of a row that holds no fold lowers the
/// word to it ([`RankCredit::past_bound`]): the fold its settle bears is the
/// row's first, and the first read with a sample is to release that fold or
/// seal it ([`Folds`]). A release stores it again where it leaves a first
/// fold unsealed, as a release through instant zero does, and a copy lays
/// it with such a fold ([`RankCredit::hold_folds`]).
///
/// Two places compare the word. A read compares it with the instant it
/// releases through ([`RankCredit::reaches`]): at the mark every read with
/// a sample takes the release, and a read of no sample takes none. A record
/// lowers the word to its dispatch's instant where that is earlier, so the
/// mark stays under every instant but zero. The release never reads the
/// word: it stores the lowest instant the row holds once the first fold is
/// released or sealed ([`RankCredit::release_held`]). None of them takes
/// the mark for the time of a dispatch: one dated at the mark's own
/// instant is let go by the release the mark calls for.
///
/// The call is stored behind the dispatch's count, under its lane's lock.
/// A read that loads the count between the two takes no release: it counts
/// the dispatch, and the read behind it seals. The first fold then takes
/// as many more of the row's oldest dispatches as landed between those
/// two reads.
///
/// A report sampled at the clock's origin is read as no sample: a row
/// without a report is read through instant zero too.
const READ_CALLED_FOR: u64 = 1;

// The held word's token-work holds every dispatch its count holds at the
// largest size: a size is held under 2^31.
const _: () = assert!(REQUEST_BITS + 31 <= u64::BITS - REQUEST_BITS);
const _: () = assert!(RANK_CREDIT_KEPT + WAITING_MOST < LANES_MOST);

/// A row's oldest dispatches as one entry of its bound: what they sum to,
/// dated at the newest of them. A report sampled at or after that instant
/// reflects them all, so a release lets the fold go whole.
#[derive(Clone, Copy, Debug, Default)]
struct Fold {
    /// The instant of the newest dispatch folded in.
    newest_micros: u64,
    /// The token-work of the folded dispatches that stated a size.
    tokens: u64,
    /// The estimates of those that stated none, summed.
    estimates: u64,
    /// The dispatches folded in: none where the fold does not stand. In
    /// 32 bits: a fold that stands holds [`FOLDED_MOST`] at the most, and
    /// the dispatches one settle lets go are summed as a fold, exactly
    /// while they are fewer than 2^32 ([`RankCredit::settle_held`]).
    sends: u32,
    /// How many of them stated no size, counted as the row's own word of
    /// them counts: in 16 bits, wrapping. A fold that stands holds fewer.
    /// The dispatches a settle lets go in one step can be more.
    unsized_sends: u16,
}

impl Fold {
    /// Whether the fold holds a dispatch.
    const fn stands(&self) -> bool {
        self.sends != 0
    }

    /// Folds in one dispatch of `size` made at `at_micros`. The fold keeps
    /// the later instant, so no release takes a dispatch made behind its
    /// sample.
    fn take(&mut self, at_micros: u64, size: SendSize) {
        self.newest_micros = self.newest_micros.max(at_micros);
        self.tokens += u64::from(size.tokens());
        self.estimates += u64::from(size.estimate());
        self.sends += 1;
        // Wrapping, as the row's word of them wraps at a record.
        self.unsized_sends = self
            .unsized_sends
            .wrapping_add(u16::from(size.is_unsized()));
    }
}

/// The two folds of a row past its bound: the first, and the one that takes
/// dispatches once the first is sealed.
///
/// A row keeps [`RANK_CREDIT_KEPT`] entries, and past that its oldest
/// dispatches are folded: into the first fold, or into the second once the
/// first is sealed. A release lets a fold go where it reaches the fold's
/// instant, and seals a first fold it falls short of. The dispatches folded
/// from then on stand in the second, so the first one's instant stays and a
/// later report reaches it. Without the seal a row that takes more than its
/// bound between a sample and the read of it would move its one fold's
/// instant past every sample, and no report would release it. So where
/// dispatches land in the order of their instants, a row counts more than
/// no report reflects by at most what one sealed fold holds.
///
/// Dispatches that land late, dated before the newest of a sealed first
/// fold, join that fold at a settle: the oldest of them, one for each
/// entry that stands past the bound, as far as the folds have room
/// ([`RankCredit::settle_held`]). The fold's instant stays, so the report
/// that reflects the fold reflects them too. The second fold then holds
/// no dispatch dated before the first one's newest, and is never dated
/// ahead of it.
#[derive(Clone, Copy, Debug, Default)]
struct Folds {
    first: Fold,
    second: Fold,
    /// A release fell short of the first fold: the dispatches folded from
    /// then on stand in the second, but for the ones that landed late.
    sealed: bool,
}

impl Folds {
    /// How many of a row's entries stand past its bound, where its lanes
    /// hold `singles` dispatches: each of those is an entry, and so is
    /// each fold that stands.
    fn past(&self, singles: u64) -> u64 {
        let standing = u64::from(self.first.stands()) + u64::from(self.second.stands());
        (singles + standing).saturating_sub(RANK_CREDIT_KEPT)
    }

    /// The dispatches the two hold.
    const fn sends(&self) -> u32 {
        self.first.sends + self.second.sends
    }

    /// The dispatches the folds still take: none at [`FOLDED_MOST`].
    fn room(&self) -> u64 {
        FOLDED_MOST.saturating_sub(u64::from(self.sends()))
    }

    /// The fold that takes the row's next dispatch past its bound.
    fn open(&mut self) -> &mut Fold {
        if self.sealed {
            &mut self.second
        } else {
            &mut self.first
        }
    }

    /// What a row's oldest instant takes of the folds: the first one's
    /// instant, since the second is never dated ahead of it, `u64::MAX`
    /// where none stands, and no more than the call for a read where the
    /// first is not sealed ([`READ_CALLED_FOR`]).
    fn oldest(&self) -> u64 {
        if !self.first.stands() {
            u64::MAX
        } else if self.sealed {
            self.first.newest_micros
        } else {
            self.first.newest_micros.min(READ_CALLED_FOR)
        }
    }
}

/// The two numbers a held word says ([`RankCredit::held`]), each as wide
/// as the word: what the crate's own passes price.
#[derive(Clone, Copy)]
pub(crate) struct HeldCredit {
    /// The token-work of the held dispatches that stated a size.
    pub(crate) tokens: u64,
    /// The held dispatches.
    pub(crate) requests: u64,
}

impl HeldCredit {
    /// Of a row the count holds no entry of.
    pub(crate) const NONE: Self = Self {
        tokens: 0,
        requests: 0,
    };
}

/// The three numbers a row's read hands a stage that prices a send of no
/// stated size itself ([`RankCredit::sent_through`]): three loads a row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentCredit {
    /// The held dispatches.
    pub(crate) requests: u32,
    /// The token-work of the held dispatches that stated a size.
    pub(crate) tokens: u64,
    /// How many of the held dispatches stated no size.
    pub(crate) unsized_requests: u32,
}

/// The sends a row holds and their prompt tokens: the two numbers a
/// document's `sent.` terms read
/// ([`DispatchCreditPass::counts`](crate::tracking::DispatchCreditPass::counts)).
/// A send that stated no token count is one of `requests` and adds its
/// estimate, the bytes of its text over four:
/// [`CreditedDispatches`](crate::tracking::CreditedDispatches) states the
/// stated tokens and the estimates apart, and how many such sends there
/// are. The pair is closed: a further number goes on
/// [`CreditedDispatches`](crate::tracking::CreditedDispatches).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "the pair is closed: see its doc")]
pub struct DispatchCounts {
    /// The number of sends.
    pub requests: u32,
    /// The prompt tokens of the sends: the count each one stated, and for
    /// a send that stated none the bytes of its text over four, each held
    /// under 2^31. A send of no tokens and no text adds none. A stage that
    /// reads this number is to ask for each request's size
    /// ([`Needs::prompt_size`](crate::document::Needs::prompt_size)), as
    /// the document's two stages do where a term names `sent.tokens`:
    /// where no stage asks, a host that can send a request on without
    /// reading its prompt may state no bytes of its text.
    pub tokens: u64,
}

thread_local! {
    /// The lane this thread's dispatches take, drawn once from a shared
    /// position: deciding threads spread over the lanes in arrival order.
    static LANE: Cell<Option<usize>> = const { Cell::new(None) };
}

static NEXT_LANE: AtomicUsize = AtomicUsize::new(0);

fn lane_of_this_thread() -> usize {
    LANE.with(|lane| {
        lane.get().unwrap_or_else(|| {
            let drawn = NEXT_LANE.fetch_add(1, Ordering::Relaxed) % DISPATCH_LANES;
            lane.set(Some(drawn));
            drawn
        })
    })
}

impl Default for RankCredit {
    fn default() -> Self {
        Self {
            held: AtomicU64::new(0),
            unsized_held: AtomicU16::new(0),
            estimated_held: AtomicU64::new(0),
            oldest_micros: AtomicU64::new(u64::MAX),
            folded: AtomicU32::new(0),
            folds: Mutex::default(),
            lanes: Default::default(),
        }
    }
}

/// A dispatch on its way out of a row: the held word still counts it, and
/// its price is out of the row's other two words. Where it stated no size,
/// [`RankCredit::unprice`] took its estimate out of the estimates' word
/// and its mark out of the count of no stated size. One that stated its
/// size has no such price, and the release of a row that holds no dispatch
/// of no stated size makes this value with no first step
/// ([`RankCredit::unpriced_stated`]). The held word's step takes the value:
/// the dispatch leaves that word behind its price.
#[must_use = "the held word still counts the dispatch"]
struct Unpriced(SendSize);

/// A row's held word as one load found it ([`RankCredit::held_word`]). The
/// loads of the row's other two words take this value: a read hands them
/// the one its own load made, so it loads them behind the held word.
struct HeldWord(u64);

impl RankCredit {
    /// One dispatch as the held word counts it.
    fn weight(tokens: u32) -> u64 {
        u64::from(tokens) << REQUEST_BITS | 1
    }

    /// Holds one dispatch of `size` made at `at_micros`. A dispatch that
    /// stated no size is counted as one, and its estimate is kept beside
    /// the stated token-work.
    pub(crate) fn record(&self, at_micros: u64, size: SendSize) {
        self.record_with(at_micros, size, |_| {});
    }

    /// [`Self::record`] by the roads that a document with a load limit alone
    /// takes: the row's mark comes back ([`Self::copied`]), read under
    /// the lane's lock still. A copy's read holds every lane's lock, so
    /// the send is in that copy or finds its mark. `marked` is the mark
    /// of the row's tally, read first: a copy's walk stores it ahead of
    /// the first row it reads ([`Credits::copy_told`]). A send that
    /// reads zero there is in each copy's read, and reads no word of
    /// another lane's line.
    ///
    /// `ended` says whether the send is born ended: one whose end the count
    /// takes nothing of
    /// ([`DispatchCredit::ahead`](super::dispatch_credit::DispatchCredit::ahead)).
    /// It is asked under the lane's lock, where a count that is handed the
    /// send reads its own cutoff. A count that moves its cutoff reads each
    /// row's sends as ended under every lane's lock, behind the cutoff's
    /// store ([`Self::end_held`]): the send finds the cutoff that stands
    /// for the row, or that read counts it among the others. The part of a
    /// send born ended joins the row's ended sends in the step that holds
    /// the send, on the row that holds it and under its lane's lock. A
    /// release holds every lane's lock: it finds the send and its part, or
    /// neither. A load limit reads nothing of the send.
    ///
    /// A send dated at or before the instant the ended sends count
    /// behind adds no part ([`Ended`]). Where a release stored the
    /// instant, a report states the send, and the row's next release
    /// lets it go, whether it starts them or not. Where the instant is
    /// the note of a membership change, the send was made ahead of that
    /// change. It counts on the row, one part high, to the worker's next
    /// report or its next membership change, as any send decided ahead
    /// of the change and sent behind it does ([`Credits::forget`]).
    /// The instant is read under the lane's lock, which a start holds
    /// with every other. Built into each caller, as the record's body
    /// is ([`Self::record_with`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn record_told(
        &self,
        at_micros: u64,
        size: SendSize,
        ended: impl FnOnce() -> bool,
        marked: &AtomicU64,
    ) -> u64 {
        let mut copied = 0;
        self.record_with(at_micros, size, |row| {
            if ended() && at_micros > row.ended().since.load(Ordering::SeqCst) {
                row.end(1, i64::from(size.read()));
            }
            if marked.load(Ordering::Relaxed) != 0 {
                copied = row.copied().load(Ordering::Relaxed);
            }
        });
        copied
    }

    /// [`Self::record_told`] of a send that is not born ended, out of
    /// line as [`Self::record`] is: the record of every send but one
    /// that a push's own moment brings.
    #[cfg(feature = "in-process")]
    pub(crate) fn record_marked(&self, at_micros: u64, size: SendSize, marked: &AtomicU64) -> u64 {
        self.record_told(at_micros, size, || false, marked)
    }

    /// [`Self::record`], with `held_too` run behind the row's words and
    /// under the lane's lock still: what a send under a load limit adds
    /// there ([`Self::record_told`]). Built into its callers: a
    /// record that adds nothing is the body it was.
    #[inline(always)]
    fn record_with(&self, at_micros: u64, size: SendSize, held_too: impl FnOnce(&Self)) {
        let at = lane_of_this_thread();
        let mut dispatches = self.lanes[at].dispatches.lock();
        dispatches.hold(at_micros, size);
        // Sequentially consistent, as the read of this word is
        // ([`Self::held_word`]). An admission's load limits read the word
        // behind the store of their table of senders, and a send reads that
        // table behind this add: one side finds the other's word.
        let held = self
            .held
            .fetch_add(Self::weight(size.tokens()), Ordering::SeqCst);
        if size.is_unsized() {
            self.unsized_held.fetch_add(1, Ordering::Relaxed);
            self.estimated_held
                .fetch_add(u64::from(size.estimate()), Ordering::Relaxed);
        }
        // Under the lane's lock: a release, which holds every lane, never
        // recomputes the row's oldest past this dispatch. Dispatch instants
        // mostly rise, so this is a read.
        if at_micros < self.oldest_micros.load(Ordering::Acquire) {
            self.oldest_micros.fetch_min(at_micros, Ordering::AcqRel);
        }
        held_too(self);
        // The dispatch found the row at its bound. The row counts it as it
        // counts every other, and its oldest are folded in their turn.
        if held & REQUEST_MASK >= RANK_CREDIT_KEPT {
            self.past_bound(held, dispatches);
        } else {
            drop(dispatches);
        }
    }

    /// What a dispatch that found the row at its bound does behind its
    /// record, with `held` the word as its own step found it: the
    /// dispatches counted ahead of it. Its own steps write none of the
    /// row's three words; the settle it runs lets dispatches go where the
    /// folds hold their most. Under its lane's lock still, it reads what
    /// the folds hold, which stands still there: a settle and a release
    /// store it under every lane's lock.
    ///
    /// The first dispatch past the bound of a row that holds no fold calls
    /// for a read ([`READ_CALLED_FOR`]). The dispatch then waits in its
    /// lane with the others, and the one that brings the lanes to
    /// [`SETTLE_BATCH`] dispatches past 8,192 settles them
    /// ([`Self::settle`]). A dispatch that finds [`WAITING_MOST`] waiting
    /// settles them itself, whichever it is, and waits for the lanes
    /// behind a settle that runs.
    ///
    /// How many wait is a hint here and no more: the word counts the
    /// dispatches other lanes are landing, and a release may run between
    /// this read and the settle. The settle counts the lanes again under
    /// its own locks and moves what stands past the bound then, and one
    /// that finds none moves none.
    #[cold]
    #[inline(never)]
    fn past_bound(&self, held: u64, lane: MutexGuard<'_, Dispatches>) {
        let sends = held & REQUEST_MASK;
        let folded = u64::from(self.folded.load(Ordering::Relaxed));
        if sends == RANK_CREDIT_KEPT && folded == 0 {
            self.oldest_micros
                .fetch_min(READ_CALLED_FOR, Ordering::AcqRel);
        }
        drop(lane);
        // The dispatches the lanes hold past 8,192, this one among them.
        let waiting = (sends + 1).saturating_sub(folded + RANK_CREDIT_KEPT);
        if waiting != 0 && (waiting.is_multiple_of(SETTLE_BATCH) || waiting >= WAITING_MOST) {
            self.settle();
        }
    }

    /// Settles the dispatches that wait past the row's bound, under every
    /// lane's lock and the folds', as a release holds them.
    #[cold]
    #[inline(never)]
    fn settle(&self) {
        let mut held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        self.settle_held(&mut held_lanes, &mut folds);
    }

    /// [`Self::settle`] under the hold of every lane's lock and the folds'
    /// that its caller keeps. The lanes' dispatches and the standing folds
    /// are the row's entries. The row's oldest dispatches past the bound
    /// go into the open fold ([`Self::take_oldest`]). A fold born here is
    /// an entry itself, so its birth takes one dispatch more.
    ///
    /// Dispatches that landed late, dated before the newest of a sealed
    /// first fold, go into that fold ahead of the others, and the fold's
    /// instant stays ([`Folds`]). The lanes' fronts say whether one did.
    /// They are asked that where a dispatch stands past the bound of a row
    /// whose first fold is sealed and the folds have room, and at no other
    /// settle.
    ///
    /// It is right at any call: it counts the lanes under the locks, moves
    /// what stands past the bound then, and moves none where none does.
    /// A release, a read of the dispatches one by one and a copy's read run
    /// it first, so while the folds have room each finds them as a fold at
    /// every dispatch would have left them: the open fold changes at a
    /// release alone.
    ///
    /// Folds that hold their most take no more ([`FOLDED_MOST`]). There the
    /// lanes let go what they hold past their newest [`RANK_CREDIT_KEPT`]
    /// dispatches. They go summed as two folds: first the ones made at
    /// or before the instant the row's ended sends count behind, then
    /// the rest. Each fold leaves the row's three words in one step, as
    /// a fold a release reaches leaves them ([`Self::take_fold_out`]).
    /// A read of the held word between the two counts the second fold
    /// still: it reads high, and never low. A load limit's read holds the
    /// first lane's lock, so it never falls between them. Each step is
    /// exact past the width of the held word's count too, while fewer
    /// than 2^32 go: the fold that sums them counts in 32 bits
    /// ([`Fold::sends`]). Under the bound of
    /// threads the held word's count has room for ([`LANES_MOST`]),
    /// fewer than 8,192 go. The row's oldest instant stays where it was:
    /// a value too low costs a release walk, never a missed one.
    fn settle_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        folds: &mut Folds,
    ) {
        let singles: usize = held_lanes.iter().map(|lane| lane.len()).sum();
        let mut singles = singles as u64;
        let (mut past, mut room) = (folds.past(singles), folds.room());
        if folds.sealed && past != 0 && room != 0 {
            // A lane's front dated before the sealed fold's newest landed
            // late, so that newest is past the clock's origin.
            let newest = folds.first.newest_micros;
            let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
            if fronts.min().is_some_and(|oldest| oldest < newest) {
                let count = past.min(room);
                let joined = Self::take_oldest(held_lanes, count, newest - 1, &mut folds.first);
                (singles, past, room) = (singles - joined, past - joined, room - joined);
            }
        }
        if past != 0 && room != 0 {
            let born = u64::from(!folds.open().stands());
            let count = (past + born).min(room);
            singles -= Self::take_oldest(held_lanes, count, u64::MAX, folds.open());
        }
        let over = singles.saturating_sub(RANK_CREDIT_KEPT);
        if over != 0 && folds.room() == 0 {
            // The sends made at or before the instant the ended sends
            // count behind go first, and leave nothing there: a report
            // states each, and none has a part among them ([`Ended`]). A
            // release stores its instant ahead of this settle, so what
            // its own report covers goes that way too.
            let since = self.ended().since.load(Ordering::Relaxed);
            let mut stated = Fold::default();
            let over = over - Self::take_oldest(held_lanes, over, since, &mut stated);
            if stated.stands() {
                self.take_fold_out(stated);
            }
            // What the far bound lets go beside them leaves the row's
            // ended sends as it leaves the held word, ended or not: the
            // sends less the ended ones stay the sends in flight,
            // whichever sends went.
            let mut gone = Fold::default();
            if Self::take_oldest(held_lanes, over, u64::MAX, &mut gone) != 0 {
                let tokens = gone.tokens.saturating_add(gone.estimates);
                let tokens = i64::try_from(tokens).unwrap_or(i64::MAX);
                self.end(-i64::from(gone.sends), -tokens);
                self.let_go(i64::from(gone.sends), tokens, gone.newest_micros);
                self.take_fold_out(gone);
            }
        }
        self.publish_folds(folds);
    }

    /// Takes the oldest dispatches out of the lanes and sums them into
    /// `fold`: `count` of them at most, and none dated past
    /// `through_micros`. By instant across the lanes, and of two lanes at
    /// one instant the lower one first. The lanes keep no order of two
    /// such dispatches: the gateway's history folds them in the order of
    /// their bookings. A lane hands its dispatches in one run while they
    /// stay the row's oldest ([`Self::oldest_run`]), so the dispatches of
    /// a row one thread feeds go in one run. Says how many went.
    fn take_oldest(
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        count: u64,
        through_micros: u64,
        fold: &mut Fold,
    ) -> u64 {
        // Each lane's front, read here and again behind a run of the lane.
        let mut fronts: [Option<u64>; DISPATCH_LANES] =
            std::array::from_fn(|at| held_lanes[at].oldest());
        // Summed in a value of the loop's own: the fold stands behind a
        // reference, and each dispatch would be written through it.
        let mut sum = *fold;
        let mut left = count;
        while left != 0 {
            let Some((at, run_through)) = Self::oldest_run(&fronts) else {
                break;
            };
            let lane = &mut held_lanes[at];
            let run_through = run_through.min(through_micros);
            let before = left;
            while left != 0 {
                let Some((at_micros, size)) = lane.let_go(run_through) else {
                    break;
                };
                sum.take(at_micros, size);
                left -= 1;
            }
            // The row's oldest dispatch is dated past `through_micros`.
            if left == before {
                break;
            }
            fronts[at] = lane.oldest();
        }
        *fold = sum;
        count - left
    }

    /// The lane whose front is the row's oldest dispatch, the lower lane
    /// of two at one instant, and the instant through which that lane's
    /// dispatches stay the row's oldest: the lowest front of the other
    /// lanes, less a microsecond where that front's lane is a lower one,
    /// since at one instant the lower lane goes first. `fronts` holds each
    /// lane's front instant. `None` where the lanes hold no dispatch.
    fn oldest_run(fronts: &[Option<u64>; DISPATCH_LANES]) -> Option<(usize, u64)> {
        let fronts = fronts.iter().enumerate();
        let mut fronts = fronts.filter_map(|(at, &front)| Some((front?, at)));
        let mut oldest = fronts.next()?;
        // The lowest front of the other lanes.
        let mut next = None;
        for front in fronts {
            if front < oldest {
                next = Some(oldest);
                oldest = front;
            } else if next.is_none_or(|next| front < next) {
                next = Some(front);
            }
        }
        let through_micros = match next {
            None => u64::MAX,
            Some((next_micros, lane)) if oldest.1 < lane => next_micros,
            // A lower lane's front is later than the oldest, so past zero.
            Some((next_micros, _)) => next_micros - 1,
        };
        Some((oldest.1, through_micros))
    }

    /// Stores what the folds hold where it changed, under every lane's
    /// lock ([`Self::folded`]). A settle that moved nothing stores nothing
    /// on the line every decision loads for the row.
    fn publish_folds(&self, folds: &Folds) {
        let sends = folds.sends();
        if self.folded.load(Ordering::Relaxed) != sends {
            self.folded.store(sends, Ordering::Relaxed);
        }
    }

    /// Whether the row holds no fold and no dispatch past its bound, read
    /// under every lane's lock, where both words stand still. A release of
    /// such a row and a read of its dispatches leave the folds' lock
    /// alone: they run as they ran before a row kept folds.
    #[inline(always)]
    fn folds_idle(&self) -> bool {
        self.folded.load(Ordering::Relaxed) == 0
            && self.held.load(Ordering::Relaxed) & REQUEST_MASK <= RANK_CREDIT_KEPT
    }

    /// The row's folds behind a settle, under the hold of every lane's
    /// lock its caller keeps: none where the row holds no fold and no
    /// dispatch past its bound, with the folds' lock left alone.
    fn settle_under(&self, held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES]) -> Folds {
        if self.folds_idle() {
            return Folds::default();
        }
        let mut folds = self.folds.lock();
        self.settle_held(held_lanes, &mut folds);
        *folds
    }

    /// The first step of a dispatch's leaving the row at a release: where
    /// it stated no size, its estimate leaves the estimates' word and its
    /// mark the count of no stated size. The held word still counts it,
    /// and that word's step takes the value handed back
    /// ([`Self::take_out`]).
    #[inline(always)]
    fn unprice(&self, size: SendSize) -> Unpriced {
        if size.is_unsized() {
            self.estimated_held
                .fetch_sub(u64::from(size.estimate()), Ordering::Relaxed);
            self.unsized_held.fetch_sub(1, Ordering::Relaxed);
        }
        Unpriced(size)
    }

    /// The value of a dispatch that stated its size, made with no first
    /// step: such a dispatch has no price to leave. A debug build checks
    /// that the size is stated.
    #[inline(always)]
    fn unpriced_stated(size: SendSize) -> Unpriced {
        debug_assert!(!size.is_unsized(), "the dispatch stated its size");
        Unpriced(size)
    }

    /// The second step at a release: takes the dispatch its lane let go
    /// out of the held word. The subtraction is a `Release`: a read that
    /// loads the word with `SeqCst` finds every write made ahead of it,
    /// the count of the dispatches of no tokens among them
    /// ([`Self::sent_through`]).
    #[inline(always)]
    fn take_out(&self, gone: Unpriced) {
        let Unpriced(size) = gone;
        self.held
            .fetch_sub(Self::weight(size.tokens()), Ordering::Release);
    }

    /// Every lane's dispatches under their locks, taken in lane order: the
    /// one order of every hold of them. A record holds one lane's lock
    /// alone, so it waits on none of them for a second lane.
    fn lock_lanes(&self) -> [MutexGuard<'_, Dispatches>; DISPATCH_LANES] {
        std::array::from_fn(|i| self.lanes[i].dispatches.lock())
    }

    /// The held requests and their tokens, stated or estimated, once the
    /// dispatches made at or before `through_micros` are released: a
    /// report sampled then reflects them, or a time limit ends them. A
    /// folded dispatch goes with the newest of its fold ([`Folds`]). What
    /// a document's `sent.` terms read: a send that stated no token count
    /// adds its estimate. Inlined into a reader's row loop: three loads
    /// and a compare a row, the row's oldest instant, the held word and
    /// the estimates' word, with the release behind a call. The held word
    /// is loaded with `SeqCst`, against the `Release` of a release's and
    /// a settle's subtraction: the estimates are read as they stood at
    /// that write or later, so no read adds the estimate of a dispatch
    /// the held word has let go, on any target.
    #[inline(always)]
    pub(crate) fn counts_through(&self, through_micros: u64) -> DispatchCounts {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        self.counts_behind(&held)
    }

    /// The held requests and stated token-work of [`Self::counts_through`]
    /// with the count of the held dispatches of no tokens in the
    /// estimates' place: three loads too. The held word is loaded with
    /// `SeqCst`, against the `Release` of a release's and a settle's
    /// subtraction: the count is read as it stood at that write or later,
    /// so no read finds more dispatches of no tokens than dispatches
    /// across a release, on any target.
    #[inline(always)]
    pub(crate) fn sent_through(&self, through_micros: u64) -> SentCredit {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        self.sent_behind(&held)
    }

    /// The four numbers of a whole read once the dispatches made at or
    /// before `through_micros` are released: the three of
    /// [`Self::sent_through`], and the estimates of the held dispatches
    /// that stated no size, summed. Inlined into a reader's row loop: four
    /// loads and a compare a row, the row's oldest instant, the held word
    /// and, behind it, the count and the estimates, with the release
    /// behind a call.
    #[inline(always)]
    pub(crate) fn credited_through(&self, through_micros: u64) -> (SentCredit, u64) {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        (self.sent_behind(&held), self.estimated_behind(&held))
    }

    /// The first step of a read: the held word, loaded with `SeqCst`
    /// against the `Release` of a release's and a settle's
    /// subtraction. A read hands the value to the loads of the row's other
    /// two words, and so finds each as it stood at that subtraction or
    /// later. The load also stands in one order with a record's add
    /// ([`Self::record`]): an admission's load limits rest on that.
    #[inline(always)]
    fn held_word(&self) -> HeldWord {
        HeldWord(self.held.load(Ordering::SeqCst))
    }

    /// The second step of [`Self::counts_through`]: the requests the held
    /// word counts and their tokens, stated or estimated, with the
    /// estimates' word loaded behind it.
    #[inline(always)]
    fn counts_behind(&self, held: &HeldWord) -> DispatchCounts {
        DispatchCounts {
            // The word's low bits: the narrower type cuts none of them.
            requests: (held.0 & REQUEST_MASK) as u32,
            tokens: (held.0 >> REQUEST_BITS) + self.estimated_behind(held),
        }
    }

    /// The second step of [`Self::sent_through`]: the requests and the
    /// stated tokens the held word counts, with the count of the
    /// dispatches of no tokens loaded behind it.
    #[inline(always)]
    fn sent_behind(&self, held: &HeldWord) -> SentCredit {
        SentCredit {
            requests: (held.0 & REQUEST_MASK) as u32,
            tokens: held.0 >> REQUEST_BITS,
            unsized_requests: u32::from(self.unsized_held.load(Ordering::Relaxed)),
        }
    }

    /// The estimates of the held dispatches that stated no size, as their
    /// word stands behind the held word's load ([`Self::estimated_held`]).
    #[inline(always)]
    fn estimated_behind(&self, _held: &HeldWord) -> u64 {
        self.estimated_held.load(Ordering::Relaxed)
    }

    /// Calls `each` with the instant and the stated tokens of every
    /// dispatch the row's lanes hold once those made at or before
    /// `through_micros` are released: the dispatches
    /// [`Self::counts_through`] counts, but for the ones a row past its
    /// bound has folded ([`Folds`]), which keep no instant and no size of
    /// their own. Lane by
    /// lane, oldest first within a lane. The release and the calls run
    /// under one hold of every lane's lock, so the row stands still from
    /// the release on: no dispatch made at or before the instant lands
    /// between the two, and one recorded meanwhile waits for its lane and
    /// lands behind the read.
    ///
    /// The release runs where the row's oldest instant reaches
    /// `through_micros`, read under the hold. A dispatch lowers that
    /// instant under its lane's lock, a release stores it under every
    /// lane's and a settle leaves it. So past `through_micros` it says
    /// that no lane holds a dispatch the release would take. Such a read
    /// settles what waits past the bound: of a row that holds a fold it
    /// takes the folds' lock for that, whether a dispatch waits or not.
    /// Of a row that holds no fold and no dispatch past its bound it
    /// loads two words more than a read with no settle, and stores
    /// nothing on the line every decision loads for the row.
    pub(crate) fn each_through(&self, through_micros: u64, mut each: impl FnMut(u64, u32)) {
        let mut held_lanes = self.lock_lanes();
        if self.reaches(through_micros) {
            self.release_held(&mut held_lanes, through_micros);
        } else {
            self.settle_under(&mut held_lanes);
        }
        for &(at_micros, size) in held_lanes.iter().flat_map(|dispatches| &dispatches.0) {
            each(at_micros, size.tokens());
        }
    }

    /// What the row holds: its folds, and the dispatches of each of its
    /// lanes, oldest first, each with its instant and its size. Read under
    /// one hold of every lane's lock, as a release holds them, behind a
    /// settle: none lands and none goes meanwhile.
    ///
    /// The settle runs by the lanes themselves, whatever the held word
    /// counts, so the read is a settled row's: the bound's dispatches in
    /// its lanes at most. The held word's count of requests is
    /// [`REQUEST_BITS`] bits wide: a row whose lanes hold 65,536
    /// dispatches that no settle reached reads as one with no work for
    /// its folds ([`Self::folds_idle`]). A read that trusted that word
    /// would hand such a row's lanes as they stand, so this one does not
    /// ask it.
    fn held_sends(&self) -> HeldSends {
        self.read_held(|held| held)
    }

    /// [`Self::held_sends`], handed to `then` under the same hold of
    /// every lane's lock: what a copy lays and marks in one step
    /// ([`Self::copy_marked`]). What the far bound let go is read
    /// beside the ended sends ([`Self::gone`]): a start of the copy's
    /// sums lays it out of them as a start of this row's does.
    fn read_held<R>(&self, then: impl FnOnce(HeldSends) -> R) -> R {
        let mut held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        self.settle_held(&mut held_lanes, &mut folds);
        let lanes = std::array::from_fn(|at| held_lanes[at].0.iter().copied().collect());
        let words = |of: &Ended| {
            let sends = [0, 1].map(|at| of.sends[at].load(Ordering::SeqCst));
            (sends, of.since.load(Ordering::SeqCst))
        };
        then((*folds, lanes, [words(self.ended()), words(self.gone())]))
    }

    /// The row's mark: the generation of the newest engine whose count
    /// took a copy of the row that is told its later words
    /// ([`Self::copy_marked`]), in the third lane's spare room. Zero
    /// for a row no such copy read. Stored under every lane's lock, in
    /// the step that reads the row for the copy. A send reads it under
    /// its lane's lock and an end under the first lane's, each where
    /// its tally's own mark is set
    /// ([`Self::record_told`], [`Self::send_ended`]): each is in the
    /// copy or finds the mark, and never both.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn copied(&self) -> &AtomicU64 {
        &self.lanes[2].ended.since
    }

    /// Lays what this row holds on `copy`, a row that holds nothing
    /// yet, and marks this row for `generation` ([`Self::copied`]): one
    /// hold of every lane's lock for both, so no word lands between
    /// the read and the mark.
    #[cfg(feature = "in-process")]
    fn copy_marked(&self, generation: u64, copy: &Self) {
        self.read_held(|held| {
            copy.hold(&held);
            self.copied().store(generation, Ordering::Relaxed);
        });
    }

    /// Holds from here on what another row held, as one read found it
    /// ([`Self::held_sends`]), on a row that holds nothing yet: its
    /// folds, then the dispatches of each of its lanes, and its ended
    /// sends beside them.
    fn hold(&self, (folds, lanes, ended): &HeldSends) {
        self.hold_folds(*folds);
        for (at, sends) in lanes.iter().enumerate() {
            self.hold_lane(at, sends);
        }
        self.hold_ended(*ended);
    }

    /// The row's ended sends, in the first lane's spare room ([`Ended`]).
    #[inline(always)]
    fn ended(&self) -> &Ended {
        &self.lanes[0].ended
    }

    /// What the row's far bound let go and no release has reached, in
    /// the second lane's spare room: the requests and the tokens of
    /// those sends, and the instant of the newest of them, zero where
    /// there is none. Read and written under every lane's lock: by a
    /// settle, by a release and where the row reads its sends as ended.
    #[inline(always)]
    fn gone(&self) -> &Ended {
        &self.lanes[1].ended
    }

    /// Keeps `requests` and `tokens`, what the far bound just took out
    /// of the row and of its ended sends ([`Self::settle_held`]), for
    /// the row's next starts ([`Self::gone_behind`]): sends the newest
    /// of which was made at `newest_micros`.
    fn let_go(&self, requests: i64, tokens: i64, newest_micros: u64) {
        let gone = self.gone();
        gone.sends[0].fetch_add(requests, Ordering::Relaxed);
        gone.sends[1].fetch_add(tokens, Ordering::Relaxed);
        gone.since.fetch_max(newest_micros, Ordering::Relaxed);
    }

    /// What the far bound let go that a release through `through_micros`
    /// falls short of: the requests and the tokens a start lays out of
    /// the ended sends again ([`Self::start_ended`]). The release states
    /// none of those sends for sure, so each stays a send in flight and
    /// leaves at its own end. One that the report does state, or that
    /// ended ahead of the start, counts on with them, until a release
    /// reaches the newest of them: the row reads high, and never low.
    /// A release that reaches that instant states them all, and the
    /// words start at nothing. One load and one compare for a row whose
    /// far bound let nothing go.
    fn gone_behind(&self, through_micros: u64) -> (i64, i64) {
        let gone = self.gone();
        let newest = gone.since.load(Ordering::Relaxed);
        if newest > through_micros {
            let sends = |at: usize| gone.sends[at].load(Ordering::Relaxed);
            return (sends(0), sends(1));
        }
        if newest != 0 {
            gone.since.store(0, Ordering::Relaxed);
            gone.sends[0].store(0, Ordering::Relaxed);
            gone.sends[1].store(0, Ordering::Relaxed);
        }
        (0, 0)
    }

    /// Holds from here on the ended sends another row held, behind that
    /// row's instant, on a row no thread shares yet: a copy lays them
    /// beside the sends it read under the same locks
    /// ([`Credits::copy_fullest`]), so the copy's sends less its ended
    /// ones are the sends in flight that the row read held. What that
    /// row's far bound let go comes second ([`Self::gone`]).
    fn hold_ended(&self, held: [EndedSends; 2]) {
        for (room, (sends, since)) in [self.ended(), self.gone()].into_iter().zip(held) {
            for (word, sends) in room.sends.iter().zip(sends) {
                word.store(sends, Ordering::SeqCst);
            }
            room.since.store(since, Ordering::SeqCst);
        }
    }

    /// Reads every send the row holds as ended. Asked of a row whose
    /// sends took no end until now ([`Credits::end_held`]): which of them
    /// ended is known to nobody. So a load limit reads none of them: it reads
    /// the row's sends from here on. Under every lane's lock, where no
    /// dispatch lands: the sums are the sends the row holds, and no more.
    ///
    /// The sends a release through the row's instant lets go leave
    /// first, as a read through it lets them go: such a release starts
    /// nothing, so none of them takes a part ([`Ended`]). Where the
    /// instant is the note of a membership change, they are the sends
    /// made ahead of that change and recorded behind it: every reader
    /// of the row counts them no more.
    #[cfg(feature = "in-process")]
    fn end_held(&self) {
        let mut held_lanes = self.lock_lanes();
        let since = self.ended().since.load(Ordering::Relaxed);
        if self.reaches(since) {
            self.release_held(&mut held_lanes, since);
        }
        // What the far bound let go is none of the sends the row holds:
        // no later start lays it out of the sums.
        self.gone_behind(u64::MAX);
        let counts = self.counts_behind(&self.held_word());
        let ended = self.ended();
        ended.sends[0].store(i64::from(counts.requests), Ordering::SeqCst);
        let tokens = i64::try_from(counts.tokens).unwrap_or(i64::MAX);
        ended.sends[1].store(tokens, Ordering::SeqCst);
    }

    /// The instant of the newest dispatch the row holds, in a lane or in
    /// a fold, read under its locks: zero for a row that holds none.
    fn newest_held(&self) -> u64 {
        let held_lanes = self.lock_lanes();
        let folds = self.folds.lock();
        let newest = held_lanes.iter().filter_map(|lane| lane.newest());
        let folded = folds.first.newest_micros.max(folds.second.newest_micros);
        newest.max().unwrap_or(0).max(folded)
    }

    /// The instant the note of this row's worker takes of the row, where
    /// a membership change drops it ([`Credits::forget`]): the newest
    /// dispatch the row holds, or the instant its own ended sends count
    /// behind where that is later. Every send the row holds was issued at
    /// or ahead of it, and so was each one a release let go: the end of
    /// none takes anything of a row to come.
    fn dropped_at(&self) -> u64 {
        let since = self.ended().since.load(Ordering::SeqCst);
        self.newest_held().max(since)
    }

    /// A row that counts its ended sends behind `since`: one that stands
    /// for a rank of a worker a membership change named
    /// ([`Credits::entry`]).
    fn behind(since: u64) -> Self {
        let row = Self::default();
        row.ended().since.store(since, Ordering::SeqCst);
        row
    }

    /// One send of the row ended: a send of `tokens` whose lease was
    /// issued at `sent_micros`. It joins the row's ended sends where they
    /// count behind an earlier instant. A send issued at or ahead of that
    /// instant went with a report that states it, or was decided ahead
    /// of its worker's last membership change: its end takes nothing.
    ///
    /// The end reads the instant and adds its part under the first
    /// lane's lock, the lane whose load limit holds the ended sends. A
    /// release starts them anew under every lane's lock
    /// ([`Self::start_ended`]): the end finds the instant that release
    /// stored, or the release clears the end's part with the others.
    /// No part is taken twice, and none is left under. A load limit's read
    /// holds the same lock ([`Self::flying_through`]). The row's mark
    /// comes back, read under that lock ([`Self::copied`]) where
    /// `marked`, the mark of the row's tally, is set
    /// ([`Self::record_told`]).
    ///
    /// `takes` says whether the row's count takes the end, by its
    /// cutoff, and is asked under the lock too. A count that moves its
    /// cutoff reads each row's sends as ended under that row's locks,
    /// behind the cutoff's store ([`Self::end_held`]): the end finds
    /// the cutoff that stands for the row, or that read counts its
    /// part among the others.
    #[cfg(feature = "in-process")]
    pub(crate) fn send_ended(
        &self,
        tokens: u32,
        sent_micros: u64,
        takes: impl FnOnce() -> bool,
        marked: &AtomicU64,
    ) -> u64 {
        let _first = self.lanes[0].dispatches.lock();
        if takes() && sent_micros > self.ended().since.load(Ordering::SeqCst) {
            self.end(1, i64::from(tokens));
        }
        if marked.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        self.copied().load(Ordering::Relaxed)
    }

    /// Adds `requests` and `tokens` to the row's ended sends, of either
    /// sign.
    fn end(&self, requests: i64, tokens: i64) {
        let ended = self.ended();
        ended.sends[0].fetch_add(requests, Ordering::SeqCst);
        ended.sends[1].fetch_add(tokens, Ordering::SeqCst);
    }

    /// The row's ended sends as they stand, their requests and their
    /// tokens. A load limit reads them ahead of the row's sends and behind
    /// them ([`Self::flying_through`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn ended_so_far(&self) -> (i64, i64) {
        let ended = self.ended();
        let sends = |at: usize| ended.sends[at].load(Ordering::SeqCst);
        (sends(0), sends(1))
    }

    /// The row's sends once those made at or before `through_micros`
    /// are released, beside its ended sends: what an admission's load limit
    /// takes of a row. The release runs first. The sends and the ended
    /// sends are then read under the first lane's lock. A release, a
    /// settle and a start hold every lane, and an end holds this one
    /// ([`Self::send_ended`]): none crosses the read. A send that is
    /// born ended lands under its own lane's lock
    /// ([`Self::record_told`]) and may cross it. So the ended sends
    /// are read ahead of the sends and behind them, and the lower read
    /// is handed back: the read counts such a send as one in flight,
    /// and never a send in flight as one that went.
    #[cfg(feature = "in-process")]
    pub(crate) fn flying_through(&self, through_micros: u64) -> (DispatchCounts, (i64, i64)) {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let _first = self.lanes[0].dispatches.lock();
        let ahead = self.ended_so_far();
        let counts = self.counts_behind(&self.held_word());
        let behind = self.ended_so_far();
        (counts, (ahead.0.min(behind.0), ahead.1.min(behind.1)))
    }

    /// Starts the row's ended sends anew behind `through_micros`, the
    /// instant a release runs through ([`Self::release_held`]): the
    /// release lets go the sends made at or before it, and their ends go
    /// with them. Under every lane's lock, which the release holds: no
    /// end and no load limit's read crosses a start, two starts never cross,
    /// and the second release through one instant starts nothing.
    ///
    /// It runs ahead of the release's own steps. The settle that the
    /// release runs reads the instant stored here: it takes nothing out
    /// of the new sums for sends that this release's report states
    /// ([`Self::settle_held`]).
    ///
    /// The sums are cleared whole, but for what the row's far bound let
    /// go and this release falls short of ([`Self::gone_behind`]). An
    /// end told ahead of this start, of a send the release leaves in the
    /// row, is cleared with the others: that send reads as one in flight
    /// until a later release lets it go.
    #[cold]
    #[inline(never)]
    fn start_ended(&self, through_micros: u64) {
        let ended = self.ended();
        ended.since.store(through_micros, Ordering::SeqCst);
        let (requests, tokens) = self.gone_behind(through_micros);
        ended.sends[0].store(-requests, Ordering::SeqCst);
        ended.sends[1].store(-tokens, Ordering::SeqCst);
    }

    /// Holds from here on the dispatches lane `at` of another row held,
    /// oldest first, in the same lane here: a copy lays them behind the
    /// folds ([`Credits::copy_fullest`]). Two dispatches of one instant
    /// that stood in two lanes then fold here as they fold in that row.
    /// The three words and the oldest instant take them as records do.
    /// The dispatches are a settled read's ([`Self::held_sends`]): a
    /// lane's share of the bound at most, which the count of those of no
    /// stated size holds.
    fn hold_lane(&self, at: usize, sends: &[(u64, SendSize)]) {
        let Some(&(oldest_micros, _)) = sends.first() else {
            return;
        };
        let mut dispatches = self.lanes[at].dispatches.lock();
        let (mut held, mut unsized_sends, mut estimates) = (0, 0, 0);
        for &(at_micros, size) in sends {
            dispatches.hold(at_micros, size);
            held += Self::weight(size.tokens());
            unsized_sends += u16::from(size.is_unsized());
            estimates += u64::from(size.estimate());
        }
        self.held.fetch_add(held, Ordering::Relaxed);
        self.unsized_held
            .fetch_add(unsized_sends, Ordering::Relaxed);
        self.estimated_held.fetch_add(estimates, Ordering::Relaxed);
        self.oldest_micros
            .fetch_min(oldest_micros, Ordering::AcqRel);
    }

    /// Holds from here on the folds another row held, on a row that holds
    /// nothing yet: a copy lays them ahead of the dispatches of its lanes
    /// ([`Credits::copy_fullest`]). The three words take what the folds
    /// hold, as records raise them. The oldest instant takes what a release
    /// stores of such folds ([`Folds::oldest`]): a first fold that is not
    /// sealed calls for a read, as the one it was copied from did.
    fn hold_folds(&self, held: Folds) {
        if !held.first.stands() {
            return;
        }
        let _held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        let tokens = held.first.tokens + held.second.tokens;
        self.held.fetch_add(
            tokens << REQUEST_BITS | u64::from(held.sends()),
            Ordering::Relaxed,
        );
        self.unsized_held.fetch_add(
            held.first.unsized_sends + held.second.unsized_sends,
            Ordering::Relaxed,
        );
        self.estimated_held.fetch_add(
            held.first.estimates + held.second.estimates,
            Ordering::Relaxed,
        );
        *folds = held;
        self.publish_folds(&folds);
        self.oldest_micros
            .fetch_min(held.oldest(), Ordering::AcqRel);
    }

    /// Whether a release through the sample has work: the row holds a
    /// dispatch or a fold dated at or before it, which a report sampled
    /// then reflects, or a read is called for ([`READ_CALLED_FOR`]).
    #[inline(always)]
    pub(crate) fn reaches(&self, sampled_at_micros: u64) -> bool {
        self.oldest_micros.load(Ordering::Acquire) <= sampled_at_micros
    }

    /// The held token-work and requests, as the word stands.
    #[inline(always)]
    pub(crate) fn held_credit(&self) -> HeldCredit {
        Self::credit_of(self.held.load(Ordering::Relaxed))
    }

    /// The token-work and requests a held word says.
    #[inline(always)]
    pub(crate) const fn credit_of(held: u64) -> HeldCredit {
        HeldCredit {
            tokens: held >> REQUEST_BITS,
            requests: held & REQUEST_MASK,
        }
    }

    /// Releases every lane's dispatches made at or before the sample and
    /// recomputes the row's oldest, under every lane's lock in lane order,
    /// so no dispatch lands between the lanes' reads and the store. Hands
    /// back the held word as it stands once the locks are free: a read of
    /// two numbers takes them from it and keeps nothing of the row across
    /// the call. Out of line: a decision reads a row far more often than
    /// a report releases from it, and with this body inlined the read was
    /// too large to stay in a second scorer's row loop.
    #[cold]
    #[inline(never)]
    pub(crate) fn release_through(&self, sampled_at_micros: u64) -> u64 {
        let mut held_lanes = self.lock_lanes();
        self.release_held(&mut held_lanes, sampled_at_micros);
        // Loaded behind the locks, as a reader's own load is: under them
        // the value would be carried across the unlocking.
        drop(held_lanes);
        self.held.load(Ordering::Relaxed)
    }

    /// [`Self::release_through`] under the hold of every lane's lock its
    /// caller keeps: the release itself and the row's oldest instant.
    /// Inlined by force into the release, whose body it was.
    ///
    /// A row that holds a fold or a dispatch past its bound releases its
    /// folds first ([`Self::release_folds`]). Any other row leaves the
    /// folds' lock alone.
    #[inline(always)]
    fn release_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) {
        // A release through a newer instant starts the row's ended sends
        // anew, ahead of its own steps ([`Self::start_ended`]): one
        // compare where the row's last release ran through this instant
        // or a later one.
        if sampled_at_micros > self.ended().since.load(Ordering::Relaxed) {
            self.start_ended(sampled_at_micros);
        }
        let folds_oldest = if self.folds_idle() {
            u64::MAX
        } else {
            self.release_folds(held_lanes, sampled_at_micros)
        };
        // No dispatch lands under every lane's lock, so the count of the
        // held dispatches of no tokens stands still here: a row that
        // holds none releases by the loop it ran before that count was
        // kept. Each of its dispatches stated its size, as long as that
        // count has not wrapped: it is as wide as the held word's count
        // of requests and counts no dispatch that word does not, so it
        // wraps only where that word's count has overflowed.
        if self.unsized_held.load(Ordering::Relaxed) != 0 {
            self.release_marked(held_lanes, sampled_at_micros);
        } else {
            for dispatches in held_lanes.iter_mut() {
                while let Some((_, size)) = dispatches.let_go(sampled_at_micros) {
                    self.take_out(Self::unpriced_stated(size));
                }
            }
        }
        let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
        let oldest = fronts.min().unwrap_or(u64::MAX);
        self.oldest_micros
            .store(oldest.min(folds_oldest), Ordering::Release);
    }

    /// The folds' part of a release, under the hold of every lane's lock,
    /// and what the row's oldest instant takes of them behind it
    /// ([`Folds::oldest`]).
    ///
    /// The dispatches that wait past the bound are folded first
    /// ([`Self::settle_held`]). A first fold the sample reaches goes whole,
    /// and the one behind it stands first: it goes too where the sample
    /// reaches it, and no sample reaches it ahead of the first
    /// ([`Folds`]). A first fold the release falls short of is sealed,
    /// but by a release through instant zero, which is a read of no
    /// sample: that one leaves the read called for ([`READ_CALLED_FOR`]).
    #[cold]
    #[inline(never)]
    fn release_folds(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) -> u64 {
        let mut folds = self.folds.lock();
        self.settle_held(held_lanes, &mut folds);
        while folds.first.stands() && folds.first.newest_micros <= sampled_at_micros {
            self.take_fold_out(folds.first);
            folds.first = std::mem::take(&mut folds.second);
            folds.sealed = false;
        }
        if folds.first.stands() && sampled_at_micros != 0 {
            folds.sealed = true;
        }
        self.publish_folds(&folds);
        folds.oldest()
    }

    /// Takes a fold out of the row's three words, one a release reaches
    /// or the dispatches a settle lets go: the price of its dispatches of
    /// no stated size first and the held word behind, as each dispatch a
    /// release lets go leaves them ([`Self::unprice`], [`Self::take_out`]).
    /// A read that loads the held word ahead of these steps and a price
    /// behind them reads the fold's dispatches of no stated size at no
    /// tokens: what a read across a release of that many singles reads,
    /// here in one step of each word.
    ///
    /// The step is exact while the fold counts every dispatch it holds:
    /// fewer than 2^32 of them ([`Fold::sends`]). The held word is one
    /// sum, modulo its 64 bits: a record adds a dispatch's tokens above
    /// [`REQUEST_BITS`] and one below, a count past that width carries
    /// into the token-work, and token-work past its own width leaves the
    /// word. So the fold's count is added to its tokens, wrapping as the
    /// word wraps, and the word is left what the dispatches that stay
    /// sum to. The count of those of no stated size wraps in the fold as
    /// in the row's word ([`Fold::take`]), so the estimates are asked
    /// beside it: a fold whose count of them wrapped to none takes its
    /// estimates out all the same.
    fn take_fold_out(&self, fold: Fold) {
        if fold.unsized_sends != 0 || fold.estimates != 0 {
            self.estimated_held
                .fetch_sub(fold.estimates, Ordering::Relaxed);
            self.unsized_held
                .fetch_sub(fold.unsized_sends, Ordering::Relaxed);
        }
        self.held.fetch_sub(
            (fold.tokens << REQUEST_BITS).wrapping_add(u64::from(fold.sends)),
            Ordering::Release,
        );
    }

    /// The release of a row that holds a dispatch of no tokens: each one
    /// that goes leaves the estimates' word and that count first and the
    /// held word next. So a read adds no price of a dispatch the held
    /// word has let go, and may miss the price of each one that its held
    /// word counts and that goes between its own loads.
    #[cold]
    #[inline(never)]
    fn release_marked(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) {
        for dispatches in held_lanes.iter_mut() {
            while let Some((_, size)) = dispatches.let_go(sampled_at_micros) {
                let gone = self.unprice(size);
                self.take_out(gone);
            }
        }
    }

    /// The dispatches the row counts, as the held word stands: the ones in
    /// its lanes and the ones it has folded.
    fn sends(&self) -> usize {
        // The word's low bits: no type here is narrower.
        (self.held.load(Ordering::Relaxed) & REQUEST_MASK) as usize
    }
}

/// One read of what a row holds ([`RankCredit::held_sends`]): its folds,
/// the dispatches of each of its lanes, oldest first, and its ended sends
/// beside what its far bound let go.
type HeldSends = (
    Folds,
    [Vec<(u64, SendSize)>; DISPATCH_LANES],
    [EndedSends; 2],
);

/// A row's ended sends as one read finds them: their requests and their
/// tokens, and the instant they count behind.
type EndedSends = ([i64; 2], u64);

/// How many workers a tally keeps a note of ([`Credits::forget`]): the
/// ones its newest membership changes named. A worker that a change named
/// ahead of this many others has none of its own: the next row of a rank
/// of it counts its ended sends behind the latest instant of a note that
/// went ([`Dropped`]), which is no earlier than its own was.
const DROPPED_KEPT: usize = 1_024;

/// The workers a tally's membership changes named, each beside the
/// instant the next row of a rank of it counts its ended sends behind
/// ([`Credits::forget`]).
#[derive(Debug, Default)]
struct Dropped {
    /// The notes of the newest [`DROPPED_KEPT`] workers, oldest first.
    notes: VecDeque<(WorkerId, u64)>,
    /// The latest instant of a note that left the list for a newer one:
    /// zero while none has. A worker with no note stands behind it, so
    /// the end of a send decided ahead of a change whose note went still
    /// takes nothing. A worker no change named stands behind it too: no
    /// send to that worker was decided so early.
    floor: u64,
}

impl Dropped {
    /// The instant the note of `worker` states, where a membership change
    /// named the worker and the list still keeps its note. Where it
    /// keeps none, the latest instant of a note that went: zero while
    /// every note stands. The note stays for the next reader: two threads
    /// that enter a rank of the worker at once read one instant.
    fn behind(&self, worker: WorkerId) -> u64 {
        let noted = self.notes.iter().rev().find(|(noted, _)| *noted == worker);
        noted.map_or(self.floor, |&(_, since)| since)
    }
}

/// A candidate row's identity in the tally: the worker and the DP rank. A row
/// is one worker or one rank of a data-parallel worker, and a rank's report
/// and credit are its own (design 5.3: a rank is a candidate), so two ranks of
/// one worker never share an entry.
type RankKey = (WorkerId, u16);

/// One send as a tally takes it ([`Credits::sent`]): the rank it landed
/// on, its instant on the engine's clock and its size. A placement that
/// owes its send under no lease states the three, as a lease's dispatch
/// states them of its lease and its target ([`Credits::dispatched`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RankSend {
    /// The worker and the rank of it the send went to.
    pub(super) rank: (WorkerId, u16),
    pub(super) at_micros: u64,
    pub(super) size: SendSize,
    /// The share of the prompt the send's decision said that worker
    /// holds, as a lease's dispatch states its pick's: none where the
    /// decision stated none. A tally reads none of it: a count that
    /// credits a send's remainder does.
    pub(super) share: Share,
}

#[cfg(feature = "in-process")]
impl RankSend {
    /// The rank the send went to and its prompt's tokens, stated or
    /// estimated: what an admission's load limit counts of it, as it counts a
    /// lease's dispatch ([`Lease::prompt_size`]).
    pub(crate) const fn counted(&self) -> ((WorkerId, u16), u32) {
        (self.rank, self.size.0 & SendSize::MOST)
    }

    /// The tokens of its prompt that the send's decision said its worker
    /// holds, by the share it states of the send's size, stated or
    /// estimated: what a count that credits a send's remainder reads of
    /// it, and an admission's load limit that reads the tokens left to
    /// prefill. A profile's count takes a send of no stated size whole all
    /// the same ([`DispatchCredit`](super::DispatchCredit)).
    pub(crate) fn held(&self) -> u32 {
        self.share.held_of(self.size.read())
    }
}

/// A slot of a [`RankTable`]: a rank beside its entry, or free.
type RankSlot = Option<(RankKey, Arc<RankCredit>)>;

/// A tally's entries by rank, as a decision's row loop reads them. Each slot
/// holds a rank beside its entry: a read starts at the slot the pair's hash
/// names and walks to the rank or to a free slot, where a general map's
/// probe of a group of slots cost a least-load decision about 3 % at 72
/// rows. At most half of the slots are held, so a walk ends.
#[derive(Clone, Debug, Default)]
pub(crate) struct RankTable {
    /// A power of two of slots, or none.
    slots: Box<[RankSlot]>,
    held: usize,
}

/// A [`RankTable`]'s slots, taken once ahead of a decision's row loop. The
/// loop finds each row's entry among them and loads the table's own words
/// at no row. A read through the table loads them anew at every row: the
/// loop calls a release, which may write memory for all the compiler knows.
#[derive(Clone, Copy)]
pub(crate) struct RankRows<'a> {
    slots: &'a [RankSlot],
}

impl<'a> RankRows<'a> {
    #[inline(always)]
    pub(crate) fn get(&self, rank: &RankKey) -> Option<&'a Arc<RankCredit>> {
        // A count nothing was sent under answers before it hashes.
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut at = RankTable::start(rank) & mask;
        loop {
            match self.slots.get(at)? {
                Some((held, since)) if held == rank => return Some(since),
                Some(_) => at = (at + 1) & mask,
                None => return None,
            }
        }
    }
}

impl RankTable {
    /// The slot a walk for `rank` starts at, before the table's mask: the
    /// hash a map takes of the pair, so ids a program states in a pattern
    /// start apart.
    #[inline(always)]
    fn start(rank: &RankKey) -> usize {
        FxBuildHasher.hash_one(rank) as usize
    }

    #[inline(always)]
    pub(crate) fn get(&self, rank: &RankKey) -> Option<&Arc<RankCredit>> {
        self.rows().get(rank)
    }

    /// The table's slots as a row loop takes them, once ahead of its rows.
    #[inline(always)]
    pub(crate) fn rows(&self) -> RankRows<'_> {
        RankRows { slots: &self.slots }
    }

    pub(crate) fn contains_key(&self, rank: &RankKey) -> bool {
        self.get(rank).is_some()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.held == 0
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &(RankKey, Arc<RankCredit>)> {
        self.slots.iter().flatten()
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &RankKey> {
        self.iter().map(|(rank, _)| rank)
    }

    /// Enters `since` under `rank`, which the table does not hold.
    fn insert(&mut self, rank: RankKey, since: Arc<RankCredit>) {
        if (self.held + 1) * 2 > self.slots.len() {
            let entries = std::mem::take(&mut self.slots);
            self.slots = vec![None; (entries.len() * 2).max(4)].into();
            self.held = 0;
            for (rank, since) in entries.into_vec().into_iter().flatten() {
                self.insert(rank, since);
            }
        }
        let mask = self.slots.len() - 1;
        let mut at = Self::start(&rank) & mask;
        while self.slots[at].is_some() {
            at = (at + 1) & mask;
        }
        self.slots[at] = Some((rank, since));
        self.held += 1;
    }

    /// The table of the entries `stays` keeps, laid anew in as many slots,
    /// and in none where no entry stays: a walk stops at a free slot, so
    /// none is freed in place.
    fn retained(&self, mut stays: impl FnMut(&RankKey, &Arc<RankCredit>) -> bool) -> Self {
        let mut next = Self {
            slots: vec![None; self.slots.len()].into(),
            held: 0,
        };
        for (rank, since) in self.iter() {
            if stays(rank, since) {
                next.insert(*rank, Arc::clone(since));
            }
        }
        if next.held == 0 {
            next.slots = Box::default();
        }
        next
    }
}

/// The since-report dispatch credit of a load scorer: per rank row, the
/// dispatches no report reflects yet. A decision and a dispatch to a rank the
/// tally knows load the table without a shared write (a read-write lock's
/// reader count is one, and eight deciders queued on it); a rank's first
/// dispatch and a membership change replace the table whole, which is rare.
/// Within a row the dispatches take per-thread lanes: deciders that read the
/// same minimum book the same rank, and one lock there queued them too.
#[derive(Debug)]
pub(crate) struct Credits {
    pub(crate) tally: ArcSwap<RankTable>,
    /// The workers a membership change named, each beside the instant
    /// the next row of a rank of it counts its ended sends behind
    /// ([`Self::forget`]): the newest [`DROPPED_KEPT`] of them, oldest
    /// first. Written where a membership change is told and read where a
    /// row is entered, and on no road of a decision or a send to a rank
    /// the tally knows.
    dropped: Mutex<Dropped>,
    /// The mark of each row the tally enters from here on
    /// ([`RankCredit::copied`]): the generation of the newest engine
    /// whose count took a copy that is told this tally's later words
    /// ([`Self::copy_told`]), and zero where none did. Written under
    /// the notes' lock, ahead of the first row a copy's walk reads. A
    /// row's entry reads it under that lock, and a send and an end
    /// under a load limit read it under their lane's
    /// ([`RankCredit::record_told`]).
    #[cfg(feature = "in-process")]
    pub(super) copied: AtomicU64,
}

impl Default for Credits {
    fn default() -> Self {
        Self {
            tally: ArcSwap::from_pointee(RankTable::default()),
            dropped: Mutex::default(),
            #[cfg(feature = "in-process")]
            copied: AtomicU64::new(0),
        }
    }
}

impl Credits {
    /// Dispatches no report reflects yet on `worker`, over every rank of it.
    pub(crate) fn held(&self, worker: WorkerId) -> usize {
        self.tally
            .load()
            .iter()
            .filter(|((id, _), _)| *id == worker)
            .map(|(_, since)| since.sends())
            .sum()
    }

    /// Dispatches no report reflects yet on one rank of `worker`.
    pub(crate) fn held_at(&self, worker: WorkerId, dp_rank: u16) -> usize {
        self.tally
            .load()
            .get(&(worker, dp_rank))
            .map_or(0, |since| since.sends())
    }

    /// The entry of `rank`, entered where the tally did not know the rank.
    /// `None` where a membership change took the rank away meanwhile.
    fn entry(&self, rank: RankKey) -> Option<Arc<RankCredit>> {
        if let Some(since) = self.tally.load().get(&rank) {
            return Some(Arc::clone(since));
        }
        // A rank of a worker that a membership change named stands
        // behind that change's note: the end of a send decided ahead of
        // the change takes nothing here. A rank of a worker no change
        // named starts at zero, and every send it records ends here.
        // The note is read and the row laid under the notes' lock, which
        // a change holds from its removal of a row to that row's note
        // ([`Self::forget`]): a row laid between those two would stand
        // behind the note before.
        let dropped = self.dropped.lock();
        let since = dropped.behind(rank.0);
        self.tally.rcu(|tally| {
            if tally.contains_key(&rank) {
                return Arc::clone(tally);
            }
            let mut next = RankTable::clone(tally);
            let row = RankCredit::behind(since);
            // A row laid behind a copy that is told on is born marked.
            #[cfg(feature = "in-process")]
            row.copied()
                .store(self.copied.load(Ordering::Relaxed), Ordering::Relaxed);
            next.insert(rank, Arc::new(row));
            Arc::new(next)
        });
        drop(dropped);
        self.tally.load().get(&rank).map(Arc::clone)
    }

    /// The tally without the ranks `gone` names: the table laid anew where a
    /// rank goes and kept as it stands where none does, as a membership change
    /// is rare and a decision never waits on it.
    ///
    /// The worker of each rank that goes is noted beside an instant: the
    /// change's own, where its host states one, and no earlier than the
    /// instant the rank's row counted its sends through
    /// ([`RankCredit::dropped_at`]). The change's instant is read on the
    /// engine's clock, `now`, behind the removal. A dispatch that found
    /// a row ahead of the removal may record on it behind the row's own
    /// instant: its lease was issued at or ahead of that read, so its
    /// end takes nothing of the worker's next row either. A host with
    /// no clock hands one that reads zero, and states no instant. A
    /// row that stands for a rank of the worker again counts its ended
    /// sends behind the noted instant ([`Self::entry`]). So the end of
    /// a send the dropped row took takes
    /// nothing of it, and neither does the end of a send that no row
    /// took, one dispatched while the worker was away. The tally keeps
    /// the notes of [`DROPPED_KEPT`] workers.
    ///
    /// One send is left to the note's wrong side: one decided ahead of
    /// the change and sent behind its removal of the rows, as across a
    /// leave and a return or a resize, counts on the new row, and its
    /// end takes nothing there.
    ///
    /// `named` is the worker the change names, noted beside the change's
    /// instant where its host states one: a worker that held no row has
    /// a note too, and the end of a send decided ahead of the change
    /// takes nothing of a row that stands for it behind the change.
    ///
    /// The notes' lock is held from the removal to the last note, and a
    /// rank's first send lays its row under that lock too
    /// ([`Self::entry`]): no row stands for a worker between its row's
    /// removal and its note.
    fn forget(
        &self,
        gone: impl Fn(&RankKey) -> bool,
        named: Option<WorkerId>,
        now: &dyn Fn() -> u64,
    ) {
        let mut dropped = self.dropped.lock();
        let stood = self.tally.rcu(|tally| {
            // A change that takes no rank keeps the table it found.
            if !tally.keys().any(&gone) {
                return Arc::clone(tally);
            }
            Arc::new(tally.retained(|rank, _| !gone(rank)))
        });
        let at_micros = now();
        for (rank, row) in stood.iter().filter(|(rank, _)| gone(rank)) {
            Self::note(&mut dropped, rank.0, row.dropped_at().max(at_micros));
        }
        if let Some(worker) = named.filter(|_| at_micros != 0) {
            Self::note(&mut dropped, worker, at_micros);
        }
    }

    /// Notes `worker` beside `since` among the workers a membership
    /// change named, or raises the note the worker has: a note never
    /// goes back. The oldest note leaves a full list, and the floor
    /// keeps its instant ([`Dropped`]).
    fn note(dropped: &mut Dropped, worker: WorkerId, since: u64) {
        let noted = dropped.notes.iter().position(|(noted, _)| *noted == worker);
        let was = noted.and_then(|at| dropped.notes.remove(at));
        let since = was.map_or(since, |(_, was)| was.max(since));
        if dropped.notes.len() == DROPPED_KEPT {
            let gone = dropped.notes.pop_front();
            dropped.floor = gone.map_or(dropped.floor, |(_, gone)| dropped.floor.max(gone));
        }
        dropped.notes.push_back((worker, since));
    }

    /// Takes the notes that the `standing` tallies keep, beside its own:
    /// of each worker the latest instant, and the highest floor
    /// ([`Dropped`]). A count that takes rows over takes these with them,
    /// the map of a count under its own settings or a copy
    /// ([`Self::copy_fullest`]). So a worker that a membership change
    /// named ahead of the take-over stands behind its note here too, and
    /// the end of a send decided ahead of that change takes nothing of
    /// the worker's next row. One list's lock is held at a time.
    pub(crate) fn take_notes<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        for credits in standing.filter(|credits| !std::ptr::eq(*credits, self)) {
            let (notes, floor) = {
                let theirs = credits.dropped.lock();
                (theirs.notes.clone(), theirs.floor)
            };
            let mut own = self.dropped.lock();
            own.floor = own.floor.max(floor);
            for (worker, since) in notes {
                Self::note(&mut own, worker, since);
            }
        }
    }

    /// Reads every send each row holds as ended ([`RankCredit::end_held`]):
    /// what a count does whose rows took no end until now, one that an
    /// engine's first load limit reads or one laid from a count that took
    /// none
    /// ([`DispatchCredit::ends_from`](super::dispatch_credit::DispatchCredit::ends_from)).
    #[cfg(feature = "in-process")]
    pub(crate) fn end_held(&self) {
        for (_, row) in self.tally.load().iter() {
            row.end_held();
        }
    }

    /// Holds from here on a copy of what the `standing` tallies hold: of
    /// each rank, the dispatches of the tally that holds the most there.
    /// A tally takes every dispatch its engine is told and lets go by
    /// time: a dispatch of its lanes at its own instant, a folded one with
    /// its fold. The fullest row of a rank is the one that counts the most
    /// at its own read, and no more is said of it: it can lack a dispatch
    /// another row of the rank still holds. One an earlier copy missed,
    /// which a row that came of that copy lacks too; one a row whose
    /// folds take no more let go ([`RankCredit::settle_held`]); or one
    /// this row let go where another row, read through other instants,
    /// keeps it, in a lane or in a fold. Every standing row of a rank is
    /// read, one row's lanes held at a time for the read of its
    /// dispatches alone, and the longest read is the one copied
    /// ([`Self::longest_read`]). The rows are compared by
    /// what was read under their locks, since the choice is handed the
    /// reads and no row: a release that crosses the copy takes no dispatch
    /// between the choice of a row and its read. The reads of a rank's
    /// rows are of different instants: a dispatch told between two of them
    /// is in the copy only where the longest read holds it. The folds of
    /// the row read enter first, as they stand
    /// ([`RankCredit::hold_folds`]). The dispatches of each of its lanes
    /// then enter the same lane here, at their instants and their sizes
    /// ([`RankCredit::hold_lane`]): what lands later folds in the copy as
    /// it folds in the row read. What this tally held until then is let
    /// go, and it shares no row with the standing ones.
    pub(crate) fn copy_fullest<'a>(&self, standing: impl Iterator<Item = &'a Self>) {
        let standing: Vec<&Self> = standing.collect();
        // The standing notes come first: a row laid here for a worker
        // that a change named ahead of the copy stands behind its note.
        self.take_notes(standing.iter().copied());
        let tallies: Vec<_> = standing
            .iter()
            .map(|credits| credits.tally.load_full())
            .collect();
        let mut next = RankTable::default();
        for (at, tally) in tallies.iter().enumerate() {
            for (rank, since) in tally.iter() {
                // A rank is entered where the first tally that holds it is
                // read, from the fullest row any tally holds of it.
                if tallies[..at].iter().any(|read| read.contains_key(rank)) {
                    continue;
                }
                let later = tallies[at + 1..].iter();
                let rows = std::iter::once(since).chain(later.filter_map(|tally| tally.get(rank)));
                let copy = RankCredit::default();
                // The ended sends of the row read go with its sends.
                copy.hold(&Self::longest_read(rows.map(|row| row.held_sends())));
                next.insert(*rank, Arc::new(copy));
            }
        }
        self.tally.store(Arc::new(next));
    }

    /// Holds on `copy` a copy of what this tally holds, and marks each
    /// row it read for `generation`, the copy's engine's: the count that
    /// holds this tally hands on to the copy each later word whose road
    /// names an older engine
    /// ([`DispatchCredit::copy_told`](super::dispatch_credit::DispatchCredit::copy_told)).
    /// A row is read and marked under one hold of its locks
    /// ([`RankCredit::copy_marked`]): a word is in the copy or finds the
    /// mark, and never both. The copy's table stands ahead of the first
    /// mark, so a word handed on finds its row. The walk holds the
    /// notes' lock, which a rank's first send holds ([`Self::entry`]):
    /// no row is laid here across the walk, and each one laid behind it
    /// is born marked. What the copy held until then is let go.
    #[cfg(feature = "in-process")]
    pub(crate) fn copy_told(&self, copy: &Self, generation: u64) {
        copy.take_notes(std::iter::once(self));
        let _notes = self.dropped.lock();
        let held = self.tally.load_full();
        let mut laid = RankTable::default();
        for (rank, _) in held.iter() {
            laid.insert(*rank, Arc::new(RankCredit::default()));
        }
        let laid = Arc::new(laid);
        copy.tally.store(Arc::clone(&laid));
        self.copied.store(generation, Ordering::Relaxed);
        for (rank, row) in held.iter() {
            if let Some(copy) = laid.get(rank) {
                row.copy_marked(generation, copy);
            }
        }
    }

    /// The row a word handed on lands on ([`Self::copy_told`]): the
    /// row of `rank`, entered where the tally does not know the rank
    /// and its row is `listed`, by the test the send's own dispatch
    /// asks. An end says no and enters nothing.
    #[cfg(feature = "in-process")]
    pub(crate) fn row_told(&self, rank: RankKey, listed: bool) -> Option<Arc<RankCredit>> {
        let known = self.tally.load().get(&rank).cloned();
        known.or_else(|| listed.then(|| self.entry(rank)).flatten())
    }

    /// The longest of `reads`, as it was read: of two as long, the
    /// earlier. A read is one row's folds and the dispatches of each of
    /// its lanes, and it is as long as the dispatches it counts, folded or
    /// not.
    ///
    /// Where no read counts a dispatch, the one whose ended sends count
    /// behind the latest instant: a row that holds no send still states
    /// the instant its last release counted through, or its worker's
    /// note. The copy stands behind it, so the end of a send that a
    /// report let go takes nothing of the copy either.
    fn longest_read(reads: impl Iterator<Item = HeldSends>) -> HeldSends {
        let counted = |(folds, lanes, _): &HeldSends| {
            let singles: usize = lanes.iter().map(Vec::len).sum();
            folds.sends() as usize + singles
        };
        let since = |(_, _, [(_, since), _]): &HeldSends| *since;
        let longest = reads.reduce(|longest, read| {
            let (most, more) = (counted(&longest), counted(&read));
            let later = more == 0 && most == 0 && since(&read) > since(&longest);
            if more > most || later {
                read
            } else {
                longest
            }
        });
        longest.unwrap_or_default()
    }

    /// Credits the rank a dispatch landed on. `credit` is handed the
    /// rank's entry with the dispatch's instant and its size
    /// ([`SendSize::of`]): the tokens its lease states, and where it
    /// states none its text's bytes over four as an estimate. `credit`
    /// records it ([`RankCredit::record`]). A count of sends records the
    /// size as it is, a profile's and the one a `least-load` built by
    /// hand keeps: the entry counts a send of no stated tokens as one of
    /// no stated size and keeps its estimate, and each reader prices it.
    /// `resident-work` keeps a tally of its own and records its mean
    /// there: a credit of no tokens would read its worker as free until
    /// that worker's next report.
    ///
    /// A rank the tally does not know is entered only where `present`
    /// says its row still stands, so a late dispatch enters no rank
    /// behind a removal. A rank the tally knows takes the dispatch
    /// unasked: a removal forgets the worker's entries, and a join of the
    /// id forgets what entered under it since.
    ///
    /// Built into each caller. An engine counts a send by one of two
    /// loops, and runs each a second time where an admission's load limits
    /// follow the counts. Left to the compiler, the two copies of a loop
    /// shared this function out of line: 15 instructions a dispatch,
    /// counted with Callgrind.
    #[inline(always)]
    pub(crate) fn dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) -> RankKey {
        // The decode side of a pair target is the pair's decode rank; the
        // target itself is the prefill. The credit dates from the dispatch,
        // so a report sampled while a queue held the decision does not
        // release it.
        let rank: RankKey = match side {
            Side::Decode => target.pair.map_or((target.id, target.dp_rank), |p| {
                (p.decode_id, p.decode_dp_rank)
            }),
            Side::Single | Side::Prefill | Side::Encode => (target.id, target.dp_rank),
        };
        let dispatched_micros = lease.issued_micros + u64::from(since_decision_micros);
        let size = || SendSize::of(lease);
        self.credit_rank(rank, dispatched_micros, size, present, credit);
        rank
    }

    /// Credits the rank `sent` landed on, with its instant and its size:
    /// the send of a placement that holds no lease
    /// ([`RankSend`]), credited by the function a lease's dispatch is
    /// credited by ([`Self::dispatched`]). `present` and `credit` are that
    /// function's.
    #[cfg(feature = "in-process")]
    pub(crate) fn sent(
        &self,
        sent: RankSend,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) {
        self.credit_rank(sent.rank, sent.at_micros, || sent.size, present, credit);
    }

    /// Credits `rank` with a send at `at_micros`, of the size `size`
    /// answers where an entry takes the send: the one way a send enters a
    /// tally, for a lease's dispatch and for the send of a placement that
    /// holds no lease alike.
    // In line: a lease's dispatch is this body in its own, as it was
    // written there.
    #[inline(always)]
    fn credit_rank(
        &self,
        rank: RankKey,
        at_micros: u64,
        size: impl FnOnce() -> SendSize,
        present: impl FnOnce() -> bool,
        credit: impl FnOnce(&RankCredit, u64, SendSize),
    ) {
        // A rank the tally knows is credited on its own entry; the first
        // dispatch to a rank enters it (another dispatch may have entered it
        // meanwhile: the entry the map holds is the one credited).
        if let Some(since) = self.tally.load().get(&rank) {
            credit(since, at_micros, size());
            return;
        }
        if !present() {
            return;
        }
        if let Some(since) = self.entry(rank) {
            credit(&since, at_micros, size());
        }
    }

    /// Drops the ranks a membership change takes away, and at a join the
    /// ranks held under the joining id. For a host that states no instant
    /// of the change ([`Self::membership_at`]).
    pub(crate) fn membership(&self, change: &Membership<'_>) {
        self.membership_at(change, &|| 0);
    }

    /// [`Self::membership`] with the engine's clock, `now`, which reads
    /// zero where its host states no instant. The change's instant is
    /// read on it behind the removal, and the worker a leave or a join
    /// names is noted beside it ([`Self::forget`]).
    pub(crate) fn membership_at(&self, change: &Membership<'_>, now: &dyn Fn() -> u64) {
        match change {
            // Every rank of the worker goes with it. A resized worker's ranks
            // are a new set: what a vanished rank held would never release,
            // and a kept rank's next report is one interval away. Rare, so a
            // walk over the tally is cheaper than a second index per worker.
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Resized(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // A join drops what a dispatch told behind the id's removal
            // entered: the worker that joins took none of those sends. A
            // send to the joining worker told ahead of this word goes with
            // them: an id alone does not tell the two apart. A join that
            // finds no rank of its id copies no map, and notes its worker
            // under the same hold of the notes' lock.
            Membership::Added(id) => {
                self.forget(|(worker, _)| worker == id, Some(*id), now);
            }
            // A snapshot (every worker of every pool, after a resync) stands
            // for removals that may never have arrived: only its ids keep a
            // tally. Rare, so a sorted copy is cheaper than a scan per row.
            Membership::Snapshot(ids) => {
                let mut sorted: Vec<u64> = ids.iter().map(|w| w.0).collect();
                sorted.sort_unstable();
                let gone = |(worker, _): &RankKey| sorted.binary_search(&worker.0).is_err();
                self.forget(gone, None, now);
            }
            Membership::Relabelled(_) | Membership::Left { .. } => {}
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/rank_credit/tests.rs"]
pub(crate) mod tests;
