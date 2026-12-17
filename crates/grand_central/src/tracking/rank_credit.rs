//! The credit of the sends to one rank since its last report: `RankCredit` holds one rank's
//! sends, `RankTable` (module `table`) finds a rank's entry and `Credits` (module `credits`) is
//! the tally built of the two.

use std::{
    cell::Cell,
    collections::VecDeque,
    sync::atomic::{AtomicBool, AtomicI64, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

use parking_lot::{Mutex, MutexGuard};

use crate::{
    engine::view::{tokens_or_text, WorkerId},
    tracking::lease::Lease,
};

mod credits;
mod table;

#[cfg(feature = "in-process")]
pub(crate) use self::credits::RankSend;
pub(crate) use self::{
    credits::Credits,
    table::{RankRows, RankTable},
};

/// The dispatches credited to one rank since its last load report, oldest first within each
/// lane. The held token-work and requests ride one atomic word, so deciding threads read a row
/// without a lock. The dispatches sit in [`DISPATCH_LANES`] lanes, each behind its own lock and
/// fed by the threads mapped to it, so concurrent dispatches to one row rarely share a lock. A
/// row past its bound keeps its oldest dispatches as two folds ([`Folds`]) and still counts
/// each of them.
///
/// # Invariants
/// - Locks go a lane's, then the folds', then `last_lane.retained_prefills`. A normal dispatch
///   record holds one lane alone; a skewed prefill record may take `last_lane.retained_prefills`
///   behind its lane lock, and no lane or folds lock is ever taken behind `retained_prefills`.
/// - A settle, a release, a read one by one and a copy's read hold the eight lanes in lane
///   order, and fold what waits past the bound first ([`RankCredit::settle_held`]).
/// - A release and a read one by one take the folds' lock only where [`RankCredit::folds_idle`]
///   is false; while the held word's count holds ([`LANES_MOST`]), none waits where it is true.
/// - A copy's read takes the folds' lock always, whatever the word counts. A told copy holds the
///   row it read while it lays the copy's row (`RankCredit::copy_marked`), never the reverse.
#[derive(Debug)]
pub(crate) struct RankCredit {
    /// The held token-work in the high bits and the held requests in the low
    /// [`REQUEST_BITS`]: one word, so a reader never sees a torn pair.
    held: AtomicU64,
    /// The held dispatches of no stated size, as wide as the held word's count, which bounds it.
    /// Raised behind the held word and lowered ahead of it ([`Self::held_word`]).
    unsized_held: AtomicU16,
    /// The estimates of the held dispatches of no stated size, summed ([`Self::counts_through`]).
    /// Raised and lowered as [`Self::unsized_held`] is.
    estimated_held: AtomicU64,
    /// The lowest of the lanes' front instants and the folds', `u64::MAX` for none: never above
    /// a lane's front, and at most [`READ_CALLED_FOR`] where a read is called for.
    oldest_micros: AtomicU64,
    /// Committed active prefill window deadline on the engine's microsecond clock (0 if none),
    /// advanced monotonically on actual dispatch/send. Lives on the same cache line as `held`.
    prefill_done: AtomicU64,
    /// Active provisional prefill window deadline for issued-but-not-yet-dispatched controller
    /// leases on this rank (0 if none); retired on dispatch, redirection, or abandonment.
    provisional_prefill: AtomicU64,
    /// The dispatches the folds hold, for a reader without the folds' lock. Stored under every
    /// lane's lock, so a reader under one finds it as the last settle or release left it.
    folded: AtomicU32,
    /// Fast-path presence flag for [`LastLane::retained_prefills`], packed into the 2-byte
    /// padding beside `unsized_held` and `folded` so [`RankCredit`] stays 640 bytes and
    /// [`LastLane`] fits an inline single-entry frontier inside its spare 24 bytes.
    has_retained: AtomicBool,
    /// The row's oldest dispatches past its bound.
    folds: Mutex<Folds>,
    lanes: [DispatchLane; DISPATCH_LANES - 1],
    last_lane: LastLane,
}

/// One dispatch's size: the tokens its lease stated or, where it stated none, an estimate. The
/// top bit marks an estimate, so either is held under 2^31 (a larger one as the largest under
/// it): a stated size is never read as an estimate.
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
    pub(crate) const fn read(self) -> u32 {
        self.0 & Self::MOST
    }
}

/// One dispatch held in a lane: its instant, its size, and its raw prefill
/// window duration in microseconds (0 when none), packed into the 4 bytes of
/// alignment padding beside [`SendSize`] so each entry stays 16 bytes and
/// reload copies evaluate each send's own `(start, raw_dur)` pair under the
/// destination `sent_ttl_ms` without cross-lane writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaneDispatch {
    at_micros: u64,
    size: SendSize,
    prefill_raw_dur: u32,
}

const _: () = assert!(size_of::<LaneDispatch>() == 16);

/// A lane's dispatches: the instant and the size of each, oldest first.
/// The one type that holds them: a record holds a dispatch here, and a
/// release and a settle let the oldest go. Its lane's lock guards it.
#[derive(Debug, Default)]
struct Dispatches(VecDeque<LaneDispatch>);

impl Dispatches {
    /// Holds one dispatch of `size` made at `at_micros` (with optional raw
    /// prefill duration `prefill_raw_dur`) at its instant's place: one that
    /// waited for the lock, or that a stepped clock dated earlier, comes behind
    /// a later one, and a release and a settle read a lane from its oldest.
    /// Instants mostly rise, so one no older than the newest is a push.
    // In line at its callers: as a call it costs each record of a send 12 instructions (Callgrind).
    #[inline(always)]
    fn hold(&mut self, at_micros: u64, size: SendSize, prefill_raw_dur: u32) {
        let entry = LaneDispatch {
            at_micros,
            size,
            prefill_raw_dur,
        };
        let newest = self.0.back().map(|d| d.at_micros);
        if newest.is_some_and(|newest| newest > at_micros) {
            let at = self.0.partition_point(|d| d.at_micros <= at_micros);
            self.0.insert(at, entry);
        } else {
            self.0.push_back(entry);
        }
    }

    /// The instant of the oldest dispatch held.
    fn oldest(&self) -> Option<u64> {
        self.0.front().map(|d| d.at_micros)
    }

    /// The instant of the newest dispatch held.
    fn newest(&self) -> Option<u64> {
        self.0.back().map(|d| d.at_micros)
    }

    /// Lets the oldest dispatch go where it was made at or before
    /// `through_micros`, and hands back its entry.
    fn let_go(&mut self, through_micros: u64) -> Option<LaneDispatch> {
        let entry = *self.0.front()?;
        if entry.at_micros > through_micros {
            return None;
        }
        self.0.pop_front();
        Some(entry)
    }

    /// How many dispatches it holds.
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// One lane of a row's dispatches, on a cache line of its own, so its traffic never invalidates
/// another lane. The row's head has no word to spare, so the lane's spare 24 bytes (`ended`)
/// hold, in the first three lanes only: the row's ended sends ([`Ended`]), what its far bound let
/// go ([`RankCredit::gone`]), and its mark (`RankCredit::copied`). A send and an end read the mark
/// only where a copy took the row's tally (`Credits::copy_told`).
#[derive(Debug, Default)]
#[repr(align(64))]
struct DispatchLane {
    dispatches: Mutex<Dispatches>,
    ended: Ended,
}

const _: () = assert!(size_of::<DispatchLane>() == 64);

/// Final dispatch lane (index `DISPATCH_LANES - 1`), also on its own 64-byte
/// cache line. Its spare 24 bytes hold [`RetainedPrefills`] behind its own
/// lock — inline for 0 or 1 active window (zero heap allocation on steady-state
/// and unsized workloads), spilling to a sorted Pareto `Vec` only when 2+
/// non-dominated windows overlap simultaneously — without taking
/// [`RankCredit::folds`] or growing [`Folds`] (72 B) or [`RankCredit`] (640 B).
#[derive(Debug, Default)]
#[repr(align(64))]
struct LastLane {
    dispatches: Mutex<Dispatches>,
    retained_prefills: Mutex<RetainedPrefills>,
}

const _: () = assert!(size_of::<LastLane>() == 64);

/// A row's ended sends: the requests and tokens of the sends that ended while the row held them,
/// and `since`, the instant they count behind (`RankCredit::send_ended`). Only an admission's
/// load limit reads them, as the row's sends less these (`RankCredit::ended_so_far`).
///
/// `since` is the instant the row's last release ran through ([`RankCredit::start_ended`]), or
/// the note of the worker's last membership change where the row stands for a rank again
/// ([`Credits::forget`]); zero for neither. It never goes back.
///
/// # Invariants
/// - The sums are signed: what the far bound lets go leaves them too, ended or not, so the held
///   sends less these stay the sends in flight ([`RankCredit::settle_held`]).
/// - A second set of these words keeps what went that way; a start lays it out of the sums again
///   while the release falls short of those sends ([`RankCredit::gone_behind`]).
/// - A send made at or before `since` adds no part to the sums, at its end or born ended
///   (`RankCredit::record_told`), and the far bound takes none out for it.
/// - A row that reads its sends as ended lets those sends go first (`RankCredit::end_held`).
#[derive(Debug, Default)]
struct Ended {
    since: AtomicU64,
    sends: [AtomicI64; 2],
}

/// Lanes per rank row. A deciding thread keeps the lane it drew first; a
/// host with more deciding threads than lanes shares them.
const DISPATCH_LANES: usize = 8;

/// Entries a row keeps between reports: a dispatch in a lane, or a fold ([`Folds`]). Counted at
/// a settle: between settles the dispatches past it wait in their lanes ([`SETTLE_BATCH`]).
pub(crate) const RANK_CREDIT_KEPT: u64 = 8_192;

/// The low bits of [`RankCredit::held`] that count requests, below the token-work: room for
/// [`LANES_MOST`] dispatches in the lanes and [`FOLDED_MOST`] in the folds.
const REQUEST_BITS: u32 = 16;
const REQUEST_MASK: u64 = (1 << REQUEST_BITS) - 1;

/// The dispatches a row's lanes hold at most: the bound, [`WAITING_MOST`] and one a deciding
/// thread, so the held word's count fills on no host where fewer than 7,168 record at once.
const LANES_MOST: u64 = 1 << 14;

/// The dispatches a row's folds hold at most, 49,152: the held word's count less the lanes'
/// share. At it a settle lets go what the lanes hold past their newest 8,192: 57,344 at most stay.
const FOLDED_MOST: u64 = (1 << REQUEST_BITS) - LANES_MOST;

/// A dispatch that brings the lanes' dispatches past the bound to a multiple of this settles
/// ([`RankCredit::past_bound`]). Larger takes the locks less often and holds them longer.
const SETTLE_BATCH: u64 = 256;

/// Dispatches past the bound a row lets wait before each further one settles them itself. Past
/// it the lanes hold this many past the bound and one dispatch a caller, and no more.
const WAITING_MOST: u64 = 4 * SETTLE_BATCH;

/// A row's oldest instant where a read is called for: the lowest above instant zero.
///
/// # Invariants
/// - A read of no sample, and one of a report sampled at the clock's origin, releases through
///   zero and takes no release here; every read with a sample does ([`RankCredit::reaches`]).
/// - The first dispatch past the bound of a row with no fold lowers the word to it
///   ([`RankCredit::past_bound`]): the first read with a sample releases or seals its first fold.
/// - A release stores it again where it leaves a first fold unsealed (one through zero does), and
///   a copy lays it with such a fold ([`RankCredit::hold_folds`]).
/// - A record only lowers it, so it stays under every instant but zero; a dispatch dated at this
///   instant goes at the release it calls for.
/// - Stored behind the dispatch's count: a read between the two takes no release, the read behind
///   it seals, and the first fold takes as many more dispatches as landed between those reads.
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
    /// The dispatches folded in, none where the fold does not stand: at most [`FOLDED_MOST`], or
    /// what one settle lets go, summed exactly while fewer than 2^32 ([`RankCredit::settle_held`]).
    sends: u32,
    /// How many of them stated no size, in 16 bits wrapping as the row's word does: a fold that
    /// stands holds fewer, what a settle lets go in one step can hold more.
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

/// Inline capacity for stack-allocated [`PrefillFrontier`] temporaries before
/// spilling to a heap `Vec`.
const INLINE_FRONTIER_CAP: usize = 4;

#[inline(always)]
fn prefill_end(entry: (u64, u32)) -> u64 {
    entry.0.saturating_add(u64::from(entry.1))
}

/// Push `(start, raw_dur)` onto a sorted Pareto frontier (`strictly ascending
/// start`, `strictly decreasing end`) when `start` is at or after the last
/// entry's start: amortized O(1).
#[inline(always)]
fn push_monotonic_vec(entries: &mut Vec<(u64, u32)>, start: u64, raw_dur: u32) {
    if start == 0 || raw_dur == 0 {
        return;
    }
    let end = prefill_end((start, raw_dur));
    while entries.last().is_some_and(|&e| prefill_end(e) <= end) {
        entries.pop();
    }
    if entries.last().is_some_and(|&(s, _)| s == start) {
        return;
    }
    entries.push((start, raw_dur));
}

/// Insert `(start, raw_dur)` into a sorted Pareto `Vec`, keeping strictly
/// ascending `start` and strictly decreasing `end`.
fn record_sorted_vec(entries: &mut Vec<(u64, u32)>, start: u64, raw_dur: u32) {
    if start == 0 || raw_dur == 0 {
        return;
    }
    if entries.last().is_none_or(|&(s, _)| start >= s) {
        push_monotonic_vec(entries, start, raw_dur);
        return;
    }
    let end = prefill_end((start, raw_dur));
    let pos = entries.partition_point(|&(s, _)| s < start);
    if pos < entries.len() && prefill_end(entries[pos]) >= end {
        return;
    }
    let mut lo = pos;
    while lo > 0 && prefill_end(entries[lo - 1]) <= end {
        lo -= 1;
    }
    let hi = if pos < entries.len() && entries[pos].0 == start {
        pos + 1
    } else {
        pos
    };
    if lo < hi {
        entries[lo] = (start, raw_dur);
        if lo + 1 < hi {
            entries.drain(lo + 1..hi);
        }
    } else {
        entries.insert(pos, (start, raw_dur));
    }
}

/// Merge sorted Pareto frontier `extra` into sorted Pareto `vec` in place in
/// O(|vec| + |extra|) time with zero temporary allocations and zero growth
/// whenever the final merged frontier fits in `vec.capacity()`.
fn merge_sorted_into_vec(vec: &mut Vec<(u64, u32)>, extra: &[(u64, u32)]) {
    if extra.is_empty() {
        return;
    }
    if vec.is_empty() {
        vec.extend_from_slice(extra);
        return;
    }
    if extra[0].0 >= vec[vec.len() - 1].0 {
        for &(s, d) in extra {
            push_monotonic_vec(vec, s, d);
        }
        return;
    }
    // Step 1: drop every entry in `vec` dominated by any entry in `extra` in
    // one O(|vec| + |extra|) pass. Because `extra` has strictly ascending
    // `start` and strictly decreasing `end`, the first `extra[j]` with
    // `start >= v.0` has the largest `end` among all entries at or after `v.0`.
    let mut j = 0usize;
    vec.retain(|&v| {
        while j < extra.len() && extra[j].0 < v.0 {
            j += 1;
        }
        j == extra.len() || prefill_end(extra[j]) < prefill_end(v)
    });
    if vec.is_empty() {
        vec.extend_from_slice(extra);
        return;
    }
    // Step 2: every remaining entry in `vec` belongs in the final frontier.
    // Count how many entries in `extra` are not dominated by surviving `vec`
    // entries so we resize to the exact final length once (never reallocating
    // when the final merged frontier fits in `vec.capacity()`).
    let mut extra_surviving = 0usize;
    let mut vi = 0usize;
    for &e in extra {
        while vi < vec.len() && vec[vi].0 < e.0 {
            vi += 1;
        }
        if vi == vec.len() || prefill_end(vec[vi]) < prefill_end(e) {
            extra_surviving += 1;
        }
    }
    if extra_surviving == 0 {
        return;
    }
    let old_len = vec.len();
    let new_len = old_len + extra_surviving;
    vec.resize(new_len, (0, 0));
    // Step 3: backward two-pointer merge into `vec[..new_len]`. Shifting
    // surviving `vec` entries with `start > e.0` right first ensures `vec[..i]`
    // holds untouched surviving `vec` entries with `start <= e.0` while
    // `vec[w..new_len]` holds the already-merged frontier with `start > e.0`.
    let mut w = new_len;
    let mut i = old_len;
    for &e in extra.iter().rev() {
        while i > 0 && vec[i - 1].0 > e.0 {
            i -= 1;
            w -= 1;
            vec[w] = vec[i];
        }
        let dominated = (i > 0 && vec[i - 1].0 == e.0)
            || (w < new_len && prefill_end(vec[w]) >= prefill_end(e));
        if dominated {
            continue;
        }
        w -= 1;
        vec[w] = e;
    }
    debug_assert_eq!(w, i);
}

/// Linear two-pointer merge of two sorted Pareto frontier slices into a fresh
/// [`PrefillFrontier`], staying inline (zero heap allocations) whenever the
/// merged frontier holds at most [`INLINE_FRONTIER_CAP`] entries.
fn merge_sorted_frontiers(a: &[(u64, u32)], b: &[(u64, u32)]) -> PrefillFrontier {
    let mut out = PrefillFrontier::default();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let next = if a[i].0 <= b[j].0 {
            let e = a[i];
            i += 1;
            e
        } else {
            let e = b[j];
            j += 1;
            e
        };
        out.push_monotonic(next.0, next.1);
    }
    while i < a.len() {
        out.push_monotonic(a[i].0, a[i].1);
        i += 1;
    }
    while j < b.len() {
        out.push_monotonic(b[j].0, b[j].1);
        j += 1;
    }
    out
}

/// Sorted Pareto frontier of non-dominated `(start_micros, raw_dur_micros)`
/// prefill windows (`strictly ascending start`, `strictly decreasing
/// start + raw_dur`). Keeps up to [`INLINE_FRONTIER_CAP`] entries inline so
/// steady-state folds, releases, and merges allocate nothing, spilling to a
/// `Vec` only when more non-dominated windows coexist.
#[derive(Clone, Debug)]
struct PrefillFrontier {
    inline: [(u64, u32); INLINE_FRONTIER_CAP],
    len: u8,
    spill: Option<Vec<(u64, u32)>>,
}

impl Default for PrefillFrontier {
    fn default() -> Self {
        Self {
            inline: [(0, 0); INLINE_FRONTIER_CAP],
            len: 0,
            spill: None,
        }
    }
}

impl PrefillFrontier {
    fn is_empty(&self) -> bool {
        self.slice().is_empty()
    }

    fn slice(&self) -> &[(u64, u32)] {
        match &self.spill {
            Some(vec) => vec.as_slice(),
            None => &self.inline[..usize::from(self.len)],
        }
    }

    fn from_slice(entries: &[(u64, u32)]) -> Self {
        let mut out = Self::default();
        if entries.len() <= INLINE_FRONTIER_CAP {
            out.inline[..entries.len()].copy_from_slice(entries);
            out.len = entries.len() as u8;
        } else {
            out.spill = Some(entries.to_vec());
        }
        out
    }

    fn into_vec(self) -> Vec<(u64, u32)> {
        match self.spill {
            Some(vec) => vec,
            None => self.inline[..usize::from(self.len)].to_vec(),
        }
    }

    /// Monotonic append when `start` is guaranteed `>=` the last entry's start.
    #[inline]
    fn push_monotonic(&mut self, start: u64, raw_dur: u32) {
        if start == 0 || raw_dur == 0 {
            return;
        }
        if let Some(vec) = self.spill.as_mut() {
            push_monotonic_vec(vec, start, raw_dur);
            return;
        }
        let end = prefill_end((start, raw_dur));
        let mut len = usize::from(self.len);
        while len > 0 && prefill_end(self.inline[len - 1]) <= end {
            len -= 1;
        }
        if len > 0 && self.inline[len - 1].0 == start {
            self.len = len as u8;
            return;
        }
        if len < INLINE_FRONTIER_CAP {
            self.inline[len] = (start, raw_dur);
            self.len = (len + 1) as u8;
        } else {
            let mut vec = Vec::with_capacity(INLINE_FRONTIER_CAP * 2);
            vec.extend_from_slice(&self.inline[..len]);
            vec.push((start, raw_dur));
            self.len = 0;
            self.spill = Some(vec);
        }
    }

    fn record(&mut self, start: u64, raw_dur: u32) {
        if start == 0 || raw_dur == 0 {
            return;
        }
        if let Some(vec) = self.spill.as_mut() {
            record_sorted_vec(vec, start, raw_dur);
            return;
        }
        let len = usize::from(self.len);
        if len == 0 || start >= self.inline[len - 1].0 {
            self.push_monotonic(start, raw_dur);
            return;
        }
        let end = prefill_end((start, raw_dur));
        let pos = self.inline[..len].partition_point(|&(s, _)| s < start);
        if pos < len && prefill_end(self.inline[pos]) >= end {
            return;
        }
        let mut lo = pos;
        while lo > 0 && prefill_end(self.inline[lo - 1]) <= end {
            lo -= 1;
        }
        let hi = if pos < len && self.inline[pos].0 == start {
            pos + 1
        } else {
            pos
        };
        let new_len = len - (hi - lo) + 1;
        if new_len <= INLINE_FRONTIER_CAP {
            if hi != lo + 1 {
                self.inline.copy_within(hi..len, lo + 1);
            }
            self.inline[lo] = (start, raw_dur);
            self.len = new_len as u8;
        } else {
            let mut vec = Vec::with_capacity(new_len.max(INLINE_FRONTIER_CAP * 2));
            vec.extend_from_slice(&self.inline[..lo]);
            vec.push((start, raw_dur));
            vec.extend_from_slice(&self.inline[hi..len]);
            self.len = 0;
            self.spill = Some(vec);
        }
    }

    fn merge_sorted(&mut self, other: &[(u64, u32)]) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = Self::from_slice(other);
            return;
        }
        if let Some(vec) = self.spill.as_mut() {
            merge_sorted_into_vec(vec, other);
            return;
        }
        if self.slice().last().is_some_and(|&(s, _)| other[0].0 >= s) {
            for &(s, d) in other {
                self.push_monotonic(s, d);
            }
            return;
        }
        *self = merge_sorted_frontiers(self.slice(), other);
    }

    fn merge_frontier(&mut self, other: Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other;
            return;
        }
        self.merge_sorted(other.slice());
    }
}

/// Retained prefill storage living inside [`LastLane`]'s spare 24 bytes.
/// Keeps 0 or 1 active window inline with zero heap allocation (covering
/// steady-state unsized sends and uniform prompt workloads) and spills to a
/// reusable sorted Pareto `Vec` only when 2+ non-dominated windows overlap.
#[derive(Clone, Debug, Default)]
enum RetainedPrefills {
    #[default]
    Empty,
    One(u64, u32),
    #[expect(
        clippy::box_collection,
        reason = "keeps RetainedPrefills at 16 bytes so LastLane fits in one 64-byte cache line"
    )]
    Many(Box<Vec<(u64, u32)>>),
}

const _: () = assert!(size_of::<RetainedPrefills>() == 16);

impl RetainedPrefills {
    fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::One(..) => false,
            Self::Many(vec) => vec.is_empty(),
        }
    }

    fn to_frontier(&self) -> PrefillFrontier {
        match self {
            Self::Empty => PrefillFrontier::default(),
            Self::One(s, d) => PrefillFrontier::from_slice(&[(*s, *d)]),
            Self::Many(vec) => PrefillFrontier::from_slice(vec),
        }
    }

    fn prune_expired(&mut self, through_micros: u64) {
        match self {
            Self::Empty => {}
            Self::One(s, d) => {
                if prefill_end((*s, *d)) <= through_micros {
                    *self = Self::Empty;
                }
            }
            Self::Many(vec) => {
                // `end` is strictly decreasing, so expired entries form a
                // contiguous suffix. Keep the Vec's capacity for burst reuse.
                let keep = vec.partition_point(|&e| prefill_end(e) > through_micros);
                vec.truncate(keep);
            }
        }
    }

    fn record_one(&mut self, start: u64, raw_dur: u32) {
        if start == 0 || raw_dur == 0 {
            return;
        }
        match self {
            Self::Empty => *self = Self::One(start, raw_dur),
            Self::One(s, d) => {
                let merged = merge_sorted_frontiers(&[(*s, *d)], &[(start, raw_dur)]);
                let slice = merged.slice();
                if slice.len() == 1 {
                    *self = Self::One(slice[0].0, slice[0].1);
                } else {
                    *self = Self::Many(Box::new(merged.into_vec()));
                }
            }
            Self::Many(vec) => record_sorted_vec(vec, start, raw_dur),
        }
    }

    fn merge_sorted(&mut self, extra: &[(u64, u32)]) {
        if extra.is_empty() {
            return;
        }
        if extra.len() == 1 {
            self.record_one(extra[0].0, extra[0].1);
            return;
        }
        match self {
            Self::Empty => *self = Self::Many(Box::new(extra.to_vec())),
            Self::One(s, d) => {
                let merged = merge_sorted_frontiers(&[(*s, *d)], extra);
                let slice = merged.slice();
                if slice.len() == 1 {
                    *self = Self::One(slice[0].0, slice[0].1);
                } else {
                    *self = Self::Many(Box::new(merged.into_vec()));
                }
            }
            Self::Many(vec) => merge_sorted_into_vec(vec, extra),
        }
    }
}

/// A row's two folds: past [`RANK_CREDIT_KEPT`] entries its oldest dispatches go into the first,
/// or into the second once the first is sealed. A release lets go a fold whose instant it
/// reaches and seals a first fold it falls short of, so that instant stays and a later report
/// reaches it; unsealed, a row that took more than its bound between a sample and its read would
/// move its one fold's instant past every sample. So where dispatches land in instant order, a
/// row counts more than no report reflects by at most what one sealed fold holds.
///
/// # Invariants
/// - A settle folds late dispatches, dated before a sealed first fold's newest, into that fold
///   without moving its instant: one per entry past the bound, as far as the folds have room.
/// - So the second fold holds no dispatch dated before the first one's newest, and is never
///   dated ahead of it.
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

/// Maximum active prefill window tracked per rank (2 seconds), preventing
/// pathological prompt lengths from dominating load indefinitely.
pub(crate) const MAX_PREFILL_WINDOW_MICROS: u64 = 2_000_000;

/// The three numbers a row's read hands a stage that prices a send of no
/// stated size itself ([`RankCredit::sent_through`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SentCredit {
    /// The held dispatches.
    pub(crate) requests: u32,
    /// The token-work of the held dispatches that stated a size.
    pub(crate) tokens: u64,
    /// How many of the held dispatches stated no size.
    pub(crate) unsized_requests: u32,
}

/// The sends a row holds and their prompt tokens: the two numbers a document's `sent.` terms
/// read ([`DispatchCreditPass::counts`](crate::tracking::DispatchCreditPass::counts)).
/// [`CreditedDispatches`](crate::tracking::CreditedDispatches) states the stated tokens and the
/// estimates apart, and how many sends stated none. The pair is closed: a further number goes
/// there. A stage that reads `tokens` is to ask for each request's size
/// ([`Needs::prompt_size`](crate::document::Needs::prompt_size)): where no stage asks, a host
/// that can send a request on without reading its prompt may state no bytes of its text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "the pair is closed: see its doc")]
pub struct DispatchCounts {
    /// The number of sends.
    pub requests: u32,
    /// The sends' prompt tokens, summed: each one's stated count or, where it stated none, its
    /// text's bytes over four, each held under 2^31.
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
            prefill_done: AtomicU64::new(0),
            provisional_prefill: AtomicU64::new(0),
            folded: AtomicU32::new(0),
            has_retained: AtomicBool::new(false),
            folds: Mutex::default(),
            lanes: Default::default(),
            last_lane: LastLane::default(),
        }
    }
}

/// A dispatch on its way out of a row: the held word still counts it, and its price is out of
/// the other two words ([`RankCredit::unprice`]: its estimate, and its mark in the count of no
/// stated size). One that stated its size has no price ([`RankCredit::unpriced_stated`]). The
/// held word's step takes the value, so the dispatch leaves that word behind its price.
#[must_use = "the held word still counts the dispatch"]
struct Unpriced(SendSize);

/// A row's held word as one load found it ([`RankCredit::held_word`]). The
/// loads of the row's other two words take this value: a read hands them
/// the one its own load made, so it loads them behind the held word.
struct HeldWord(u64);

impl RankCredit {
    #[inline(always)]
    fn lane_dispatches(&self, at: usize) -> &Mutex<Dispatches> {
        if at < DISPATCH_LANES - 1 {
            &self.lanes[at].dispatches
        } else {
            &self.last_lane.dispatches
        }
    }

    /// One dispatch as the held word counts it.
    fn weight(tokens: u32) -> u64 {
        u64::from(tokens) << REQUEST_BITS | 1
    }

    /// Holds one dispatch of `size` made at `at_micros`. A dispatch that
    /// stated no size is counted as one, and its estimate is kept beside
    /// the stated token-work.
    pub(crate) fn record(&self, at_micros: u64, size: SendSize) {
        self.record_with(at_micros, size, None, |_| {});
    }

    /// Holds one dispatch of `size` made at `at_micros` and, when `prefill` is
    /// `Some((prefill_at, raw_dur, ttl_micros))`, books its active prefill window
    /// under the same lane lock so a concurrent copy sees both or neither.
    #[inline(always)]
    pub(crate) fn record_prefill(
        &self,
        at_micros: u64,
        size: SendSize,
        prefill: Option<(u64, u64, u64)>,
    ) {
        self.record_with(at_micros, size, prefill, |_| {});
    }

    /// [`Self::record`] by the roads a document with a load limit alone takes. Hands back the
    /// row's mark ([`Self::copied`]), read under the lane's lock, where `marked`, the tally's
    /// mark, is set; zero where not. `ended` says whether the send is born ended, one whose end
    /// the count takes nothing of
    /// ([`DispatchCredit::ahead`](super::dispatch_credit::DispatchCredit::ahead)): its part joins
    /// the row's ended sends under the lane's lock, in the step that holds the send, where it is
    /// dated after their instant ([`Ended`]).
    ///
    /// # Invariants
    /// - A copy's read holds every lane's lock, so the send is in the copy or finds its mark. One
    ///   that reads `marked` at zero is in every copy: a copy stores it ahead of its first row.
    /// - `ended` is asked under the lane's lock: [`Self::end_held`], under every lane's lock behind
    ///   a moved cutoff's store, counts the send among the others, or the send finds the cutoff.
    /// - A release holds every lane's lock: it finds the send and its part, or neither.
    /// - A send dated at or before the ended sends' instant adds no part: a release's report states
    ///   it; made ahead of a membership note, it counts a part high to the next report or change.
    #[cfg(all(feature = "in-process", test))]
    #[inline(always)]
    pub(crate) fn record_told(
        &self,
        at_micros: u64,
        size: SendSize,
        ended: impl FnOnce() -> bool,
        marked: &AtomicU64,
    ) -> u64 {
        self.record_told_with_prefill(at_micros, size, None, ended, marked)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn record_told_with_prefill(
        &self,
        at_micros: u64,
        size: SendSize,
        prefill: Option<(u64, u64, u64)>,
        ended: impl FnOnce() -> bool,
        marked: &AtomicU64,
    ) -> u64 {
        let mut copied = 0;
        self.record_with(at_micros, size, prefill, |row| {
            if ended() && at_micros > row.ended().since.load(Ordering::SeqCst) {
                row.end(1, i64::from(size.read()));
            }
            if marked.load(Ordering::Relaxed) != 0 {
                copied = row.copied().load(Ordering::Relaxed);
            }
        });
        copied
    }

    /// [`Self::record_told_with_prefill`] of a send that is not born ended, out of
    /// line as [`Self::record`] is: the record of every send but one
    /// that a push's own moment brings.
    #[cfg(feature = "in-process")]
    pub(crate) fn record_marked_with_prefill(
        &self,
        at_micros: u64,
        size: SendSize,
        prefill: Option<(u64, u64, u64)>,
        marked: &AtomicU64,
    ) -> u64 {
        self.record_told_with_prefill(at_micros, size, prefill, || false, marked)
    }

    /// [`Self::record`], with `held_too` run behind the row's words and
    /// under the lane's lock still: what a send under a load limit adds
    /// there (`Self::record_told`). Built into its callers: a
    /// record that adds nothing is the body it was.
    #[inline(always)]
    fn record_with(
        &self,
        at_micros: u64,
        size: SendSize,
        prefill: Option<(u64, u64, u64)>,
        held_too: impl FnOnce(&Self),
    ) {
        let (lane_raw_dur, skewed_prefill) = match prefill {
            Some((prefill_at, raw_dur, _)) if prefill_at != 0 && raw_dur != 0 => {
                let clamped = raw_dur.min(MAX_PREFILL_WINDOW_MICROS) as u32;
                if prefill_at == at_micros {
                    // Normal unskewed dispatch: keep `(at_micros, clamped)`
                    // inline in the lane entry so the hot path takes only its
                    // own lane lock.
                    (clamped, None)
                } else {
                    // Any timestamp difference (`prefill_at != at_micros`,
                    // including mild controller receipt clamps): retain the
                    // exact `(prefill_at, clamped)` pair on the frontier so a
                    // spec reload changing `sent_report_delay_ms` never shifts
                    // the TTL anchor from `prefill_at` to `at_micros`.
                    (0, Some((prefill_at, clamped)))
                }
            }
            _ => (0, None),
        };
        let at = lane_of_this_thread();
        let mut dispatches = self.lane_dispatches(at).lock();
        dispatches.hold(at_micros, size, lane_raw_dur);
        // `SeqCst`, as the read is ([`Self::held_word`]): a load limit reads this word behind its
        // store of its table of senders, and a send reads that table behind this add: one side
        // finds the other's write.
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
        if let Some((prefill_at, raw_dur, ttl_micros)) = prefill {
            if let Some((s, d)) = skewed_prefill {
                self.retain_prefill(s, d);
            }
            self.advance_prefill_done(prefill_at, raw_dur, ttl_micros);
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

    /// Behind the record of a dispatch that found the row at its bound, `held` being the word as
    /// its own add found it. The first past the bound of a row with no fold calls for a read
    /// ([`READ_CALLED_FOR`]); one that brings the waiting to a multiple of [`SETTLE_BATCH`], or
    /// finds [`WAITING_MOST`] waiting, settles ([`Self::settle`]). How many wait is only a hint:
    /// the settle counts the lanes again under its locks.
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

    /// [`Self::settle`] under the lane and fold locks its caller holds: the oldest dispatches past
    /// the bound go into the open fold ([`Self::take_oldest`]), late ones first into a sealed
    /// first fold ([`Folds`]), and a fold born here, an entry itself, takes one more. Right at any
    /// call: it counts the lanes under the locks and moves only what stands past the bound then.
    ///
    /// # Invariants
    /// - A release, a read one by one and a copy's read run it first, so while the folds have room
    ///   each finds the folds every dispatch would have left; only a release changes which is open.
    /// - Full folds ([`FOLDED_MOST`]) take no more: the lanes let go what they hold past their
    ///   newest [`RANK_CREDIT_KEPT`], as two folds, those at or before [`Ended`]'s instant first.
    /// - Each of the two leaves the three words in one step ([`Self::take_fold_out`]): a read
    ///   between them reads high, never low; a load limit's (first lane's lock) never lands there.
    /// - Exact while fewer than 2^32 go ([`Fold::sends`]); while the held word's count holds
    ///   ([`LANES_MOST`]), fewer than 8,192 go.
    /// - The row's oldest instant stays: a value too low costs a release walk, never a missed one.
    fn settle_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        folds: &mut Folds,
    ) {
        let singles: usize = held_lanes.iter().map(|lane| lane.len()).sum();
        let mut singles = singles as u64;
        let mut folded_prefills = PrefillFrontier::default();
        let (mut past, mut room) = (folds.past(singles), folds.room());
        if folds.sealed && past != 0 && room != 0 {
            // A lane's front dated before the sealed fold's newest landed
            // late, so that newest is past the clock's origin.
            let newest = folds.first.newest_micros;
            let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
            if fronts.min().is_some_and(|oldest| oldest < newest) {
                let count = past.min(room);
                let joined = Self::take_oldest(
                    held_lanes,
                    count,
                    newest - 1,
                    &mut folds.first,
                    &mut folded_prefills,
                );
                (singles, past, room) = (singles - joined, past - joined, room - joined);
            }
        }
        if past != 0 && room != 0 {
            let born = u64::from(!folds.open().stands());
            let count = (past + born).min(room);
            let mut open = *folds.open();
            singles -=
                Self::take_oldest(held_lanes, count, u64::MAX, &mut open, &mut folded_prefills);
            *folds.open() = open;
        }
        let over = singles.saturating_sub(RANK_CREDIT_KEPT);
        if over != 0 && folds.room() == 0 {
            // Sends made at or before the ended sends' instant go first and leave those sums
            // alone: none has a part there ([`Ended`]). A release stores its instant ahead of
            // this settle, so what its own report covers goes this way too.
            let since = self.ended().since.load(Ordering::Relaxed);
            let mut stated = Fold::default();
            let over = over
                - Self::take_oldest(held_lanes, over, since, &mut stated, &mut folded_prefills);
            if stated.stands() {
                self.take_fold_out(stated);
            }
            // The rest leave the ended sends as they leave the held word, ended or not
            // ([`Ended`]).
            let mut gone = Fold::default();
            if Self::take_oldest(held_lanes, over, u64::MAX, &mut gone, &mut folded_prefills) != 0 {
                let tokens = gone.tokens.saturating_add(gone.estimates);
                let tokens = i64::try_from(tokens).unwrap_or(i64::MAX);
                self.end(-i64::from(gone.sends), -tokens);
                self.let_go(i64::from(gone.sends), tokens, gone.newest_micros);
                self.take_fold_out(gone);
            }
        }
        if !folded_prefills.is_empty() {
            self.merge_retained_prefills(&folded_prefills, None);
        }
        self.publish_folds(folds);
    }

    /// Moves at most `count` of the oldest dispatches, none dated past `through_micros`, into
    /// `fold`, and says how many went. By instant across the lanes, the lower lane first at one
    /// instant: the lanes keep no order of two such dispatches, where the gateway's history folds
    /// them in booking order. A lane hands its dispatches in one run while they stay the row's
    /// oldest ([`Self::oldest_run`]).
    fn take_oldest(
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        count: u64,
        through_micros: u64,
        fold: &mut Fold,
        retained: &mut PrefillFrontier,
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
                let Some(entry) = lane.let_go(run_through) else {
                    break;
                };
                if entry.prefill_raw_dur != 0 {
                    retained.record(entry.at_micros, entry.prefill_raw_dur);
                }
                sum.take(entry.at_micros, entry.size);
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

    /// The lane whose front (in `fronts`) is the row's oldest, the lower lane at one instant, and
    /// the instant through which its dispatches stay the oldest: the other lanes' lowest front,
    /// less a microsecond where that front's lane is lower. `None` where no lane holds one.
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

    /// Whether the row holds no fold and no dispatch past its bound, read under every lane's
    /// lock, where both words stand still: a release and a read one by one of such a row leave
    /// the folds' lock alone.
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

    /// The second step at a release: takes the dispatch its lane let go out of the held word,
    /// with `Release` ordering ([`Self::held_word`]).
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
        std::array::from_fn(|i| self.lane_dispatches(i).lock())
    }

    /// The held requests and their tokens, stated or estimated, once the dispatches made at or
    /// before `through_micros` are released: a report sampled then reflects them, or a time limit
    /// ends them. A folded dispatch goes with the newest of its fold ([`Folds`]). What a
    /// document's `sent.` terms read. Inlined into a reader's row loop, with the release behind a
    /// call; the loads are ordered as [`Self::held_word`] says.
    #[inline(always)]
    pub(crate) fn counts_through(&self, through_micros: u64) -> DispatchCounts {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        self.counts_behind(&held)
    }

    /// The held requests and stated token-work of [`Self::counts_through`], with the count of
    /// the held dispatches of no tokens in the estimates' place ([`Self::held_word`]).
    #[inline(always)]
    pub(crate) fn sent_through(&self, through_micros: u64) -> SentCredit {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        self.sent_behind(&held)
    }

    /// The three numbers of [`Self::sent_through`] and the summed estimates of the held
    /// dispatches that stated no size, once the dispatches made at or before `through_micros`
    /// are released.
    #[inline(always)]
    pub(crate) fn credited_through(&self, through_micros: u64) -> (SentCredit, u64) {
        if self.reaches(through_micros) {
            self.release_through(through_micros);
        }
        let held = self.held_word();
        (self.sent_behind(&held), self.estimated_behind(&held))
    }

    /// The first step of a read: the held word, loaded with `SeqCst`. A read hands the value to
    /// the loads of the row's other two words, so it loads them behind this one.
    ///
    /// # Invariants
    /// - A record raises the other two behind the held word; a release and a settle lower them
    ///   ahead of its `Release` subtraction, so they never count a dispatch it does not.
    /// - Against that `Release`, a read finds the other two as they stood at the subtraction or
    ///   later: it never adds the price of a dispatch the held word has let go, on any target.
    /// - Across a release or a settle, a read may miss the price of each dispatch its held word
    ///   counts that goes between its loads, and reads it at no tokens.
    /// - Across a record, a read may see the dispatch in flight in one word and not the other.
    /// - The load stands in one order with a record's add ([`Self::record`]): an admission's load
    ///   limits rest on that.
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

    /// Effective virtual prefill completion instant (max of committed dispatch window and
    /// active provisional issue reservations), on the engine's microsecond clock (0 if none).
    #[inline(always)]
    pub(crate) fn prefill_done_micros(&self) -> u64 {
        self.prefill_done
            .load(Ordering::Relaxed)
            .max(self.provisional_prefill.load(Ordering::Relaxed))
    }

    /// Update the max provisional prefill deadline across issued controller leases on this rank.
    #[cfg(any(feature = "controller", test))]
    #[inline(always)]
    pub(crate) fn set_provisional_prefill(&self, until: u64) {
        self.provisional_prefill.store(until, Ordering::Relaxed);
    }

    /// Advance the live `prefill_done` word on cache line 0 using relaxed checks
    /// ahead of `fetch_max` so non-raising dispatches avoid RMW instructions.
    #[inline(always)]
    fn advance_prefill_done(&self, at_micros: u64, raw_duration_micros: u64, ttl_micros: u64) {
        if at_micros == 0 || raw_duration_micros == 0 {
            return;
        }
        let effective_dur = raw_duration_micros
            .min(MAX_PREFILL_WINDOW_MICROS)
            .min(ttl_micros);
        if effective_dur == 0 {
            return;
        }
        let until = at_micros.saturating_add(effective_dur);
        if self.prefill_done.load(Ordering::Relaxed) < until {
            self.prefill_done.fetch_max(until, Ordering::Relaxed);
        }
    }

    /// Clone the cold retained prefill frontier from `last_lane`. Lock order:
    /// always acquired after lane locks and `self.folds` (never before).
    fn read_retained_prefills(&self) -> PrefillFrontier {
        if !self.has_retained.load(Ordering::Acquire) {
            return PrefillFrontier::default();
        }
        self.last_lane.retained_prefills.lock().to_frontier()
    }

    /// Prune expired retained windows (when `prune_through` is `Some`) and
    /// merge `extra` into `last_lane.retained_prefills`.
    #[cold]
    #[inline(never)]
    fn merge_retained_prefills(&self, extra: &PrefillFrontier, prune_through: Option<u64>) {
        if extra.is_empty()
            && (prune_through.is_none() || !self.has_retained.load(Ordering::Acquire))
        {
            return;
        }
        let mut guard = self.last_lane.retained_prefills.lock();
        if let Some(through) = prune_through {
            guard.prune_expired(through);
        }
        if !extra.is_empty() {
            guard.merge_sorted(extra.slice());
        }
        let non_empty = !guard.is_empty();
        if self.has_retained.load(Ordering::Relaxed) != non_empty {
            self.has_retained.store(non_empty, Ordering::Release);
        }
    }

    /// Record a single retained `(start, raw_dur)` pair.
    #[inline(never)]
    fn retain_prefill(&self, start: u64, raw_dur: u32) {
        let mut guard = self.last_lane.retained_prefills.lock();
        guard.record_one(start, raw_dur);
        if !self.has_retained.load(Ordering::Relaxed) {
            self.has_retained.store(true, Ordering::Release);
        }
    }

    /// Restore committed prefill state during a spec-reload copy from `held`,
    /// evaluating `start + min(raw_dur, dst_ttl_micros)` independently per
    /// `(start, raw_dur)` pair so a reload never mixes an earlier send's raw
    /// completion with a later send's start instant. When `merge_retained` is
    /// true (for secondary standing rows whose lanes were not copied into this
    /// row), also records those pairs in this row's retained frontier for later
    /// reloads.
    fn restore_prefill_from(&self, held: &HeldSends, dst_ttl_micros: u64, merge_retained: bool) {
        let mut max_until = 0u64;
        let mut extra = if merge_retained {
            held.3.clone()
        } else {
            PrefillFrontier::default()
        };
        let mut advance = |start: u64, raw_dur: u32| {
            if start == 0 || raw_dur == 0 {
                return;
            }
            let effective_dur = u64::from(raw_dur).min(dst_ttl_micros);
            if effective_dur != 0 {
                max_until = max_until.max(start.saturating_add(effective_dur));
            }
        };
        for &(start, raw_dur) in held.3.slice() {
            advance(start, raw_dur);
        }
        for lane in &held.1 {
            let mut lane_extra = PrefillFrontier::default();
            for dispatch in lane {
                if dispatch.prefill_raw_dur != 0 {
                    advance(dispatch.at_micros, dispatch.prefill_raw_dur);
                    if merge_retained {
                        lane_extra.record(dispatch.at_micros, dispatch.prefill_raw_dur);
                    }
                }
            }
            if merge_retained && !lane_extra.is_empty() {
                extra.merge_frontier(lane_extra);
            }
        }
        if merge_retained && !extra.is_empty() {
            self.merge_retained_prefills(&extra, None);
        }
        if max_until != 0 && self.prefill_done.load(Ordering::Relaxed) < max_until {
            self.prefill_done.fetch_max(max_until, Ordering::Relaxed);
        }
    }

    /// Extend the rank's committed active prefill window starting at `at_micros`
    /// with raw duration `raw_duration_micros` (capped at [`MAX_PREFILL_WINDOW_MICROS`]),
    /// retaining the exact `(at_micros, raw_dur)` pair for reload copies.
    #[cfg(test)]
    #[inline]
    pub(crate) fn book_prefill(&self, at_micros: u64, raw_duration_micros: u64, ttl_micros: u64) {
        if at_micros == 0 || raw_duration_micros == 0 {
            return;
        }
        let raw_dur = raw_duration_micros.min(MAX_PREFILL_WINDOW_MICROS) as u32;
        self.retain_prefill(at_micros, raw_dur);
        self.advance_prefill_done(at_micros, raw_duration_micros, ttl_micros);
    }

    /// The estimates of the held dispatches that stated no size, as their
    /// word stands behind the held word's load ([`Self::estimated_held`]).
    #[inline(always)]
    fn estimated_behind(&self, _held: &HeldWord) -> u64 {
        self.estimated_held.load(Ordering::Relaxed)
    }

    /// Calls `each` with the instant and the stated tokens of every dispatch the lanes hold once
    /// those made at or before `through_micros` are released: what [`Self::counts_through`]
    /// counts, but for folded ones ([`Folds`]), which keep no instant or size. Lane by lane,
    /// oldest first within a lane.
    ///
    /// The release and the calls run under one hold of every lane's lock: a dispatch recorded
    /// meanwhile lands behind the read. The row's oldest instant, read under that hold, is never
    /// above a lane's front, so where it is past `through_micros` no lane holds a dispatch the
    /// release would take, and the read only settles what waits past the bound.
    pub(crate) fn each_through(&self, through_micros: u64, mut each: impl FnMut(u64, u32)) {
        let mut held_lanes = self.lock_lanes();
        if self.reaches(through_micros) {
            self.release_held(&mut held_lanes, through_micros);
        } else {
            self.settle_under(&mut held_lanes);
        }
        for entry in held_lanes.iter().flat_map(|dispatches| &dispatches.0) {
            each(entry.at_micros, entry.size.tokens());
        }
    }

    /// What the row holds: its folds and each lane's dispatches, oldest first, read under one
    /// hold of every lane's lock behind a settle. The settle runs whatever the held word counts,
    /// so the lanes hold the bound's dispatches at most: that word's [`REQUEST_BITS`]-wide count
    /// can wrap and read as a row with no work for its folds ([`Self::folds_idle`]).
    fn held_sends(&self) -> HeldSends {
        self.read_held(|held| held)
    }

    /// [`Self::held_sends`], handed to `then` under the same hold of
    /// every lane's lock: what a copy lays and marks in one step
    /// (`Self::copy_marked`). What the far bound let go is read
    /// beside the ended sends ([`Self::gone`]): a start of the copy's
    /// sums lays it out of them as a start of this row's does.
    fn read_held<R>(&self, then: impl FnOnce(HeldSends) -> R) -> R {
        let mut held_lanes = self.lock_lanes();
        let mut folds = self.folds.lock();
        self.settle_held(&mut held_lanes, &mut folds);
        let lanes = std::array::from_fn(|at| held_lanes[at].0.iter().copied().collect());
        let retained = self.read_retained_prefills();
        let words = |of: &Ended| {
            let sends = [0, 1].map(|at| of.sends[at].load(Ordering::SeqCst));
            (sends, of.since.load(Ordering::SeqCst))
        };
        then((
            *folds,
            lanes,
            [words(self.ended()), words(self.gone())],
            retained,
        ))
    }

    /// The row's mark, in the third lane's spare room: the generation of the newest engine whose
    /// count took a told copy of the row ([`Self::copy_marked`]), zero for none. Stored under
    /// every lane's lock as the row is read; a send reads it under its lane's lock and an end
    /// under the first lane's, where the tally's mark is set, so each is in the copy or finds
    /// the mark, never both.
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
    fn copy_marked(&self, generation: u64, dst_ttl_micros: u64, copy: &Self) {
        self.read_held(|held| {
            copy.hold(&held);
            copy.restore_prefill_from(&held, dst_ttl_micros, false);
            self.copied().store(generation, Ordering::Relaxed);
        });
    }

    /// Holds from here on what another row held, as one read found it
    /// ([`Self::held_sends`]), on a row that holds nothing yet: its
    /// folds, then the dispatches of each of its lanes, and its ended
    /// sends beside them.
    fn hold(&self, (folds, lanes, ended, retained): &HeldSends) {
        self.hold_folds(*folds);
        if !retained.is_empty() {
            self.merge_retained_prefills(retained, None);
        }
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

    /// What the far bound let go that a release through `through_micros` falls short of: what a
    /// start lays out of the ended sends again ([`Self::start_ended`]), since that release states
    /// none of those sends for sure. One it does state, or that ended ahead of the start, counts
    /// on until a release reaches the newest of them, which clears the words: the row reads
    /// high, never low.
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

    /// Holds from here on the ended sends another row held, then what its far bound let go
    /// ([`Self::gone`]), on a row no thread shares yet. A copy lays them beside the sends it read
    /// under the same locks ([`Credits::copy_fullest_under`]), so its sends less its ended ones are the
    /// sends in flight that row held.
    fn hold_ended(&self, held: [EndedSends; 2]) {
        for (room, (sends, since)) in [self.ended(), self.gone()].into_iter().zip(held) {
            for (word, sends) in room.sends.iter().zip(sends) {
                word.store(sends, Ordering::SeqCst);
            }
            room.since.store(since, Ordering::SeqCst);
        }
    }

    /// Reads every send the row holds as ended, for a row whose sends took no end until now
    /// ([`Credits::end_held`]): a load limit then reads the row's sends from here on. Under
    /// every lane's lock, so the sums are the sends held and no more. The sends a release through
    /// the row's instant lets go leave first, having no part ([`Ended`]); where that instant is a
    /// membership note, they were made ahead of the change, and no reader counts them more.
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

    /// The instant the note of this row's worker takes where a membership change drops the row
    /// ([`Credits::forget`]): the newest dispatch held, or the ended sends' instant where later.
    /// Every send the row holds, and each one a release let go, was issued at or ahead of it, so
    /// the end of none takes anything of a row to come.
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

    /// One send of the row ended: `tokens`, of a lease issued at `sent_micros`. Its part joins the
    /// row's ended sends where `takes` (the count's cutoff) says so and the lease was issued after
    /// their instant; one issued at or ahead of it went with a report that states it, or was
    /// decided ahead of its worker's last membership change. Hands back the row's mark
    /// ([`Self::copied`]) where `marked`, the tally's mark, is set; zero where not.
    ///
    /// # Invariants
    /// - The end reads the instant, `takes` and the mark and adds its part under the first lane's
    ///   lock, which a load limit's read holds too ([`Self::flying_through`]).
    /// - A release starts the sums under every lane's lock ([`Self::start_ended`]): the end finds
    ///   the instant it stored, or the start clears the end's part: none taken twice or left under.
    /// - A count that moves its cutoff reads each row's sends as ended under that row's locks,
    ///   behind the cutoff's store ([`Self::end_held`]): the end finds it, or that read counts it.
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
    /// ([`Self::record_told_with_prefill`]) and may cross it. So the ended sends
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

    /// Starts the row's ended sends anew behind `through_micros`, the instant a release runs
    /// through ([`Self::release_held`]), ahead of its own steps: the release lets go the sends
    /// made at or before it, their ends with them, and its settle takes nothing out of the new
    /// sums for them ([`Self::settle_held`]).
    ///
    /// # Invariants
    /// - Under every lane's lock: no end and no load limit's read crosses a start, and two starts
    ///   never cross.
    /// - The sums are cleared whole, but for what the far bound let go that this release falls
    ///   short of ([`Self::gone_behind`]).
    /// - An end told ahead of the start, of a send the release leaves in the row, is cleared too:
    ///   that send reads as one in flight until a later release lets it go.
    #[cold]
    #[inline(never)]
    fn start_ended(&self, through_micros: u64) {
        let ended = self.ended();
        ended.since.store(through_micros, Ordering::SeqCst);
        let (requests, tokens) = self.gone_behind(through_micros);
        ended.sends[0].store(-requests, Ordering::SeqCst);
        ended.sends[1].store(-tokens, Ordering::SeqCst);
    }

    /// Holds from here on the dispatches lane `at` of another row held, in the same lane here and
    /// behind the folds ([`Credits::copy_fullest_under`]), so two of one instant fold as in that row.
    /// The three words and the oldest instant take them as records do. A settled read's
    /// ([`Self::held_sends`]): a lane's share of the bound at most, which the `u16` count holds.
    fn hold_lane(&self, at: usize, sends: &[LaneDispatch]) {
        let Some(first) = sends.first() else {
            return;
        };
        let oldest_micros = first.at_micros;
        let mut dispatches = self.lane_dispatches(at).lock();
        let (mut held, mut unsized_sends, mut estimates) = (0, 0, 0);
        for &entry in sends {
            dispatches.hold(entry.at_micros, entry.size, entry.prefill_raw_dur);
            held += Self::weight(entry.size.tokens());
            unsized_sends += u16::from(entry.size.is_unsized());
            estimates += u64::from(entry.size.estimate());
        }
        self.held.fetch_add(held, Ordering::Relaxed);
        self.unsized_held
            .fetch_add(unsized_sends, Ordering::Relaxed);
        self.estimated_held.fetch_add(estimates, Ordering::Relaxed);
        self.oldest_micros
            .fetch_min(oldest_micros, Ordering::AcqRel);
    }

    /// Holds from here on the folds another row held, on a row that holds nothing yet, ahead of
    /// its lanes' dispatches ([`Credits::copy_fullest_under`]). The three words take what the folds
    /// hold, as records raise them; the oldest instant takes [`Folds::oldest`], so an unsealed
    /// first fold calls for a read, as the one copied did.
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

    /// [`Self::release_through`] under every lane's lock its caller holds: the release itself
    /// and the row's oldest instant. A row that holds a fold or a dispatch past its bound releases
    /// its folds first ([`Self::release_folds`]); any other leaves the folds' lock alone.
    #[inline(always)]
    fn release_held(
        &self,
        held_lanes: &mut [MutexGuard<'_, Dispatches>; DISPATCH_LANES],
        sampled_at_micros: u64,
    ) {
        // A release through a newer instant starts the row's ended sends anew, ahead of its own
        // steps ([`Self::start_ended`]).
        if sampled_at_micros > self.ended().since.load(Ordering::Relaxed) {
            self.start_ended(sampled_at_micros);
        }
        let folds_oldest = if self.folds_idle() {
            u64::MAX
        } else {
            self.release_folds(held_lanes, sampled_at_micros)
        };
        // The count of no stated size stands still under every lane's lock. At zero each held
        // dispatch stated its size, unless the count wrapped, which needs the held word's count
        // to overflow first: it is as wide and counts no dispatch that word does not.
        let mut retained = PrefillFrontier::default();
        if self.unsized_held.load(Ordering::Relaxed) != 0 {
            self.release_marked(held_lanes, sampled_at_micros, &mut retained);
        } else {
            for dispatches in held_lanes.iter_mut() {
                let mut lane_retained = PrefillFrontier::default();
                while let Some(entry) = dispatches.let_go(sampled_at_micros) {
                    if entry.prefill_raw_dur != 0
                        && prefill_end((entry.at_micros, entry.prefill_raw_dur)) > sampled_at_micros
                    {
                        lane_retained.record(entry.at_micros, entry.prefill_raw_dur);
                    }
                    self.take_out(Self::unpriced_stated(entry.size));
                }
                if !lane_retained.is_empty() {
                    retained.merge_frontier(lane_retained);
                }
            }
        }
        if !retained.is_empty() || self.has_retained.load(Ordering::Acquire) {
            self.merge_retained_prefills(&retained, Some(sampled_at_micros));
        }
        let fronts = held_lanes.iter().filter_map(|lane| lane.oldest());
        let oldest = fronts.min().unwrap_or(u64::MAX);
        self.oldest_micros
            .store(oldest.min(folds_oldest), Ordering::Release);
    }

    /// The folds' part of a release, under every lane's lock, behind a settle; hands back what
    /// the row's oldest instant takes of them ([`Folds::oldest`]). A first fold the sample
    /// reaches goes whole and the second stands first, going too where reached. A first fold the
    /// release falls short of is sealed, but by a release through instant zero, a read of no
    /// sample, which leaves the read called for ([`READ_CALLED_FOR`]).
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

    /// Takes a fold out of the row's three words, one a release reaches or what a settle lets
    /// go: its price first and the held word behind, as a released dispatch leaves them
    /// ([`Self::unprice`], [`Self::take_out`]).
    ///
    /// # Invariants
    /// - Exact while the fold counts every dispatch it holds: fewer than 2^32 ([`Fold::sends`]).
    /// - The held word is one sum modulo 2^64, a count past [`REQUEST_BITS`] carrying into the
    ///   token-work, so the fold's count is added to its shifted tokens, wrapping as the word does.
    /// - The count of no stated size wraps in the fold as in the row ([`Fold::take`]): a fold whose
    ///   count wrapped to none still takes its estimates out.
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
        retained: &mut PrefillFrontier,
    ) {
        for dispatches in held_lanes.iter_mut() {
            let mut lane_retained = PrefillFrontier::default();
            while let Some(entry) = dispatches.let_go(sampled_at_micros) {
                if entry.prefill_raw_dur != 0
                    && prefill_end((entry.at_micros, entry.prefill_raw_dur)) > sampled_at_micros
                {
                    lane_retained.record(entry.at_micros, entry.prefill_raw_dur);
                }
                let gone = self.unprice(entry.size);
                self.take_out(gone);
            }
            if !lane_retained.is_empty() {
                retained.merge_frontier(lane_retained);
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
/// the dispatches of each of its lanes, oldest first, its ended sends
/// beside what its far bound let go, and its retained prefill frontier.
type HeldSends = (
    Folds,
    [Vec<LaneDispatch>; DISPATCH_LANES],
    [EndedSends; 2],
    PrefillFrontier,
);

/// A row's ended sends as one read finds them: their requests and their
/// tokens, and the instant they count behind.
type EndedSends = ([i64; 2], u64);

/// A candidate row's identity in the tally: the worker and the DP rank. A row is one worker or
/// one rank of a data-parallel worker, and a rank's report and credit are its own, so two ranks
/// of one worker never share an entry.
type RankKey = (WorkerId, u16);

#[cfg(test)]
#[path = "../../tests/unit/tracking/rank_credit/tests.rs"]
pub(crate) mod tests;
