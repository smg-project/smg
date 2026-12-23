//! Placement reads all load limits; only limits that read sends can hold a queue.

use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::{hash_map::Entry, BTreeMap, BTreeSet},
    fmt, hint,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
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
    load::state::{LoadCursor, LoadSnapshot},
    runtime::{LoadObserverGuard, WorkerLoadObserver, WorkerRuntime},
};

use super::{
    contained,
    limits::{self, Limit, SLACK},
    release, release_all, slot, Engine, ADMISSIONS, PHASES, PUTS_OUT,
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
        ReportSignals,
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
pub(crate) mod sizing;
mod table;
mod worker;

pub(crate) use bands::{BandEntries, BandTerms, Hold};
pub(crate) use booked::{FirstPass, DECODES, ENCODERS, FIRST};
use sizing::Sizing;
pub(crate) use worker::WorkerVerdicts;

/// Highest level (full mark). Queues with `limit_percent < 100` use their own bit in [`crossed_for`].
const CROSSED: u64 = 1;
/// Held bands seeing this bit must enter the queue without passing any waiting ticket.
const WAITS: u64 = 1 << BandEntries::LEVELS;
/// A lowered `limit_percent` or eviction right keeps this bit set so bands are checked even when open.
const BANDED: u64 = WAITS << 1;
const BEFORE_COUNT: u64 = BANDED << 1;
/// Each publication advances the high bits, even a close over an already closed level.
const REVISION: u64 = BEFORE_COUNT << 1;

const fn crossed_for(level: usize) -> u64 {
    CROSSED << level
}

const UNLISTED: u32 = 1 << 31;

const fn over_bit(rule: usize, level: usize) -> u64 {
    1 << (rule * BandEntries::LEVELS + level)
}

const OVER: u64 = {
    let (mut bits, mut rule) = (0, 0);
    while rule < put_out::RULES {
        bits |= over_bit(rule, 0);
        rule += 1;
    }
    bits
};

const fn uncounted_bit(rule: usize) -> u64 {
    1 << (put_out::RULES * BandEntries::LEVELS + rule)
}

const NOT_READY: u64 = uncounted_bit(put_out::RULES);
const UNCOUNTED: u64 =
    NOT_READY | (((1 << put_out::RULES) - 1) << (put_out::RULES * BandEntries::LEVELS));
/// The engine holds no load record of the worker: the overload veto leaves
/// out the load limits that read one ([`LoadLimits::report_rules`]).
const UNREPORTED: u64 = uncounted_bit(put_out::RULES + 1);
const OVER_MASK: u64 = (1 << (put_out::RULES * BandEntries::LEVELS)) - 1;
const RETIRED: u64 = 1 << 63;

const _: () = assert!(put_out::RULES * (BandEntries::LEVELS + 1) + 1 < 63);

const fn has_room(word: u64, level: usize) -> bool {
    word & (UNCOUNTED | OVER << level) == 0
}

static MADE: AtomicU64 = AtomicU64::new(0);

/// Contract order. All other bands share a final cell.
const BANDS: [i32; 4] = [200, 100, 0, -100];

pub(crate) const POOLS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Part {
    pub(crate) tokens: u32,
    pub(crate) uncached: u32,
    pub(crate) output: u32,
}

impl Part {
    pub(crate) const fn of(facts: &RequestFacts<'_>) -> Self {
        Self {
            tokens: facts.prompt_size(),
            uncached: 0,
            output: facts.max_output_tokens,
        }
    }
}

/// Picks and sends add before reading the restate. Restates publish before reading the tally.
/// Sequential consistency ensures at least one side sees the other's write.
#[derive(Debug, Default)]
struct Tally {
    requests: AtomicI64,
    tokens: AtomicI64,
    left: AtomicI64,
}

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
    let (mut shared, mut rest) = (100, percent);
    while rest != 0 {
        (shared, rest) = (rest, shared % rest);
    }
    value / f64::from(100 / shared) * f64::from(percent / shared)
}

/// All ceiling, level and mark tests treat a relative gap within `2^-40` as equality.
const UNDER_SLACK: f64 = 2.0 - SLACK;

pub(crate) fn fits(total: f64, bound: f64, beside: f64) -> bool {
    total <= bound * SLACK + beside
}

pub(crate) fn reaches(used: f64, bound: f64, beside: f64) -> bool {
    used >= bound * UNDER_SLACK + beside
}

pub(crate) fn under(used: f64, bound: f64, beside: f64) -> bool {
    used < bound * UNDER_SLACK + beside
}

#[derive(Clone, Debug)]
pub(crate) enum OwnLimit {
    Signal(SignalColumn),
    RunningWindow,
}

/// Current `LoadSample` row and the running window admission holds it to.
#[derive(Clone, Copy, Debug)]
struct StatedReport {
    row: LoadRow,
    running_window: Option<u32>,
}

/// The snapshot's `LoadSample::running_window` takes precedence over registration labels.
#[inline(never)]
fn running_window(worker: &dyn Worker, report: Option<&(StatedReport, u64)>) -> Option<u32> {
    report
        .and_then(|(stated, _)| stated.running_window)
        .or_else(|| worker.metadata().running_window.map(u32::from))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RequestTerms {
    pub(crate) prompt: f64,
    pub(crate) output: f64,
}

impl RequestTerms {
    #[inline(always)]
    pub(crate) fn load_of(self, prompt: u32, output: u32) -> f64 {
        f64::from(prompt) * self.prompt + f64::from(output) * self.output
    }
}

#[derive(Debug)]
pub(crate) struct LoadLimitRule {
    pub(crate) role: &'static str,
    pub(crate) index: usize,
    pub(crate) pool: usize,
    pub(crate) terms: Coefficients,
    pub(crate) loads: bool,
    pub(crate) bound: f64,
    pub(crate) rest: u8,
    pub(crate) reopen: u8,
    pub(crate) sent: Option<Arc<DispatchCredit>>,
    pub(crate) untold: Option<Arc<DispatchCredit>>,
    pub(crate) uncached: f64,
    pub(crate) left: Option<Arc<DispatchCredit>>,
    pub(crate) signals: Box<[SignalTerm]>,
    pub(crate) capacity: Option<OwnLimit>,
    pub(crate) request_terms: RequestTerms,
}

impl LoadLimitRule {
    const ENCODERS: usize = 2;

    pub(crate) fn pool_of(side: &str) -> usize {
        match side {
            "decode" => 1,
            "encode" => Self::ENCODERS,
            _ => 0,
        }
    }

    /// Returns use, ceiling and the host's sends in that use for share accounting. Supply the
    /// worker's rank range and signal row. Only a running-window limit reads `window`.
    /// `None` means a required field or fresh signal is missing or signal capacity is nonpositive.
    /// Under a running-window limit, a worker with no running window counts with no ceiling.
    ///
    /// # Invariants
    /// - Load inputs are nonnegative. Where ends are tracked, subtract ended sends per rank at
    ///   the size credited, including remainders, down to zero.
    /// - A report release resets ends once the sample reaches the oldest send plus the delay.
    ///   Retained sends can count again past their ends until a later release or membership change.
    /// - A sample between lease issue and dispatch can prevent the end from deducting the send.
    ///   It can count until a later report or membership change.
    /// - With ends tracked, sends lost at the row's far bound stay on the host's side until end.
    ///   A partial release can count even ended ones until it reaches the newest lost send.
    /// - Without a report, sends dropped by expiry or by a far bound without end tracking leave
    ///   both sides of share accounting at the next restate.
    fn part(
        &self,
        id: WorkerId,
        ranks: (u16, u16),
        (window, report): (Option<u32>, Option<&(StatedReport, u64)>),
        cells: &[SignalCell],
        now_micros: u64,
        stated_out: &Stated,
    ) -> Option<(f64, f64, f64)> {
        let mut used = 0.0;
        if self.loads {
            let (stated, _) = report?;
            used = self.terms.report_sum(&stated.row)?;
        }
        let reported = used;
        let mut sends = 0.0;
        let mut units = [0_i128; 3];
        let own = self.uncached != 0.0;
        let counts = [
            (&self.sent, true, false),
            (&self.left, false, true),
            (&self.untold, true, own),
        ];
        // A starting record, which no engine stated, ends no send.
        let stated = report.filter(|(stated, _)| stated.row.source != SignalSource::None);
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
                load: stated.map(|(stated, _)| stated.row),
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
            self.by_own((used, reported), cells, now_micros, window)?
        } else {
            (used, self.bound, reported)
        };
        stated_out.reported.store(reported.to_bits(), SeqCst);
        if let Some(before_end) = stated_out.before_end.as_deref() {
            before_end.state(reported, units);
        }
        Some((used, bound, sends))
    }

    fn by_own(
        &self,
        (mut used, mut reported): (f64, f64),
        cells: &[SignalCell],
        now_micros: u64,
        window: Option<u32>,
    ) -> Option<(f64, f64, f64)> {
        let facts = RequestFacts {
            now_micros,
            ..RequestFacts::default()
        };
        for (signal, coefficient) in &*self.signals {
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
                return Some((used, window.map_or(f64::INFINITY, bound), reported));
            }
        };
        let bound = percent_of(capacity.clamp(LOAD_LIMIT_MIN, LOAD_LIMIT_MAX), self.rest);
        (capacity > 0.0).then_some((used, bound, reported))
    }

    fn inputs_missing(
        &self,
        report: Option<&(LoadRow, u64)>,
        cells: &[SignalCell],
        now_micros: u64,
    ) -> bool {
        if self.loads
            && report
                .and_then(|(row, _)| self.terms.report_sum(row))
                .is_none()
        {
            return true;
        }
        let facts = RequestFacts {
            now_micros,
            ..RequestFacts::default()
        };
        let value = |s: &SignalColumn| s.among(cells, s.oldest(&facts));
        self.signals.iter().any(|(s, _)| value(s).is_none())
            || matches!(
                &self.capacity,
                Some(OwnLimit::Signal(s)) if value(s).is_none_or(|c| c <= 0.0)
            )
    }

    fn reads_report(&self) -> bool {
        let by_signal = matches!(self.capacity, Some(OwnLimit::Signal(_)));
        self.loads || !self.signals.is_empty() || by_signal
    }

    /// Restates and sends must use the same marks.
    fn marks(&self, entries: &BandEntries, level: usize, cap: f64) -> (f64, f64) {
        if cap.is_infinite() {
            return (cap, cap);
        }
        let over = entries.ceiling_of(level, cap);
        (over, percent_of(over, self.reopen))
    }

    pub(crate) fn reads_sends(&self) -> bool {
        self.terms.sent_requests != 0.0
            || self.terms.sent_tokens != 0.0
            || self.terms.in_flight != 0.0
            || self.uncached != 0.0
    }

    #[inline(always)]
    pub(crate) fn reads_request(&self) -> bool {
        self.request_terms.prompt != 0.0 || self.request_terms.output != 0.0
    }

    #[inline(always)]
    fn room_for(&self, level: usize, stated: &Stated, asked: (u32, u32)) -> bool {
        self.request_terms.load_of(asked.0, asked.1) < stated.room(level)
    }

    #[inline(always)]
    fn added(&self, (requests, tokens, left): (i64, i64, i64)) -> f64 {
        self.weighed_units([requests as f64, tokens as f64, left as f64, requests as f64])
    }

    #[inline(always)]
    fn added_on(&self, load: &WorkerLoad) -> f64 {
        self.added_live(load, ReadMode::Admit)
    }

    fn added_for_usage(&self, load: &WorkerLoad, state: &AtomicU8) -> f64 {
        self.added_live(load, ReadMode::Usage(state))
    }

    #[inline(always)]
    fn added_live(&self, load: &WorkerLoad, mode: ReadMode<'_>) -> f64 {
        let (requests, tokens, left) = load.on.read();
        let in_flight = if self.terms.in_flight == 0.0 {
            0.0
        } else {
            live_count(load.read_in_flight(mode))
        };
        self.weighed_units([requests as f64, tokens as f64, left as f64, in_flight])
    }

    fn live_units(&self, load: &WorkerLoad, turn: u32, sends: f64) -> Option<[f64; 3]> {
        if turn & 1 != 0 || (self.sent.is_none() && self.left.is_none() && self.untold.is_none()) {
            return None;
        }
        let (sent, on) = (load.sent.read(), load.on.read());
        if sends == 0.0 && sent == (0, 0, 0) {
            return None;
        }
        let at = self.loads.then(|| load.report_at.load(SeqCst));
        let read = |c: &Option<Arc<DispatchCredit>>| match c {
            None => Some((0.0, 0.0, false)),
            Some(c) => c.takes_ends().then(|| c.flying_live(load.worker, at))?,
        };
        let (s, l, u) = (read(&self.sent)?, read(&self.left)?, read(&self.untold)?);
        if (!(s.2 || l.2 || u.2) && sent != (0, 0, 0)) || load.restating.load(SeqCst) != turn {
            return None;
        }
        let rem = l.1 + if self.uncached == 0.0 { 0.0 } else { u.1 };
        Some([
            s.0 + u.0 + (on.0 - sent.0).max(0) as f64,
            s.1 + u.1 + (on.1 - sent.1).max(0) as f64,
            rem + (on.2 - sent.2).max(0) as f64,
        ])
    }

    fn live(
        &self,
        load: &WorkerLoad,
        turn: u32,
        held: (f64, f64),
        stated: &Stated,
    ) -> ((f64, f64), f64) {
        self.live_with(load, turn, held, stated, None)
    }

    fn live_with(
        &self,
        load: &WorkerLoad,
        turn: u32,
        held: (f64, f64),
        stated: &Stated,
        deferred: Option<&mut worker::DeferredPanics>,
    ) -> ((f64, f64), f64) {
        let Some([r, t, l]) = self.live_units(load, turn, held.1) else {
            let added = match deferred {
                Some(deferred) => self.added_live(load, ReadMode::AdmitDeferred(deferred)),
                None => self.added_on(load),
            };
            return (held, added);
        };
        let in_f = if self.terms.in_flight == 0.0 {
            0.0
        } else {
            let mode = deferred.map_or(ReadMode::Admit, ReadMode::AdmitDeferred);
            live_count(load.read_in_flight(mode))
        };
        let added = self.weighed_units([r, t, l, in_f]);
        ((stated.reported(), 0.0), added)
    }

    /// Eviction lookahead weighs in-flight requests separately from sent requests.
    #[inline(always)]
    pub(super) fn weighed_units(&self, [requests, tokens, left, in_flight]: [f64; 4]) -> f64 {
        requests * self.terms.sent_requests
            + tokens * self.terms.sent_tokens
            + left * self.uncached
            + in_flight * self.terms.in_flight
    }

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

#[derive(Debug, Default)]
struct PoolRoom {
    /// Workers with room per level. Signed because a mark may land before the preceding
    /// clear, briefly giving -1 instead of wrapping to a large positive count.
    free: [AtomicI32; BandEntries::LEVELS],
    /// A waiting ticket reserves room from its turn until pick or cancellation. Arrivals
    /// reserve none. Room requires more free workers at the band's level than turns out.
    turns_out: AtomicU32,
    /// Only sized ticket orders consult the members; `Since::gone` or `Member::drop` unregisters.
    sizing: Option<Box<Sizing>>,
}

#[derive(Debug)]
struct Stated {
    load: AtomicU64,
    sends: AtomicU64,
    reported: AtomicU64,
    /// Highest mark. Infinity prevents sends crossing a mark while the worker is uncounted.
    cap: AtomicU64,
    room: Option<Box<[AtomicU64]>>,
    before_end: Option<Box<put_out::Restated>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Judged {
    Passed,
    WouldHold,
    Held,
    Full,
    Closed,
    /// Keep last to preserve the earlier counter indices.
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

/// Exactly one end per ticket, in counter order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TicketEnd {
    Turn,
    Waited,
    Closed,
    Client,
    Abandoned,
    Aged,
}

pub(crate) const ENDS: usize = 6;

/// Inclusive upper bounds in microseconds, followed by an overflow bucket.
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

#[derive(Debug, Default)]
struct Counts {
    judged: [[AtomicU64; RESULTS.len()]; BANDS.len() + 1],
    ended: [[AtomicU64; ENDS]; BANDS.len() + 1],
    waits: [AtomicU64; WAIT_BOUNDS_MICROS.len() + 1],
    waited_micros: AtomicU64,
    put_out: [[AtomicU64; BANDS.len() + 1]; BANDS.len() + 1],
}

impl Counts {
    fn put_out(&self, priority: i32, by: i32) {
        self.put_out[Self::band(priority)][Self::band(by)].fetch_add(1, Relaxed);
    }

    fn band(priority: i32) -> usize {
        let band = BANDS.iter().position(|&band| band == priority);
        band.unwrap_or(BANDS.len())
    }

    fn count(&self, priority: i32, judged: Judged) {
        let cell = &self.judged[Self::band(priority)][judged as usize];
        cell.fetch_add(1, Relaxed);
    }

    fn ended(&self, priority: i32, end: TicketEnd, waited: Duration) {
        self.ended[Self::band(priority)][end as usize].fetch_add(1, Relaxed);
        let micros = u64::try_from(waited.as_micros()).unwrap_or(u64::MAX);
        let bucket = WAIT_BOUNDS_MICROS.iter().position(|&bound| micros <= bound);
        self.waits[bucket.unwrap_or(WAIT_BOUNDS_MICROS.len())].fetch_add(1, Relaxed);
        self.waited_micros.fetch_add(micros, Relaxed);
    }
}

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

#[derive(Debug)]
pub(crate) struct LoadLimits {
    latch: AtomicU64,
    /// Zero is free, a room number reserves it for a turn, and u64::MAX says a request took it.
    first: FirstPass,
    bands: (i32, i32),
    rules: Arc<[LoadLimitRule]>,
    pools: [PoolRoom; POOLS],
    filtered_pools: u8,
    local_pools: u8,
    queue_pools: u8,
    request_pools: u8,
    queue_rules: u64,
    report_rules: u64,
    counted: Box<[AtomicU32]>,
    owes: Arc<(AtomicBool, AtomicI32)>,
    takes_ends: bool,
    sized_ends: bool,
    /// Pool state: 0 before first use, 1 listed empty, 2 staffed; [`UNLISTED`] bit when dropped.
    members: [AtomicU32; POOLS],
    floor: u32,
    hold: Hold,
    /// Float bits of a fixed share or, for [`Hold::FOLLOWS`], the last host count (zero until
    /// the first count). See [`Self::sides`].
    share: AtomicU64,
    /// The admission's name in its document: a ticket stays with it.
    name: Box<str>,
    /// Process-unique identifier for the limits a ticket booked on.
    number: u64,
    counts: Arc<Counts>,
    hears_no_report: AtomicBool,
    outs: Option<Box<put_out::List>>,
    listing: Weak<Self>,
    unobservable_in_flight: AtomicU32,
    unbooking: AtomicU32,
    unobservable_stale: AtomicU64,
}

impl LoadLimits {
    pub(crate) const ENCODERS: usize = LoadLimitRule::ENCODERS;

    fn new(
        name: &str,
        bands: (i32, i32),
        rules: &Arc<[LoadLimitRule]>,
        hold: Hold,
        (counts, owes, first): (&Arc<Counts>, &Arc<(AtomicBool, AtomicI32)>, &FirstPass),
        of: (&str, &Weak<Self>),
    ) -> Self {
        let every = hold.entries.every_level();
        let banded = if hold.entries.banded() { BANDED } else { 0 };
        let waiting = if hold.follows() { BEFORE_COUNT } else { 0 };
        let mut pools: [PoolRoom; POOLS] = Default::default();
        let (mut filtered_pools, mut local_pools, mut queue_pools, mut queue_rules) = (0, 0, 0, 0);
        let (mut request_pools, mut report_rules) = (0, 0);
        for (at, rule) in rules.iter().enumerate() {
            let pool = 1 << rule.pool;
            filtered_pools |= pool;
            if rule.reads_request() {
                request_pools |= pool;
            }
            if rule.reads_report() {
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
                let slot = &mut pools[rule.pool].sizing;
                slot.get_or_insert_with(Sizing::new);
            }
        }
        let left = rules.iter().find_map(|rule| rule.left.as_ref());
        let floor = left.map_or(0, |count| count.floor());
        let takes_ends = rules
            .iter()
            .any(|r| r.reads_dispatch_credits() && r.counts_take_ends());
        let sized_ends = takes_ends && pools.iter().any(|p| p.sizing.is_some());
        if sized_ends {
            owes.1.fetch_add(1, SeqCst);
        }
        Self {
            latch: AtomicU64::new(every | banded | waiting),
            first: first.clone(),
            bands,
            rules: Arc::clone(rules),
            pools,
            filtered_pools,
            local_pools,
            queue_pools,
            request_pools,
            queue_rules,
            report_rules,
            counted: rules.iter().map(|_| AtomicU32::new(0)).collect(),
            owes: Arc::clone(owes),
            takes_ends,
            sized_ends,
            members: Default::default(),
            floor,
            hold,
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

    /// On `true`, pair with [`Self::end_unbook_hold`] after the post-unbook refresh.
    pub(crate) fn begin_unbook_hold(&self) -> bool {
        if !self.needs_unobservable_recheck() {
            return false;
        }
        self.unbooking.fetch_add(1, SeqCst);
        self.latched();
        true
    }

    pub(crate) fn end_unbook_hold(&self) {
        if self.end_unbook_hold_quiet() {
            self.owe();
        }
    }

    /// [`Self::end_unbook_hold`] without setting shared `owes`. Returns whether the last hold lifted.
    pub(crate) fn end_unbook_hold_quiet(&self) -> bool {
        if self.unbooking.fetch_sub(1, SeqCst) == 1 {
            self.latched();
            return true;
        }
        false
    }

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

    pub(crate) const fn sized(&self) -> bool {
        self.floor != 0
    }

    pub(crate) fn left(&self, tokens: u32, held: u32) -> u32 {
        left(tokens, held, self.floor)
    }

    pub(crate) const fn scheduled(&self) -> bool {
        self.bands.0 <= self.bands.1
    }

    #[inline(always)]
    pub(crate) const fn reads_request(&self) -> bool {
        self.request_pools != 0
    }

    pub(crate) const fn holds(&self, priority: i32) -> bool {
        self.bands.0 <= priority && priority <= self.bands.1
    }

    pub(crate) fn reads_encoders(&self) -> bool {
        self.filtered_pools & (1 << Self::ENCODERS) != 0
    }

    pub(crate) fn needs_reports_to_hold(&self) -> bool {
        self.local_pools == 0
    }

    pub(crate) fn enforced_queue_pools(&self) -> u8 {
        if self.hears_no_report() && !self.needs_reports_to_hold() {
            self.local_pools
        } else {
            self.queue_pools
        }
    }

    pub(crate) fn hears_no_report(&self) -> bool {
        self.hears_no_report.load(Relaxed)
    }

    fn hear_no_report(&self) {
        self.hears_no_report.store(true, Relaxed);
    }

    fn counts_nothing(&self, rule: &LoadLimitRule) -> bool {
        rule.reads_report() && self.hears_no_report()
    }

    pub(crate) fn count(&self, priority: i32, judged: Judged) {
        self.counts.count(priority, judged);
    }

    pub(crate) fn ended(&self, priority: i32, end: TicketEnd, waited: Duration) {
        self.counts.ended(priority, end, waited);
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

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

    fn closed(&self) -> u64 {
        let mut closed = 0;
        for (pool, room) in self.pools.iter().enumerate() {
            if self.enforced_queue_pools() & (1 << pool) != 0 {
                closed |= self.closed_by_pool(room, true);
            }
        }
        closed
    }

    /// Read `turns_out`, `unbooking_closed`, then `free` in `SeqCst` order; a stale refresh seen
    /// also reports the hold so eviction defers.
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

    /// Call after taking room or starting a turn.
    fn close(&self, pool: usize) {
        if self.closed_by(&self.pools[pool]) != 0 {
            self.latched();
        }
    }

    fn owe(&self) {
        if self.latch.load(SeqCst) & WAITS != 0 {
            self.owes.0.store(true, SeqCst);
        }
    }

    fn limits(&self) -> impl Iterator<Item = (&LoadLimitRule, &AtomicU32)> {
        self.rules.iter().zip(&self.counted)
    }

    fn readings<'a>(
        &'a self,
        load: &'a WorkerLoad,
    ) -> impl Iterator<Item = (&'a LoadLimitRule, &'a Stated)> {
        self.rules.iter().zip(&*load.stated)
    }

    fn sizing(&self, pool: usize) -> Option<&Sizing> {
        self.pools.get(pool).and_then(|room| room.sizing.as_deref())
    }

    fn sized_pool(&self, pool: usize) -> bool {
        self.pools
            .get(pool)
            .is_some_and(|room| room.sizing.is_some())
    }

    fn resized(&self, pool: usize) -> bool {
        if self.sized_pool(pool) && self.latch.load(SeqCst) & WAITS != 0 {
            self.owes.0.store(true, SeqCst);
            return true;
        }
        false
    }

    fn unstated(&self) -> Box<[Stated]> {
        let levels = self.hold.entries.levels();
        let inf = || AtomicU64::new(f64::INFINITY.to_bits());
        let unstated = |rule: &LoadLimitRule| Stated {
            load: AtomicU64::new(0.0_f64.to_bits()),
            sends: AtomicU64::new(0.0_f64.to_bits()),
            reported: AtomicU64::new(0.0_f64.to_bits()),
            cap: inf(),
            room: rule
                .reads_request()
                .then(|| (0..levels).map(|_| inf()).collect()),
            before_end: (self.outs.is_some() && rule.reads_sends()).then(Box::default),
        };
        self.rules.iter().map(unstated).collect()
    }

    fn no_parts(&self) -> Vec<Option<(f64, f64, f64)>> {
        vec![None; self.rules.len()]
    }

    fn never_listed(&self) -> bool {
        let mut counts = self.members.iter();
        counts.all(|count| count.load(Relaxed) & !UNLISTED == 0)
    }

    /// Preserve [`Self::members`] between lists. Set [`UNLISTED`] even on zero if no pool
    /// was asked, so a ticket requests a list. A never-asked pool beside one that was
    /// asked needs no list for this model. Returns whether [`UNLISTED`] was published.
    fn staff(&self, pool: usize, stand: Option<usize>, unasked: bool) -> bool {
        let members = &self.members[pool];
        let Some(stand) = stand else {
            let prev = members.load(Relaxed);
            if prev & !UNLISTED != 0 || unasked {
                members.fetch_or(UNLISTED, Relaxed);
                if prev & UNLISTED == 0 && self.queue_pools & (1 << pool) != 0 {
                    self.owe();
                }
                return true;
            }
            members.fetch_and(!UNLISTED, Relaxed);
            return false;
        };
        let next = 1 + u32::from(stand != 0);
        let prev = members.swap(next, Relaxed);
        if next == 1 && prev != 1 && (FIRST | DECODES) & self.filtered_pools & (1 << pool) != 0 {
            self.owe();
        }
        false
    }
}

impl Drop for LoadLimits {
    fn drop(&mut self) {
        if self.sized_ends {
            self.owes.1.fetch_sub(1, SeqCst);
        }
    }
}

/// A member, its sender tables and its bookings can all keep writing the same state.
/// Departure waits for none of them.
#[derive(Debug)]
pub(super) struct Since {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    worker: (WorkerId, u16, u16),
    /// Updated before publishing the senders table. Zero while retired. Reactivating stores 2 so
    /// a booked send reaches live peers (`Booking::sent`) until `sync_senders` sets the count.
    memberships: AtomicUsize,
    load: Arc<WorkerLoad>,
    unobservable: bool,
    sizing_slot: AtomicU32,
    /// Last unobservable count under `Admitted::kept`. Sized rechecks can skip a wake
    /// pass if load did not fall.
    last_unobservable_in_flight: AtomicI64,
}

/// One membership's counters. A waiting ticket and a listing may observe
/// them without keeping the worker or its admission alive.
#[derive(Debug)]
struct WorkerLoad {
    /// Unsent picks plus sends since the last restate.
    on: Tally,
    /// Restating removes sends from both tallies. Unsent picks stay because reports
    /// cannot include them.
    sent: Tally,
    /// Restates publish all marks and exclusions together. Picks and sends can set marks,
    /// releases may clear them. Only published transitions move the signed free counts.
    over: AtomicU64,
    stated: Box<[Stated]>,
    /// Below all thresholds, additions cannot reach the lowest mark (see [`LoadLimitRule::nears`]).
    /// Thresholds start above all counts because the member is uncounted until first restate.
    near: Tally,
    /// Odd while a restate holds sends in neither [`Self::on`] nor what it states.
    restating: AtomicU32,
    /// First-pool `candidate.in_flight` only. A booking can outlive the worker without retaining it.
    live_worker: Option<Weak<dyn Worker>>,
    /// Picks add one until the primary guard takes over, the request sends or it ends.
    unsent_in_flight: AtomicI64,
    tx_active: AtomicU32,
    tx_epoch: AtomicU64,
    /// Set when a recheck or sized fit meets a restate under way; rechecked at its end.
    rejudge: AtomicBool,
    worker: (WorkerId, u16, u16),
    report_at: AtomicU64,
    /// Set when an admission or restate read of `worker.load()` panics; a usage scrape's panic
    /// leaves it unset. Only `Held::restate` retries and clears it.
    load_panicked: AtomicBool,
    room_lock: Option<Box<Mutex<()>>>,
}

type DeferredObserverEvent = (Weak<Since>, Option<InFlightWake>, bool);

thread_local! {
    static OBSERVER_DEFER_DEPTH: Cell<u32> = const { Cell::new(0) };
    static OBSERVER_HAS_DEFERRED: Cell<bool> = const { Cell::new(false) };
    static DEFERRED_IN_FLIGHT_OBSERVERS: RefCell<Vec<DeferredObserverEvent>> = const { RefCell::new(Vec::new()) };
    static IN_FLIGHT_DECREMENT_SUPPRESSED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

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

pub(crate) fn suppress_in_flight_decrement(wake_id: usize) -> DecrementObserverGuard {
    IN_FLIGHT_DECREMENT_SUPPRESSED.with(|stack| stack.borrow_mut().push(wake_id));
    DecrementObserverGuard(wake_id)
}

fn in_flight_decrement_suppressed(wake_id: usize) -> bool {
    IN_FLIGHT_DECREMENT_SUPPRESSED.with(|stack| stack.borrow().contains(&wake_id))
}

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

/// Defer this thread's load observers until the outermost guard drops. Open before locks
/// and [`InFlightTx`] and drop after both. Draining mid-transfer can spin in `in_flight`.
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
        since.mark_sizing_dirty();
        return;
    }
    let _ = since.rejudged();
    if let Some(w) = wake {
        (w.wake)();
    }
}

pub(super) struct InFlightTx<'a>(&'a WorkerLoad);

impl Drop for InFlightTx<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.tx_epoch.fetch_add(1, SeqCst);
        self.0.tx_active.fetch_sub(1, SeqCst);
    }
}

/// Maps [`WorkerLoad::in_flight`]'s unread sentinel to infinity so any positive weight reaches
/// every finite ceiling and usage reporting can cap it at the ceiling.
#[inline(always)]
fn live_count(count: i64) -> f64 {
    if count == i64::MAX {
        f64::INFINITY
    } else {
        count as f64
    }
}

/// `Held::usage_panic_state` bits. `USAGE_WARNED` (bit 0) lasts one scrape failure episode;
/// `USAGE_FAILED` (a read panicked) and `USAGE_READ` (a read succeeded while warned) last one
/// `uses_told` pass, which ends the episode only if it read the worker and none panicked.
const USAGE_WARNED: u8 = 1;
const USAGE_FAILED: u8 = 2;
const USAGE_READ: u8 = 4;

enum ReadMode<'a> {
    Admit,
    AdmitDeferred(&'a mut worker::DeferredPanics),
    Restate,
    Usage(&'a AtomicU8),
}

#[inline(never)]
fn read_live_load(
    worker: &dyn Worker,
    panicked: &AtomicBool,
    usage_state: Option<&AtomicU8>,
    deferred: Option<&mut worker::DeferredPanics>,
) -> Option<i64> {
    match catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        tests::load_panics::run_the_worker_load_step(worker);
        worker.load()
    })) {
        Ok(guards) => Some(i64::try_from(guards).unwrap_or(i64::MAX)),
        Err(panic) => {
            match usage_state {
                Some(state) => worker::usage_unread(worker, state, panic),
                None => worker::unread(worker, panicked, panic, deferred),
            }
            None
        }
    }
}

impl WorkerLoad {
    /// When moving live load, surround the transfer with [`defer_in_flight_observers`].
    #[inline(always)]
    pub(super) fn begin_in_flight_tx(&self) -> InFlightTx<'_> {
        self.tx_active.fetch_add(1, SeqCst);
        // A reader seeing the relaxed load change must also see the open transfer.
        fence(Release);
        InFlightTx(self)
    }

    #[inline(always)]
    pub(super) fn add_unsent(&self, by: i64) {
        let _tx = self.begin_in_flight_tx();
        self.unsent_in_flight.fetch_add(by, SeqCst);
    }

    #[inline(always)]
    pub(super) fn in_flight(&self) -> i64 {
        self.read_in_flight(ReadMode::Admit)
    }

    #[inline(always)]
    fn read_in_flight(&self, mode: ReadMode<'_>) -> i64 {
        let Some(worker) = self.live_worker.as_ref().and_then(Weak::upgrade) else {
            return self.unsent_in_flight.load(SeqCst);
        };
        let retry = matches!(mode, ReadMode::Restate);
        let (usage_state, mut deferred) = match mode {
            ReadMode::Usage(state) => (Some(state), None),
            ReadMode::AdmitDeferred(deferred) => (None, Some(deferred)),
            ReadMode::Admit | ReadMode::Restate => (None, None),
        };
        let mut spins = 0_u32;
        loop {
            let was_panicked = self.load_panicked.load(SeqCst);
            if was_panicked && !retry {
                return i64::MAX;
            }
            let epoch = self.tx_epoch.load(SeqCst);
            if self.tx_active.load(SeqCst) == 0 {
                let Some(guards) = read_live_load(
                    &*worker,
                    &self.load_panicked,
                    usage_state,
                    deferred.as_deref_mut(),
                ) else {
                    return i64::MAX;
                };
                #[cfg(test)]
                run_the_in_flight_step();
                let unsent = self.unsent_in_flight.load(SeqCst);
                // Check active transfers before the epoch. Reversing them would miss a
                // transfer that finished between checks.
                fence(Acquire);
                if self.tx_active.load(SeqCst) == 0 && self.tx_epoch.load(SeqCst) == epoch {
                    if !retry && self.load_panicked.load(SeqCst) {
                        return i64::MAX;
                    }
                    if was_panicked {
                        self.load_panicked.store(false, SeqCst);
                    }
                    if let Some(state) = usage_state {
                        if state.load(Relaxed) & USAGE_WARNED != 0 {
                            state.fetch_or(USAGE_READ, Relaxed);
                        }
                    }
                    return guards.saturating_add(unsent);
                }
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(64) {
                thread::yield_now();
            } else {
                hint::spin_loop();
            }
        }
    }

    #[inline(always)]
    pub(super) fn in_flight_past_near(&self) -> bool {
        self.live_worker.is_some() && self.in_flight() >= self.near.requests.load(SeqCst)
    }

    /// Returns true while `turn` is still under way and will recheck on exit: the ask is stored
    /// before rereading `restating`, which the restate bumps before taking the ask.
    pub(super) fn leave_to_restate(&self, turn: u32) -> bool {
        self.rejudge.store(true, SeqCst);
        self.restating.load(SeqCst) == turn
    }
}

#[cfg(test)]
type AheadReleaseStep = Box<dyn FnOnce(&dyn Fn() -> bool)>;
#[cfg(test)]
type UnobservableRecheckStep = Box<dyn FnOnce(bool)>;

#[cfg(test)]
thread_local! {
    static IN_FLIGHT_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AHEAD_JOIN_STEP: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AHEAD_RELEASE_STEP: RefCell<Option<AheadReleaseStep>> = const { RefCell::new(None) };
    static UNOBSERVABLE_RECHECK_STEP: RefCell<Option<UnobservableRecheckStep>> = const { RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn at_the_in_flight_read(step: impl FnOnce() + 'static) {
    IN_FLIGHT_STEP.with(|slot| *slot.borrow_mut() = Some(Box::new(step)));
}

#[cfg(test)]
fn run_the_in_flight_step() {
    if let Some(step) = IN_FLIGHT_STEP
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()
    {
        step();
    }
}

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

#[derive(Debug)]
pub(super) enum UnsentInFlight {
    Taken,
    Ahead(AheadState),
}

#[derive(Clone, Debug)]
pub(crate) struct AheadState(Arc<AheadInner>);

#[derive(Debug)]
struct AheadInner {
    member: Arc<Since>,
    state: AtomicU8,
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

    /// Join only while a guard still carries the booking's unit.
    pub(super) fn join(&self) -> bool {
        self.0
            .outstanding
            .try_update(SeqCst, SeqCst, |guards| (guards > 0).then_some(guards + 1))
            .is_ok()
    }

    /// Pass `false` for send or guard takeover, `true` for unsent cancellation. Remove the
    /// unsent unit only if this returns `true` because the last guard already restored it.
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

    /// Decrement before any completion sink. Restore the unit, due only from the last guard while
    /// the booking stays unsent and active, in the same transfer so readers cannot miss it.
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
            if let Some(since) = self.since.upgrade() {
                since.mark_sizing_dirty();
            }
            return;
        }
        if observer_deferred() {
            defer_in_flight_observer(self.since.clone(), self.wake.clone(), false);
            return;
        }
        run_observer_event(&self.since, self.wake.as_ref(), false);
    }
}

#[derive(Debug)]
struct Member {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    since: Arc<Since>,
    parts: Vec<Option<(f64, f64, f64)>>,
    last_in_flight: i64,
    warned: u8,
    unobservable: bool,
    _observer: Option<LoadObserverGuard>,
}

impl Drop for Member {
    fn drop(&mut self) {
        let slot = self.since.sizing_slot.swap(sizing::NO_SLOT, SeqCst);
        if slot != sizing::NO_SLOT {
            if let Some(sizing) = self.load_limits.sizing(self.pool) {
                sizing.unregister(slot, &self.since.load);
            }
        }
        if self.unobservable {
            self.load_limits.unobservable_left();
        }
    }
}

type Key = (WorkerId, u16);
type Rt = Option<Arc<WorkerRuntime>>;

/// Panic payloads caught under `kept`; declare before the `kept` guard so destructors run unlocked.
#[derive(Default)]
pub(super) struct DeferredPayloads {
    pub(super) payloads: Vec<Box<dyn Any + Send>>,
    pub(super) faults: u64,
}

impl Drop for DeferredPayloads {
    #[inline]
    fn drop(&mut self) {
        if !self.payloads.is_empty() {
            release_all(self.payloads.drain(..));
        }
    }
}

thread_local! {
    static LOAD_DEFER: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    static LOAD_PAYS: RefCell<Vec<Box<dyn Any + Send>>> = const { RefCell::new(Vec::new()) };
}

/// Defers `Worker::load` panic payloads caught under `kept`; declare before `kept.lock()`.
pub(super) struct LoadDefer<'a> {
    active: bool,
    sink: &'a mut DeferredPayloads,
}

impl<'a> LoadDefer<'a> {
    pub(super) fn enter(sink: &'a mut DeferredPayloads) -> Self {
        let active = LOAD_DEFER
            .try_with(|s| {
                let (d, l) = s.get();
                s.set((d + 1, l));
                true
            })
            .unwrap_or(false);
        Self { active, sink }
    }

    pub(super) fn sink(&mut self) -> &mut DeferredPayloads {
        self.sink
    }
}

impl Drop for LoadDefer<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let _ = LOAD_DEFER.try_with(|s| {
            let (d, l) = s.get();
            let next_d = d.saturating_sub(1);
            if next_d == 0 && l > 0 {
                let _ = LOAD_PAYS.try_with(|v| {
                    let mut v = v.borrow_mut();
                    self.sink.payloads.extend(v.drain(..));
                    *v = Vec::new();
                });
                s.set((0, 0));
            } else {
                s.set((next_d, l));
            }
        });
    }
}

#[cold]
#[inline(never)]
pub(super) fn defer_or_release(payload: Box<dyn Any + Send>) {
    let mut slot = Some(payload);
    let mut release_now = false;
    let _ = LOAD_DEFER.try_with(|s| {
        let (d, l) = s.get();
        if d == 0 {
            release_now = true;
            return;
        }
        let _ = LOAD_PAYS.try_with(|v| {
            if let Some(p) = slot.take() {
                v.borrow_mut().push(p);
                s.set((d, l + 1));
            }
        });
    });
    if let Some(p) = slot {
        if release_now {
            release(p);
        } else {
            std::mem::forget(p);
        }
    }
}

#[cold]
#[inline(never)]
pub(super) fn defer_contained(f: impl FnOnce()) {
    if let Err(p) = catch_unwind(AssertUnwindSafe(f)) {
        defer_or_release(p);
    }
}

fn caught<T>(read: impl FnOnce() -> T, payloads: &mut DeferredPayloads) -> Option<T> {
    catch_unwind(AssertUnwindSafe(read))
        .map_err(|p| {
            payloads.payloads.push(p);
            payloads.faults += 1;
        })
        .ok()
}

fn worker_ready(worker: &dyn Worker, payloads: &mut DeferredPayloads) -> Option<bool> {
    caught(
        || object_stated(worker).0.routable_ignoring_overload(),
        payloads,
    )
}

type PreRead = (Option<(StatedReport, u64)>, SignalCells);
type PanicSlot<'a> = &'a mut Option<Box<dyn Any + Send>>;

fn clone_pre_read_cells(cells: &SignalCells) -> SignalCells {
    if cells.row(0).is_some_and(|row| !row.is_empty()) {
        #[cfg(test)]
        tests::join_scope::count_pre_read_clone();
        cells.clone()
    } else {
        SignalCells::default()
    }
}

enum Reuse<'a> {
    Parked(&'a Workers, &'a ParkedMap),
    Retired(Arc<Since>),
}

pub(super) fn next_deadline(cells: &[SignalCell], columns: &[SignalColumn], now: u64) -> u64 {
    let signals = ReportSignals::new(cells);
    let ends = columns.iter().filter_map(|column| {
        let cell = column.told(signals)?;
        Some(
            cell.sampled_at_micros
                .saturating_add(column.max_age_micros()?),
        )
    });
    ends.filter(|&end| end >= now).min().unwrap_or(u64::MAX)
}

fn park_due(
    held: &mut Held,
    now_micros: u64,
    columns: &[SignalColumn],
    pre_read: Option<&PreRead>,
) -> u64 {
    if held.valid_through == 0 || now_micros > held.valid_through {
        if held.verdict_lagging {
            let pre = (held.report, SignalCells::default());
            held.uncount_expired(now_micros, Some(&pre));
            held.valid_through = u64::MAX;
            held.verdict_lagging = false;
        } else {
            held.uncount_expired(now_micros, pre_read);
            let cells = pre_read
                .map_or(&held.cells, |(_, c)| c)
                .row(0)
                .unwrap_or_default();
            held.valid_through = next_deadline(cells, columns, now_micros);
        }
    }
    held.valid_through
}

fn keep_stale(stale_gens: &mut [u64], known: &[Known], held: &Held) {
    for (k, g) in known.iter().zip(stale_gens).filter(|(_, g)| **g != 0) {
        if held
            .of
            .iter()
            .any(|m| Arc::ptr_eq(&m.load_limits, &k.load_limits))
        {
            *g = 0;
        }
    }
}

fn object(worker: &Arc<dyn Worker>) -> *const () {
    Arc::as_ptr(worker).cast()
}

#[derive(Debug)]
struct Held {
    worker: Arc<dyn Worker>,
    /// Address this binding is filed under in `Kept::by_url`.
    filed: Box<str>,
    role: Role,
    /// How many ranks the object stands for, from its first.
    ranks: u16,
    /// On a wide `(id, 0)` binding, how many of ranks `1..ranks` a live pinned binding shares.
    /// `sync_senders` keeps it from the published table, so every change to `of` must mark dirty.
    overlapped: u16,
    /// The summed row, sample running window, and oldest rank's sample on the engine's clock.
    report: Option<(StatedReport, u64)>,
    publication: u64,
    /// The report and rank samples at full precision for detecting repeats.
    samples: Vec<ReportSample>,
    cells: SignalCells,
    valid_through: u64,
    /// Set by `step_update` when `read` replaces inputs while a finite deadline survives without a
    /// completed `restate`; `cells` then cannot tell `park_due` which verdict inputs expired.
    /// Cleared by a completed `restate`, `park_due` once uncounted, or `invalidate_outgoing`.
    verdict_lagging: bool,
    /// Per-worker usage-scrape panic state (`USAGE_WARNED`, `USAGE_FAILED`, `USAGE_READ`).
    usage_panic_state: AtomicU8,
    of: Vec<Member>,
}

impl Held {
    fn of(worker: &Arc<dyn Worker>) -> Self {
        #[cfg(test)]
        tests::join_scope::run_held_of_step(&**worker);
        let filed = worker.url();
        let spec = &worker.metadata().spec;
        Self {
            worker: Arc::clone(worker),
            filed: Box::from(filed),
            role: stated_role(spec),
            ranks: u16::try_from(stated_ranks(spec)).unwrap_or(u16::MAX),
            overlapped: 0,
            report: None,
            publication: 0,
            samples: Vec::new(),
            cells: SignalCells::default(),
            valid_through: u64::MAX,
            verdict_lagging: false,
            usage_panic_state: AtomicU8::new(0),
            of: Vec::new(),
        }
    }

    fn forget_report(&mut self) {
        self.report = None;
        self.samples.clear();
        self.cells = SignalCells::default();
    }

    fn read(
        &mut self,
        snaps: [Option<&LoadSnapshot>; 3],
        clock: &DecisionClock,
        columns: &[SignalColumn],
        pre_read: Option<&mut Option<PreRead>>,
        payloads: &mut DeferredPayloads,
    ) -> Option<bool> {
        if snaps.iter().all(Option::is_none) {
            return Some(false);
        }
        let newest = caught(
            || {
                let snapshots = snaps.into_iter().flatten();
                let updates =
                    snapshots.filter_map(|loads| loads.update_with_revision_for(&self.worker));
                updates.max_by_key(|(update, _, _)| update.publication())
            },
            payloads,
        )?;
        let Some((update, revision, rank_fresh_at)) =
            newest.filter(|(u, _, _)| u.publication() > self.publication)
        else {
            return Some(false);
        };
        self.publication = update.publication();
        let Some(sample) = update.sample() else {
            if let Some(slot) = pre_read {
                *slot = Some((self.report.take(), std::mem::take(&mut self.cells)));
            }
            self.forget_report();
            return Some(true);
        };
        let (report, sampled_at) = (sample.load, sample.sampled_at);
        let running_window = sample.running_window;
        let same_window = self
            .report
            .is_some_and(|(kept, _)| kept.running_window == running_window);
        if !sample.starting
            && !report_samples(report, sampled_at, revision, &mut self.samples)
            && same_window
        {
            return Some(false);
        }
        if let Some(slot) = pre_read {
            *slot = Some((self.report, clone_pre_read_cells(&self.cells)));
        }
        let (mut row, at) = stated_report(report, sampled_at, self.role, clock);
        if sample.starting {
            self.samples.clear();
            row.source = SignalSource::None;
        }
        self.report = Some((
            StatedReport {
                row,
                running_window,
            },
            at,
        ));
        if !columns.is_empty() {
            let (ranks, cells) = (usize::from(self.ranks), &mut self.cells);
            stated_signals(
                report,
                (sampled_at, rank_fresh_at),
                ranks,
                columns,
                clock,
                cells,
            );
        }
        Some(true)
    }

    fn step_update(
        &mut self,
        key: Key,
        (given, published, retained): (
            Option<&Arc<LoadSnapshot>>,
            Option<&LoadSnapshot>,
            Option<&LoadSnapshot>,
        ),
        (clock, now, columns): (&DecisionClock, u64, &[SignalColumn]),
        (force, check_ready, was_pending): (bool, bool, bool),
        (expiries, live): Deadlines<'_>,
        (retry, cleared, payloads, panic_out): (
            &mut Retry,
            &mut Vec<Key>,
            &mut DeferredPayloads,
            Option<PanicSlot<'_>>,
        ),
    ) -> (u64, u64, bool, bool) {
        if self.all_retired() {
            let old = std::mem::replace(&mut self.valid_through, u64::MAX);
            update_expiry(expiries, key, old, u64::MAX);
            track_deadline(live, old, u64::MAX);
            return (old, u64::MAX, false, true);
        }
        let orig = self.valid_through;
        let mut pre_read = None;
        let capture = (orig == 0 || now > orig) && !self.verdict_lagging;
        let read = self.read(
            [given.map(Arc::as_ref), published, retained],
            clock,
            columns,
            capture.then_some(&mut pre_read),
            payloads,
        );
        let read_ok = read.is_some();
        if was_pending && read_ok {
            retry.clear_snapshot(&key);
        }
        let old = mark_due(read == Some(true), self, key, orig, (expiries, live));
        let mut run_step = || {
            let changed = read.unwrap_or(false)
                || force
                || (check_ready && self.readiness_changed(payloads)?);
            self.refresh_until(key, now, columns, (changed, !read_ok), payloads)
        };
        let step = match panic_out {
            Some(slot) => match catch_unwind(AssertUnwindSafe(run_step)) {
                Ok(res) => res,
                Err(panic) => {
                    if slot.is_none() {
                        *slot = Some(panic);
                    } else {
                        payloads.payloads.push(panic);
                    }
                    None
                }
            },
            None => run_step(),
        };
        let Some((until, woke)) = step else {
            self.valid_through = orig;
            let parked = park_due(self, now, columns, pre_read.as_ref());
            if read == Some(true) && parked != u64::MAX {
                self.verdict_lagging = true;
            }
            track_deadline(live, old, parked);
            retry.retain(key, self, (!read_ok).then_some(given).flatten());
            return (old, parked, false, false);
        };
        track_deadline(live, old, until);
        if was_pending && read_ok {
            cleared.push(key);
        } else if !read_ok {
            retry.retain(key, self, given);
        }
        (old, until, woke, true)
    }

    /// Read the old marks before removing sends from the tally. Then read and publish the
    /// parts before rereading the tally and replacing the verdict. A send between removal
    /// and the part read can count twice until the next restate, but cannot slip between them.
    /// Workers unroutable before the overload veto have no room. For missing inputs see
    /// [`LoadLimitRule::part`] and the controller exception in [`LoadLimits::counts_nothing`].
    fn restate(
        &mut self,
        (id, first): Key,
        now_micros: u64,
        (wake_sized, mut url_faulted): (bool, bool),
        payloads: &mut DeferredPayloads,
    ) -> Option<bool> {
        if self.all_retired() {
            return Some(false);
        }
        let worker = &self.worker;
        let ready = worker_ready(&**worker, payloads)?;
        let (ranks, report) = ((first, self.ranks), self.report);
        let needs_window = self.of.iter().any(|m| {
            m.load_limits.limits().any(|(r, _)| {
                r.pool == m.pool
                    && matches!(r.capacity, Some(OwnLimit::RunningWindow))
                    && (!r.loads || report.is_some())
            })
        });
        let window = if needs_window {
            let Some(window) = caught(|| running_window(&**worker, report.as_ref()), payloads)
            else {
                if !ready {
                    self.mark_not_ready();
                }
                return None;
            };
            window
        } else {
            None
        };
        let cells = self.cells.row(0).unwrap_or_default();
        let mut reopened_for_waiters = false;
        for member in &mut self.of {
            let (since, pool) = (&*member.since, member.pool);
            let load_limits = &*member.load_limits;
            let entries = &load_limits.hold.entries;
            let load = &since.load;
            let sized_pool = load_limits.sized_pool(pool);
            let was = load.over.load(SeqCst);
            if was & RETIRED != 0 {
                continue;
            }
            let turn = worker::Turn::begin(&load.restating);
            let at = report
                .filter(|(r, _)| r.row.source != SignalSource::None)
                .map_or(0, |(_, a)| a);
            load.report_at.store(at, SeqCst);
            let mut try_live = true;
            let prev_on = load.on.read();
            let prev_in_flight = if sized_pool && load.live_worker.is_some() {
                let mode = if try_live {
                    ReadMode::Restate
                } else {
                    ReadMode::Admit
                };
                let live = load.read_in_flight(mode);
                if live == i64::MAX {
                    try_live = false;
                }
                member
                    .last_in_flight
                    .max(since.last_unobservable_in_flight.load(SeqCst))
                    .max(live)
            } else {
                0
            };
            load.on.less(load.sent.take());
            #[cfg(test)]
            tests::look::run_the_look_step();
            let mut is = if ready { 0 } else { NOT_READY };
            let mut near = (i64::MAX, i64::MAX, i64::MAX);
            let mut prev_parts = [None; put_out::RULES];
            let mut to_warn = 0_u8;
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
                    (window, report.as_ref()),
                    cells,
                    now_micros,
                    stated,
                );
                let Some((used, cap, sends)) = *part else {
                    stated.cap.store(f64::INFINITY.to_bits(), SeqCst);
                    if !load_limits.counts_nothing(rule) || load_limits.needs_reports_to_hold() {
                        is |= uncounted_bit(at) | (was & (entries.every_level() * over_bit(at, 0)));
                    }
                    if rule.reads_report() && report.is_none() {
                        is |= UNREPORTED;
                    }
                    continue;
                };
                if ready && rule.unbound(cap) && member.warned & (1 << at) == 0 {
                    to_warn |= 1 << at;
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
            let mut rooms = [[f64::INFINITY; BandEntries::LEVELS]; put_out::RULES];
            for (at, ((rule, _), part)) in load_limits.readings(load).zip(&member.parts).enumerate()
            {
                let Some((used, cap, sends)) = *part else {
                    continue;
                };
                #[cfg(test)]
                tests::run_the_set_step();
                // Read after publication to catch picks and sends that saw the old values.
                let on = load.on.read();
                let in_flight = if rule.terms.in_flight == 0.0 {
                    0
                } else {
                    let mode = if try_live {
                        ReadMode::Restate
                    } else {
                        ReadMode::Admit
                    };
                    let live = load.read_in_flight(mode);
                    if live == i64::MAX {
                        try_live = false;
                    }
                    member.last_in_flight = live;
                    if since.unobservable {
                        since.last_unobservable_in_flight.store(live, SeqCst);
                    }
                    live
                };
                let added = rule.weighed_units([
                    on.0 as f64,
                    on.1 as f64,
                    on.2 as f64,
                    live_count(in_flight),
                ]);
                let sized_rule = rule.reads_sends() || rule.reads_request();
                if ready && sized_pool && sized_rule && at < prev_parts.len() {
                    let new_total = used + added;
                    let more_room = match prev_parts[at] {
                        None => new_total.is_finite(),
                        Some((prev_used, prev_cap)) => {
                            let prev_live = if rule.terms.in_flight == 0.0 {
                                0.0
                            } else {
                                live_count(prev_in_flight)
                            };
                            let prev_total = prev_used
                                + rule.weighed_units([
                                    prev_on.0 as f64,
                                    prev_on.1 as f64,
                                    prev_on.2 as f64,
                                    prev_live,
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
                    let track = rule.reads_request() && !load_limits.counts_nothing(rule);
                    if track && at < rooms.len() {
                        rooms[at][level] = load_limits.room_of(over, held, added);
                    }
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
            let finite_in_flight = |rule: &LoadLimitRule, part: &Option<(f64, f64, f64)>| {
                rule.terms.in_flight != 0.0 && part.is_some_and(|(_, cap, _)| cap.is_finite())
            };
            let record_panicked = |last: &mut i64| {
                *last = i64::MAX;
                if since.unobservable {
                    since.last_unobservable_in_flight.store(i64::MAX, SeqCst);
                }
            };
            // A later rule's load panic leaves earlier finite candidate.in_flight rules clear in `is`.
            let live_panicked = load.live_worker.is_some() && load.load_panicked.load(SeqCst);
            let mut reads_full = false;
            if live_panicked {
                record_panicked(&mut member.last_in_flight);
                for (at, ((rule, _), part)) in
                    load_limits.readings(load).zip(&member.parts).enumerate()
                {
                    if finite_in_flight(rule, part) {
                        is |= entries.every_level() * over_bit(at, 0);
                        if at < rooms.len() {
                            rooms[at].fill(f64::NEG_INFINITY);
                        }
                        reads_full = true;
                    }
                }
            }
            if let Some(lock) = load.room_lock.as_deref() {
                let _guard = lock.lock();
                if load.rejudge.load(SeqCst) {
                    since.invalidate_rooms();
                } else if since.store_rooms(&rooms) && ready && !reads_full {
                    freed_sized_room = true;
                }
            }
            if !ready {
                member.parts.fill(None);
            }
            let (mut cleared, mut gained) = since.restated(was, is);
            drop(turn);
            let recheck = load.rejudge.swap(false, SeqCst);
            let wake_recheck = recheck && sized_pool;
            if recheck
                || (is & !was & OVER_MASK != 0 && load_limits.takes_ends && since.has_sends())
            {
                cleared |= since.stabilize(!recheck && !reads_full);
            }
            // Reconcile if load_panicked latched after the check above (in restated or recheck).
            if !live_panicked && load.live_worker.is_some() && load.load_panicked.load(SeqCst) {
                record_panicked(&mut member.last_in_flight);
                let late_cleared = since.stabilize(false);
                let over = load.over.load(SeqCst);
                cleared = late_cleared || (cleared && was & !over & !(UNCOUNTED | UNREPORTED) != 0);
                let queue_rules = load_limits.queue_rules;
                gained = gained
                    && (0..entries.levels()).any(|level| {
                        !has_room(was & queue_rules, level) && has_room(over & queue_rules, level)
                    });
                reads_full = load_limits
                    .readings(load)
                    .zip(&member.parts)
                    .any(|((rule, _), part)| finite_in_flight(rule, part));
            }
            if sized_pool && !reads_full && freed_sized_room {
                let over = load.over.load(SeqCst) & load_limits.queue_rules;
                freed_sized_room = (0..entries.levels()).any(|level| has_room(over, level));
            }
            if let Some(sizing) = load_limits.sizing(pool) {
                sizing.refresh_slot(since.sizing_slot.load(Acquire), load);
            }
            if (cleared
                || gained
                || (sized_pool && !reads_full && (wake_sized || wake_recheck || freed_sized_room)))
                && load_limits.latch.load(SeqCst) & WAITS != 0
            {
                reopened_for_waiters = true;
            }
            if to_warn != 0 && !url_faulted {
                let Some(url) = caught(|| worker.url(), payloads) else {
                    url_faulted = true;
                    continue;
                };
                for (at, (rule, _)) in load_limits.limits().enumerate() {
                    if to_warn & (1 << at) != 0 {
                        member.warned |= 1 << at;
                        worker::warn_of_no_window(load_limits.name(), rule, url);
                    }
                }
            }
        }
        self.verdict_lagging = false;
        Some(reopened_for_waiters)
    }

    #[cold]
    fn mark_not_ready(&mut self) {
        for m in &mut self.of {
            m.parts.fill(None);
            let was = m.since.load.over.fetch_or(NOT_READY, SeqCst);
            if was & NOT_READY == 0 {
                m.since.load_limits.moved(m.pool, was, was | NOT_READY);
            }
        }
    }

    #[cold]
    fn uncount_expired(&mut self, now_micros: u64, pre_read: Option<&PreRead>) {
        let (report, cells) = match pre_read {
            Some((report, cells)) => (
                report.map(|(r, at)| (r.row, at)),
                cells.row(0).unwrap_or_default(),
            ),
            None => (
                self.report.map(|(r, at)| (r.row, at)),
                self.cells.row(0).unwrap_or_default(),
            ),
        };
        for member in &mut self.of {
            let (load_limits, since) = (&*member.load_limits, &*member.since);
            let load = &since.load;
            let cur = load.over.load(SeqCst);
            if cur & (NOT_READY | RETIRED) != 0 {
                continue;
            }
            // Uncount every expired rule without skipping closed members: a paused in-flight
            // clear CAS can reopen the hysteresis band, and eviction lookahead credits victims.
            let (mut bits, mut missing) = (0_u64, 0_u64);
            for (at, (rule, _)) in load_limits.limits().enumerate() {
                if rule.pool != member.pool
                    || !rule.inputs_missing(report.as_ref(), cells, now_micros)
                {
                    continue;
                }
                missing |= 1 << at;
                if !load_limits.counts_nothing(rule) || load_limits.needs_reports_to_hold() {
                    bits |= uncounted_bit(at);
                }
                if rule.reads_report() && report.is_none() {
                    bits |= UNREPORTED;
                }
            }
            if bits == 0 && missing == 0 {
                continue;
            }
            let turn = worker::Turn::begin(&load.restating);
            if missing != 0 {
                let _room_guard = load.room_lock.as_deref().map(|l| l.lock());
                for (at, ((_, stated), part)) in load_limits
                    .readings(load)
                    .zip(&mut member.parts)
                    .enumerate()
                {
                    if missing & (1 << at) != 0 {
                        *part = None;
                        stated.cap.store(f64::INFINITY.to_bits(), SeqCst);
                        if let Some(room) = stated.room.as_deref() {
                            for slot in room {
                                slot.store(f64::INFINITY.to_bits(), Release);
                            }
                        }
                    }
                }
            }
            if bits != 0 {
                let was = load.over.fetch_or(bits, SeqCst);
                let is = was | bits;
                if was != is {
                    load_limits.moved(member.pool, was, is);
                    load_limits.close(member.pool);
                    since.mark_sizing_dirty();
                }
            }
            drop(turn);
            let recheck = load.rejudge.swap(false, SeqCst);
            if recheck {
                let panicked = load.load_panicked.load(SeqCst);
                let mut cleared = since.rejudged();
                if !panicked && load.load_panicked.load(SeqCst) {
                    cleared |= since.rejudged();
                }
                if cleared || load_limits.sized_pool(member.pool) {
                    load_limits.owe();
                }
            }
            if let Some(sizing) = load_limits.sizing(member.pool) {
                sizing.refresh_slot(since.sizing_slot.load(Acquire), load);
            }
        }
    }

    /// Retires current memberships on an outgoing registration that no live list names before a
    /// fallible survivor rebind so an unwind cannot leave departed capacity bookable, unvetoed, or
    /// pinned to a stale expiry deadline.
    #[cold]
    fn invalidate_outgoing(
        &mut self,
        key: Key,
        known_by_number: &FxHashMap<u64, usize>,
        pending_latches: &mut FxHashSet<usize>,
        (expiries, live): Deadlines<'_>,
    ) -> bool {
        let old = std::mem::replace(&mut self.valid_through, u64::MAX);
        self.verdict_lagging = false;
        update_expiry(expiries, key, old, u64::MAX);
        track_deadline(live, old, u64::MAX);
        let mut reopened = false;
        for m in &mut self.of {
            m.parts.fill(None);
            let turn = worker::Turn::begin(&m.since.load.restating);
            let was = m.since.retire_for_rebind();
            reopened |= was & (NOT_READY | OVER_MASK) != 0;
            drop(turn);
            m.load_limits.close(m.pool);
            if let Some(&a) = known_by_number.get(&m.load_limits.number()) {
                pending_latches.insert(a);
            }
        }
        reopened
    }

    fn retired(&self) -> bool {
        self.of
            .iter()
            .any(|m| m.since.load.over.load(Relaxed) & RETIRED != 0)
    }

    fn all_retired(&self) -> bool {
        !self.of.is_empty()
            && self
                .of
                .iter()
                .all(|m| m.since.load.over.load(Relaxed) & RETIRED != 0)
    }

    fn readiness_changed(&self, payloads: &mut DeferredPayloads) -> Option<bool> {
        if self.all_retired() {
            return Some(false);
        }
        let ready = worker_ready(&*self.worker, payloads)?;
        Some(
            self.of
                .iter()
                .any(|m| (m.since.load.over.load(Relaxed) & NOT_READY == 0) != ready),
        )
    }

    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        Arc::ptr_eq(&self.worker, worker)
    }

    fn object(&self) -> *const () {
        object(&self.worker)
    }

    fn resolve_runtime(&self, reads_if: bool) -> Rt {
        #[cfg(test)]
        tests::run_the_join_step(reads_if, &*self.worker);
        reads_if.then(|| self.worker.runtime_state()).flatten()
    }

    /// Replaces the registration, returning the old one to drop after the pass publishes.
    fn stand_as(
        &mut self,
        (new, rt): (Self, Rt),
        key: Key,
        wake: Option<&InFlightWake>,
    ) -> (Arc<dyn Worker>, bool) {
        let same_worker = Arc::ptr_eq(&self.worker, &new.worker);
        let old = std::mem::replace(self, new);
        let mut reopened = false;
        for member in old.of {
            let over = member.since.load.over.load(SeqCst);
            reopened |= over & (NOT_READY | OVER_MASK) != 0;
            let load_limits = Arc::clone(&member.load_limits);
            let pool = member.pool;
            let reuse = (same_worker && over & RETIRED != 0).then(|| Arc::clone(&member.since));
            if reuse.is_none() {
                member.since.gone();
            }
            load_limits.close(pool);
            // Drop old member first so Member::drop cannot unregister the reactivated sizing slot.
            drop(member);
            let on = pool == 0 && load_limits.reads_in_flight();
            let _ = self.join(
                &load_limits,
                pool,
                key,
                wake,
                Some(rt.clone().filter(|_| on)),
                reuse.map(Reuse::Retired),
            );
        }
        (old.worker, reopened)
    }

    fn resumed_parked(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        key: Key,
        unobservable: bool,
        (workers, parked): (&Workers, &ParkedMap),
    ) -> Option<(Arc<Since>, ParkedKey)> {
        let pk = (
            load_limits.number(),
            pool,
            key,
            list_addr(Arc::as_ptr(workers)),
        );
        let entry = parked.get(&pk)?;
        let same_list = entry
            .list
            .upgrade()
            .is_some_and(|l| Arc::ptr_eq(&l, workers));
        let same_worker = entry
            .worker
            .upgrade()
            .is_some_and(|w| Arc::ptr_eq(&w, &self.worker));
        let since = entry.since.upgrade()?;
        let retired = since.load.over.load(SeqCst) & RETIRED != 0;
        (same_list && same_worker && retired && since.unobservable == unobservable)
            .then_some((since, pk))
    }

    fn join(
        &mut self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        (id, first): Key,
        wake: Option<&InFlightWake>,
        pre: Option<Rt>,
        rejoin: Option<Reuse<'_>>,
    ) -> Option<Option<ParkedKey>> {
        let stands =
            |member: &Member| member.pool == pool && Arc::ptr_eq(&member.load_limits, load_limits);
        if !self.of.iter().any(stands) {
            let reads_if = pool == 0 && load_limits.reads_in_flight();
            let runtime = pre.unwrap_or_else(|| self.resolve_runtime(reads_if));
            let unobservable = reads_if && runtime.is_none();
            let resumed = match rejoin {
                Some(Reuse::Parked(workers, parked)) => self
                    .resumed_parked(
                        load_limits,
                        pool,
                        (id, first),
                        unobservable,
                        (workers, parked),
                    )
                    .map(|(since, pk)| (since, Some(pk))),
                Some(Reuse::Retired(since)) => {
                    if since.unobservable == unobservable
                        && since.load.over.load(SeqCst) & RETIRED != 0
                    {
                        Some((since, None))
                    } else {
                        since.gone();
                        None
                    }
                }
                None => None,
            };
            let reactivated = resumed.is_some();
            let (since, resumed_key) = match resumed {
                Some((since, pk)) => (since, pk),
                None => {
                    let load = Arc::new(WorkerLoad {
                        on: Tally::default(),
                        sent: Tally::default(),
                        over: AtomicU64::new(UNCOUNTED | UNREPORTED),
                        stated: load_limits.unstated(),
                        near: Tally::default(),
                        restating: AtomicU32::new(0),
                        live_worker: reads_if.then(|| Arc::downgrade(&self.worker)),
                        unsent_in_flight: AtomicI64::new(0),
                        tx_active: AtomicU32::new(0),
                        tx_epoch: AtomicU64::new(0),
                        rejudge: AtomicBool::new(false),
                        worker: (id, first, self.ranks),
                        report_at: AtomicU64::new(0),
                        load_panicked: AtomicBool::new(false),
                        room_lock: load_limits.reads_request().then(Box::default),
                    });
                    load.near.state((i64::MAX, i64::MAX, i64::MAX));
                    let since = Arc::new(Since {
                        load_limits: Arc::clone(load_limits),
                        pool,
                        worker: (id, first, self.ranks),
                        memberships: AtomicUsize::new(1),
                        load,
                        unobservable,
                        sizing_slot: AtomicU32::new(sizing::NO_SLOT),
                        last_unobservable_in_flight: AtomicI64::new(0),
                    });
                    (since, None)
                }
            };
            let observer = runtime.map(|runtime| {
                let obs: Arc<dyn WorkerLoadObserver> = Arc::new(InFlightMemberObserver {
                    since: Arc::downgrade(&since),
                    wake: wake.cloned(),
                });
                runtime.register_load_observer(obs)
            });
            if reactivated {
                since.reactivate();
            }
            if let Some(sizing) = load_limits.sizing(pool) {
                let slot = sizing.register(&since.load, unobservable);
                since.sizing_slot.store(slot, SeqCst);
            }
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
            return Some(resumed_key);
        }
        None
    }

    fn leaving(&mut self, stands: impl FnMut(&Member) -> bool) -> Vec<Member> {
        let (stay, leave) = self.of.drain(..).partition(stands);
        self.of = stay;
        leave
    }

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
                    let total =
                        used + rule.added_for_usage(&member.since.load, &self.usage_panic_state);
                    held.0 += if total.is_finite() { total } else { *cap };
                    held.1 += cap;
                }
            }
        }
    }

    fn in_a_pool(&self) -> bool {
        !self.of.is_empty()
    }

    fn set_memberships(&self, count: usize) {
        for member in &self.of {
            let memberships = &member.since.memberships;
            let cur = memberships.load(Relaxed);
            if cur != 0 && cur != count {
                memberships.store(count, SeqCst);
            }
        }
    }
}

type Workers = Arc<[Arc<dyn Worker>]>;

type WeakWorkers = Weak<[Arc<dyn Worker>]>;

#[derive(Clone, Debug)]
struct ListLive {
    workers: WeakWorkers,
    token: Option<Weak<()>>,
}

impl ListLive {
    fn is_live(&self) -> bool {
        self.workers.strong_count() != 0
            && self.token.as_ref().is_none_or(|t| t.strong_count() != 0)
    }

    /// The publication token dropped while the worker slice lives, so a republish can resume it.
    fn parkable(&self) -> bool {
        self.workers.strong_count() != 0 && !self.is_live()
    }

    fn same_pub(&self, other: &Self) -> bool {
        self.workers.ptr_eq(&other.workers)
            && match (&self.token, &other.token) {
                (Some(a), Some(b)) => a.ptr_eq(b),
                (None, None) => true,
                _ => false,
            }
    }
}

/// Weak pool list with its unique id, liveness token, label mask, and deduplicated included keys.
type Listed = (u64, ListLive, u64, Box<[Key]>);
/// `(known_idx, pool, list_id, live, worker)` provenance kept in lockstep with `Known::lists`.
type KeyRef = (usize, usize, u64, ListLive, Weak<dyn Worker>);

fn list_addr(ptr: *const [Arc<dyn Worker>]) -> usize {
    ptr.cast::<()>() as usize
}

type ParkedKey = (u64, usize, Key, usize);

#[derive(Debug)]
struct ParkedSince {
    list: WeakWorkers,
    worker: Weak<dyn Worker>,
    since: Weak<Since>,
}

impl ParkedSince {
    fn live(&self) -> bool {
        #[cfg(test)]
        tests::join_scope::count_parked_live_probe();
        self.list.strong_count() != 0
            && self.worker.strong_count() != 0
            && self
                .since
                .upgrade()
                .is_some_and(|s| s.load.over.load(SeqCst) & RETIRED != 0)
    }
}

type ParkedMap = FxHashMap<ParkedKey, ParkedSince>;

mod provenance {
    use super::{KeyRef, Listed};

    #[derive(Debug, Default)]
    pub(super) struct PoolLists(Vec<Listed>);

    impl PoolLists {
        pub(super) fn push(&mut self, listed: Listed) {
            self.0.push(listed);
        }
        pub(super) fn retain(&mut self, f: impl FnMut(&Listed) -> bool) {
            self.0.retain(f);
        }
        pub(super) fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
        #[cfg(test)]
        pub(super) fn len(&self) -> usize {
            self.0.len()
        }
        pub(super) fn iter(&self) -> impl Iterator<Item = &Listed> {
            self.0.iter().inspect(|_| {
                #[cfg(test)]
                super::tests::join_scope::count_pool_list_probe();
            })
        }
    }

    #[derive(Debug, Default)]
    pub(super) struct KeyRefs(Vec<KeyRef>);

    pub(super) static EMPTY: KeyRefs = KeyRefs(Vec::new());

    impl KeyRefs {
        pub(super) fn record(&mut self, r: KeyRef) {
            if let Some(last) = self.0.last_mut().filter(|e| e.2 == r.2) {
                last.4 = r.4;
            } else {
                self.0.push(r);
            }
        }
        pub(super) fn retain(&mut self, f: impl FnMut(&KeyRef) -> bool) {
            self.0.retain(f);
        }
        pub(super) fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
        pub(super) fn len(&self) -> usize {
            self.0.len()
        }
        pub(super) fn iter(&self) -> impl DoubleEndedIterator<Item = &KeyRef> {
            self.0.iter().inspect(|_| {
                #[cfg(test)]
                super::tests::join_scope::count_provenance_probe();
            })
        }
        pub(super) fn iter_rev_from(&self, end: usize) -> impl Iterator<Item = (usize, &KeyRef)> {
            let end = end.min(self.0.len());
            self.0[..end].iter().enumerate().rev().inspect(|_| {
                #[cfg(test)]
                super::tests::join_scope::count_provenance_probe();
            })
        }
    }
}
use provenance::{KeyRefs, PoolLists};

#[derive(Debug)]
struct Known {
    admission: usize,
    model: Arc<str>,
    load_limits: Arc<LoadLimits>,
    lists: [PoolLists; POOLS],
    said: Box<[edges::Said]>,
}

#[derive(Debug, Default)]
struct Retry {
    keys: FxHashMap<Key, Option<Arc<LoadSnapshot>>>,
    /// `keys` under each `LoadLimits::number` in their `Held::of`; every `of` change to a pending
    /// key goes through `joined`, `sync_left` or `remove`.
    by_limits: FxHashMap<u64, FxHashSet<Key>>,
}

impl Retry {
    fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn contains(&self, key: &Key) -> bool {
        self.keys.contains_key(key)
    }

    fn get(&self, key: &Key) -> Option<&Option<Arc<LoadSnapshot>>> {
        self.keys.get(key)
    }

    fn clear_snapshot(&mut self, key: &Key) {
        if let Some(slot) = self.keys.get_mut(key) {
            *slot = None;
        }
    }

    fn clone_keys(&self) -> FxHashMap<Key, Option<Arc<LoadSnapshot>>> {
        self.keys.clone()
    }

    fn insert(&mut self, key: Key, held: &Held) {
        self.retain(key, held, None);
    }

    fn retain(&mut self, key: Key, held: &Held, given: Option<&Arc<LoadSnapshot>>) {
        let inserted = !self.keys.contains_key(&key);
        let slot = self.keys.entry(key).or_insert(None);
        if inserted {
            for m in &held.of {
                self.by_limits
                    .entry(m.load_limits.number())
                    .or_default()
                    .insert(key);
            }
        }
        let Some(new) = given.filter(|loads| !loads.is_empty()) else {
            return;
        };
        if slot.as_ref().is_some_and(|old| Arc::ptr_eq(old, new)) {
            return;
        }
        let Some(new_pub) = new.publication_at(&held.filed, held.worker.as_ref()) else {
            return;
        };
        if new_pub <= held.publication {
            return;
        }
        let replace = match slot.as_ref() {
            None => true,
            Some(old) => {
                let retained_pub = old
                    .publication_at(&held.filed, held.worker.as_ref())
                    .unwrap_or(0);
                new_pub > retained_pub
                    || (new_pub == retained_pub && new.cursor().is_after(old.cursor()))
            }
        };
        if replace {
            *slot = Some(Arc::clone(new));
        }
    }

    fn joined(&mut self, key: Key, limits_num: u64) {
        if self.keys.contains_key(&key) {
            self.by_limits.entry(limits_num).or_default().insert(key);
        }
    }

    fn sync_left(&mut self, key: Key, held: &Held, left: &[Member]) {
        if left.is_empty() || !self.keys.contains_key(&key) {
            return;
        }
        if held.of.is_empty() {
            for m in left {
                self.drop_link(m.load_limits.number(), key);
            }
            return;
        }
        if left.len() == 1 {
            let num = left[0].load_limits.number();
            if !held.of.iter().any(|s| {
                #[cfg(test)]
                tests::join_scope::count_retry_cleanup_probe();
                s.load_limits.number() == num
            }) {
                self.drop_link(num, key);
            }
            return;
        }
        let surviving: FxHashSet<u64> = held
            .of
            .iter()
            .map(|s| {
                #[cfg(test)]
                tests::join_scope::count_retry_cleanup_probe();
                s.load_limits.number()
            })
            .collect();
        for m in left {
            let num = m.load_limits.number();
            if !surviving.contains(&num) {
                self.drop_link(num, key);
            }
        }
    }

    fn remove(&mut self, key: Key, held: Option<&Held>) {
        if self.keys.remove(&key).is_none() {
            return;
        }
        if let Some(held) = held {
            for m in &held.of {
                self.drop_link(m.load_limits.number(), key);
            }
        } else {
            self.by_limits.retain(|_, ks| {
                ks.remove(&key);
                !ks.is_empty()
            });
        }
    }

    fn drop_link(&mut self, num: u64, key: Key) {
        if self.by_limits.get_mut(&num).is_some_and(|ks| {
            ks.remove(&key);
            ks.is_empty()
        }) {
            self.by_limits.remove(&num);
        }
    }

    fn for_limits(&self, num: u64) -> Option<&FxHashSet<Key>> {
        self.by_limits.get(&num)
    }
}

#[derive(Debug, Default)]
struct Kept {
    latest: Option<Arc<LoadSnapshot>>,
    last_cursor: LoadCursor,
    known: Vec<Known>,
    known_by_number: FxHashMap<u64, usize>,
    workers: FxHashMap<Key, Held>,
    /// Live-list provenance per key; kept in lockstep with `Known::lists`.
    key_lists: FxHashMap<Key, KeyRefs>,
    next_list_id: u64,
    /// Keys whose senders entries the next pass republishes, with the widest rank span each
    /// stood for; kept across an unwind so that pass catches up.
    dirty: FxHashMap<Key, u16>,
    /// `Known` indices whose latches still need publishing; retained across unwinds.
    pending_latches: FxHashSet<usize>,
    /// Bound keys grouped by each binding's `filed` address; kept in lockstep with `workers`.
    by_url: FxHashMap<Box<str>, FxHashSet<Key>>,
    /// Pool-0 `Since::unobservable` members keyed by `LoadLimits::number`; kept in lockstep with `workers`.
    unobservable: Unobservable,
    expiries: BTreeSet<(u64, Key)>,
    /// Finite `Held::valid_through` counts; kept in lockstep with `workers` by `track_deadline`.
    live_deadlines: BTreeMap<u64, u32>,
    parked: ParkedMap,
    /// Keys whose last report read or restate failed, with any unread request snapshot;
    /// publications and sweeps force them, never `Update::Refresh`. A continuing key leaves only
    /// when a pass that reread and restated it ends, so an unwind keeps it (rebind/retire remove it).
    retry: Retry,
    share_changed: bool,
}

type Deadlines<'a> = (&'a mut BTreeSet<(u64, Key)>, &'a mut BTreeMap<u64, u32>);

fn mark_due(new: bool, h: &mut Held, k: Key, old: u64, (ex, ld): Deadlines<'_>) -> u64 {
    if new {
        h.valid_through = 0;
        update_expiry(ex, k, old, 0);
        track_deadline(ld, old, 0);
        return 0;
    }
    old
}

fn is_named(es: &KeyRefs, obj: *const ()) -> bool {
    es.iter()
        .any(|e| e.3.is_live() && e.4.as_ptr().cast::<()>() == obj)
}

struct LiveCand {
    cursor: usize,
    pool: (usize, usize),
    list_id: u64,
    list: ListLive,
    worker: Arc<dyn Worker>,
}

fn next_live_before(es: &KeyRefs, end: usize, skip: Option<&FxHashSet<u64>>) -> Option<LiveCand> {
    es.iter_rev_from(end).find_map(|(cursor, e)| {
        let ok = skip.is_none_or(|ids| !ids.contains(&e.2)) && e.3.is_live();
        ok.then(|| {
            e.4.upgrade().map(|worker| LiveCand {
                cursor,
                pool: (e.0, e.1),
                list_id: e.2,
                list: e.3.clone(),
                worker,
            })
        })
        .flatten()
    })
}

fn track_deadline(live: &mut BTreeMap<u64, u32>, old: u64, new: u64) {
    if old == new {
        return;
    }
    if old != u64::MAX
        && live.get_mut(&old).is_some_and(|c| {
            *c -= 1;
            *c == 0
        })
    {
        live.remove(&old);
    }
    if new != u64::MAX {
        *live.entry(new).or_insert(0) += 1;
    }
}

fn drop_key_refs(kl: &mut FxHashMap<Key, KeyRefs>, ks: &FxHashSet<Key>, ids: &FxHashSet<u64>) {
    for k in ks {
        if kl.get_mut(k).is_some_and(|es| {
            es.retain(|e| !ids.contains(&e.2));
            es.is_empty()
        }) {
            kl.remove(k);
        }
    }
}

fn update_expiry(expiries: &mut BTreeSet<(u64, Key)>, key: Key, old: u64, new: u64) {
    if old == new {
        return;
    }
    if old != u64::MAX {
        expiries.remove(&(old, key));
    }
    if new != u64::MAX {
        expiries.insert((new, key));
    }
}

fn next_live_expiry(workers: &FxHashMap<Key, Held>, expiries: &mut BTreeSet<(u64, Key)>) -> u64 {
    while let Some(&(at, key)) = expiries.first() {
        let current = workers.get(&key).map(|h| h.valid_through);
        if current == Some(at) {
            return at;
        }
        expiries.pop_first();
        if let Some(until) = current.filter(|&u| u != u64::MAX) {
            expiries.insert((until, key));
        }
    }
    u64::MAX
}

fn index_url(by_url: &mut FxHashMap<Box<str>, FxHashSet<Key>>, url: &str, key: Key) {
    if let Some(keys) = by_url.get_mut(url) {
        let added = keys.insert(key);
        debug_assert!(added, "{key:?} was already filed under {url}");
    } else {
        by_url.insert(url.into(), FxHashSet::from_iter([key]));
    }
}

fn unindex_url(by_url: &mut FxHashMap<Box<str>, FxHashSet<Key>>, url: &str, key: Key) {
    let mut removed = false;
    if let Some(keys) = by_url.get_mut(url) {
        removed = keys.remove(&key);
        if keys.is_empty() {
            by_url.remove(url);
        }
    }
    debug_assert!(removed, "{key:?} was not filed under {url}");
}

type Unobservable = FxHashMap<u64, FxHashMap<Key, Arc<Since>>>;

fn unindex_unobservable(map: &mut Unobservable, room: u64, key: Key) {
    let empty = map
        .get_mut(&room)
        .is_some_and(|m| m.remove(&key).is_some() && m.is_empty());
    if empty {
        map.remove(&room);
    }
}

fn sync_unobservable(map: &mut Unobservable, key: Key, held: &Held) {
    for m in held.of.iter().filter(|m| m.pool == 0) {
        let room = m.load_limits.number();
        if m.unobservable {
            let members = map.entry(room).or_default();
            members.insert(key, Arc::clone(&m.since));
        } else {
            unindex_unobservable(map, room, key);
        }
    }
}

/// Retired workers, pending staffing wakes, and caught panic payloads deferred past `kept` so
/// wakes run before drops.
#[derive(Default)]
pub(crate) struct DeferredDrops {
    pub(crate) workers: Vec<Arc<dyn Worker>>,
    pub(crate) reopened: bool,
    pub(super) payloads: DeferredPayloads,
}

impl DeferredDrops {
    pub(crate) fn faults(&self) -> u64 {
        self.payloads.faults
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn finish(mut self, wake: impl FnOnce()) {
        if self.reopened {
            if thread::panicking() {
                contained(wake);
            } else {
                wake();
            }
        }
        if !self.payloads.payloads.is_empty() {
            release_all(self.payloads.payloads.drain(..));
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_drop(&mut self) {
        if !self.payloads.payloads.is_empty() {
            release_all(self.payloads.payloads.drain(..));
        }
        let mut first = None;
        for w in self.workers.drain(..) {
            if thread::panicking() || first.is_some() {
                contained(|| drop(w));
            } else {
                first = catch_unwind(AssertUnwindSafe(|| drop(w))).err();
            }
        }
        if let Some(panic) = first {
            resume_unwind(panic);
        }
    }
}

impl Drop for DeferredDrops {
    #[inline]
    fn drop(&mut self) {
        if !self.workers.is_empty() || !self.payloads.payloads.is_empty() {
            self.drain_drop();
        }
    }
}

#[derive(Clone, Copy, Debug, Eq)]
#[cfg_attr(not(test), derive(PartialEq, Hash))]
struct StagedKey(Key);

#[cfg(test)]
impl PartialEq for StagedKey {
    fn eq(&self, other: &Self) -> bool {
        tests::join_scope::count_staged_retired_probe();
        self.0 == other.0
    }
}

#[cfg(test)]
impl std::hash::Hash for StagedKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        tests::join_scope::count_staged_retired_probe();
        self.0.hash(state);
    }
}

struct Staged<'a, K = Key>(Vec<(K, Held, Rt)>, &'a mut Vec<Arc<dyn Worker>>);

impl<K> Drop for Staged<'_, K> {
    fn drop(&mut self) {
        self.1.extend(self.0.drain(..).map(|(_, h, _)| h.worker));
    }
}

/// Rebinds `held` and returns the old worker to drop after the pass publishes.
fn rebind_held(
    held: &mut Held,
    worker: &Arc<dyn Worker>,
    key: Key,
    wake: Option<&InFlightWake>,
    by_url: &mut FxHashMap<Box<str>, FxHashSet<Key>>,
    (expiries, live): Deadlines<'_>,
) -> (Arc<dyn Worker>, bool) {
    let old_valid = held.valid_through;
    let needs_rt = held
        .of
        .iter()
        .any(|m| m.pool == 0 && m.load_limits.reads_in_flight());
    // Build incoming before touching the index so a panicking read leaves both unchanged.
    #[cfg(test)]
    tests::run_the_rebind_step(worker);
    let mut incoming = Held::of(worker);
    incoming.valid_through = 0;
    let rt = incoming.resolve_runtime(needs_rt);
    if held.filed != incoming.filed {
        unindex_url(by_url, &held.filed, key);
        index_url(by_url, &incoming.filed, key);
    }
    update_expiry(expiries, key, old_valid, 0);
    track_deadline(live, old_valid, 0);
    held.stand_as((incoming, rt), key, wake)
}

fn retire_empty(kept: &mut Kept, k: Key, def: &mut Vec<Arc<dyn Worker>>) {
    if let Some(r) = kept.workers.remove(&k) {
        mark_dirty(&mut kept.dirty, k, r.ranks);
        unindex_url(&mut kept.by_url, &r.filed, k);
        track_deadline(&mut kept.live_deadlines, r.valid_through, u64::MAX);
        kept.retry.remove(k, Some(&r));
        def.push(r.worker);
    }
}

fn park_member(
    parked: &mut ParkedMap,
    k: Key,
    worker: &Arc<dyn Worker>,
    m: &Member,
    list: &WeakWorkers,
) {
    parked.insert(
        (m.load_limits.number(), m.pool, k, list_addr(list.as_ptr())),
        ParkedSince {
            list: Weak::clone(list),
            worker: Arc::downgrade(worker),
            since: Arc::downgrade(&m.since),
        },
    );
}

fn park_leaving(
    parked: &mut ParkedMap,
    expired_lists: &FxHashMap<(u64, usize, Key), Vec<WeakWorkers>>,
    k: Key,
    worker: &Arc<dyn Worker>,
    m: &Member,
) {
    if expired_lists.is_empty() {
        return;
    }
    let number = m.load_limits.number();
    if let Some(lists) = expired_lists.get(&(number, m.pool, k)) {
        for list in lists {
            park_member(parked, k, worker, m, list);
        }
    }
}

type ExpiredRefs = FxHashMap<(usize, usize), Vec<WeakWorkers>>;

fn record_parkable(expired: &mut ExpiredRefs, pair: (usize, usize), list: &ListLive) {
    if list.parkable() {
        expired
            .entry(pair)
            .or_default()
            .push(Weak::clone(&list.workers));
    }
}

fn park_expired_refs(
    parked: &mut ParkedMap,
    expired: &ExpiredRefs,
    pair: (usize, usize),
    (k, worker, m): (Key, &Arc<dyn Worker>, &Member),
) {
    if expired.is_empty() {
        return;
    }
    if let Some(lists) = expired.get(&pair) {
        for list in lists {
            park_member(parked, k, worker, m, list);
        }
    }
}

fn restaff(known: &Known, ki: usize, pool: usize, unlisted_said: &mut Pairs, reopened: &mut bool) {
    if unlisted_said.contains((ki, pool)) {
        return;
    }
    let mut live = known.lists[pool]
        .iter()
        .inspect(|_| {
            #[cfg(test)]
            tests::join_scope::count_restaff_list_probe();
        })
        .filter(|(_, l, ..)| l.is_live());
    let stand = live
        .next()
        .map(|(.., ks)| usize::from(!ks.is_empty() || live.any(|(.., ks)| !ks.is_empty())));
    let unasked = stand.is_none()
        && known.load_limits.never_listed()
        && !known
            .lists
            .iter()
            .flat_map(PoolLists::iter)
            .inspect(|_| {
                #[cfg(test)]
                tests::join_scope::count_restaff_list_probe();
            })
            .any(|(_, l, ..)| l.is_live());
    if known.load_limits.staff(pool, stand, unasked) {
        unlisted_said.insert((ki, pool));
    }
    if known.load_limits.has_waiters() && known.load_limits.unstaffed() {
        *reopened = true;
    }
}

fn retire_all_members(scope: &mut PruneScope<'_>, k: Key, to_restaff: &mut Pairs) {
    scope.drop_staged(k);
    let Some(h) = scope.kept.workers.get_mut(&k) else {
        return;
    };
    let mut expired = ExpiredRefs::default();
    if let Some(es) = scope.kept.key_lists.get(&k) {
        for e in es.iter() {
            record_parkable(&mut expired, (e.0, e.1), &e.3);
        }
    }
    let left = std::mem::take(&mut h.of);
    scope.kept.retry.sync_left(k, h, &left);
    for m in left {
        mark_dirty(&mut scope.kept.dirty, k, h.ranks);
        if m.unobservable {
            unindex_unobservable(&mut scope.kept.unobservable, m.load_limits.number(), k);
        }
        m.since.gone();
        m.load_limits.close(m.pool);
        park_leaving(
            &mut scope.kept.parked,
            &scope.batch.expired_lists,
            k,
            &h.worker,
            &m,
        );
        if let Some(&ki) = scope.kept.known_by_number.get(&m.load_limits.number()) {
            park_expired_refs(
                &mut scope.kept.parked,
                &expired,
                (ki, m.pool),
                (k, &h.worker, &m),
            );
            scope.kept.pending_latches.insert(ki);
            to_restaff.insert((ki, m.pool));
            scope.dead_pools.insert((ki, m.pool));
        }
    }
    retire_empty(scope.kept, k, scope.def);
}

fn stage_survivor(scope: &mut PruneScope<'_>, k: Key, mut cand: LiveCand, needs_rt: bool) -> bool {
    loop {
        if !scope.batch.dead_ids.contains(&cand.list_id) && cand.list.is_live() {
            #[cfg(test)]
            tests::run_the_rebind_step(&cand.worker);
            let mut inc = Held::of(&cand.worker);
            inc.valid_through = 0;
            let rt = inc.resolve_runtime(needs_rt);
            scope.staged_dirty = true;
            if !scope.batch.dead_ids.contains(&cand.list_id) && cand.list.is_live() {
                scope.put_staged(
                    k,
                    StagedSurvivor {
                        cursor: cand.cursor,
                        witness_pool: cand.pool,
                        list_id: cand.list_id,
                        list: cand.list,
                        inc,
                        rt,
                        needs_rt,
                    },
                );
                return true;
            }
            scope.def.push(inc.worker);
        }
        scope.dead_pools.insert(cand.pool);
        let skip = (!scope.batch.dead_ids.is_empty()).then_some(&scope.batch.dead_ids);
        let es = scope.kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
        match next_live_before(es, cand.cursor, skip) {
            Some(next) => {
                scope.def.push(Arc::clone(&next.worker));
                cand = next;
            }
            None => return false,
        }
    }
}

const MAX_REVAL_PASSES: u8 = 2;

fn required_pools(load_limits: &LoadLimits) -> u8 {
    let enforced = load_limits.enforced_queue_pools();
    if enforced == 0 {
        0
    } else {
        enforced | ((FIRST | DECODES) & load_limits.filtered_pools)
    }
}

fn revalidate_staged(scope: &mut PruneScope<'_>, follow_up: &mut Vec<Key>) -> bool {
    let mut changed = false;
    let mut to_restaff = Pairs::None;
    loop {
        let mut stale = Vec::new();
        for &k in &scope.staged_order {
            #[cfg(test)]
            tests::join_scope::count_staged_reval_probe();
            if let Some(s) = scope.staged(k) {
                if scope.batch.dead_ids.contains(&s.list_id) || !s.list.is_live() {
                    stale.push(k);
                }
            }
        }
        if stale.is_empty() {
            break;
        }
        changed = true;
        if scope.reads_capped || scope.reval_passes >= MAX_REVAL_PASSES {
            scope.reads_capped = true;
            for k in stale {
                if let Some(s) = scope.take_staged(k) {
                    scope.def.push(s.inc.worker);
                    scope.dead_pools.insert(s.witness_pool);
                    scope.retained_dirty.push(k);
                }
            }
            break;
        }
        scope.reval_passes += 1;
        for k in stale {
            let Some(s) = scope.take_staged(k) else {
                continue;
            };
            scope.def.push(s.inc.worker);
            scope.dead_pools.insert(s.witness_pool);
            let skip = (!scope.batch.dead_ids.is_empty()).then_some(&scope.batch.dead_ids);
            let es = scope.kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
            match next_live_before(es, s.cursor, skip) {
                Some(cand) => {
                    scope.def.push(Arc::clone(&cand.worker));
                    if stage_survivor(scope, k, cand, s.needs_rt) {
                        follow_up.push(k);
                    } else {
                        retire_all_members(scope, k, &mut to_restaff);
                    }
                }
                None => retire_all_members(scope, k, &mut to_restaff),
            }
        }
    }
    to_restaff.for_each(|(a, pool)| {
        if !scope.batch.pool_set.contains((a, pool)) {
            restaff(
                &scope.kept.known[a],
                a,
                pool,
                scope.unlisted_said,
                scope.reopened,
            );
        }
    });
    changed
}

fn reconcile_staged_memberships(scope: &mut PruneScope<'_>) -> bool {
    let mut to_restaff = Pairs::None;
    let mut any_stale = false;
    let order = std::mem::take(&mut scope.staged_order);
    for &k in &order {
        #[cfg(test)]
        tests::join_scope::count_staged_reval_probe();
        let Some(s) = scope.staged(k) else {
            continue;
        };
        if scope.batch.dead_ids.contains(&s.list_id) || !s.list.is_live() {
            any_stale = true;
            continue;
        }
        let Some(h) = scope.kept.workers.get_mut(&k) else {
            scope.drop_staged(k);
            continue;
        };
        let es = scope.kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
        let (by, use_set) = (&scope.kept.known_by_number, h.of.len() > 1);
        let single = (!use_set)
            .then(|| {
                h.of.first()
                    .and_then(|m| by.get(&m.load_limits.number()).map(|&a| (a, m.pool)))
            })
            .flatten();
        let mut live_pairs = FxHashSet::default();
        let mut expired = ExpiredRefs::default();
        let mut single_live = false;
        for e in es.iter() {
            if scope.batch.dead_ids.contains(&e.2) || !e.3.is_live() {
                record_parkable(&mut expired, (e.0, e.1), &e.3);
                continue;
            }
            if use_set {
                live_pairs.insert((e.0, e.1));
            } else if single == Some((e.0, e.1)) {
                single_live = true;
            }
        }
        let is_live = |m: &Member| {
            by.get(&m.load_limits.number()).is_some_and(|&a| {
                if use_set {
                    live_pairs.contains(&(a, m.pool))
                } else {
                    single_live
                }
            })
        };
        if !h.of.iter().all(&is_live) {
            let left = h.leaving(&is_live);
            scope.kept.retry.sync_left(k, h, &left);
            for m in left {
                mark_dirty(&mut scope.kept.dirty, k, h.ranks);
                if m.unobservable {
                    unindex_unobservable(&mut scope.kept.unobservable, m.load_limits.number(), k);
                }
                m.since.gone();
                m.load_limits.close(m.pool);
                park_leaving(
                    &mut scope.kept.parked,
                    &scope.batch.expired_lists,
                    k,
                    &h.worker,
                    &m,
                );
                if let Some(&a) = by.get(&m.load_limits.number()) {
                    park_expired_refs(
                        &mut scope.kept.parked,
                        &expired,
                        (a, m.pool),
                        (k, &h.worker, &m),
                    );
                    scope.kept.pending_latches.insert(a);
                    to_restaff.insert((a, m.pool));
                    scope.dead_pools.insert((a, m.pool));
                }
            }
        }
        if !h.in_a_pool() {
            scope.drop_staged(k);
            retire_empty(scope.kept, k, scope.def);
        } else if scope.staged(k).is_some_and(|s| !s.list.is_live()) {
            any_stale = true;
        }
    }
    scope.staged_order = order;
    to_restaff.for_each(|(a, pool)| {
        if !scope.batch.pool_set.contains((a, pool)) {
            restaff(
                &scope.kept.known[a],
                a,
                pool,
                scope.unlisted_said,
                scope.reopened,
            );
        }
    });
    scope.staged_dirty = any_stale;
    any_stale
}

fn reconcile_keys(scope: &mut PruneScope<'_>, keys: &[Key], follow_up: &mut Vec<Key>) {
    let mut to_restaff = Pairs::None;
    let mut to_stage = Vec::new();
    for &k in keys {
        if let Some(s) = scope.staged(k) {
            if !scope.batch.dead_ids.contains(&s.list_id) && s.list.is_live() {
                continue;
            }
            if let Some(s) = scope.take_staged(k) {
                scope.def.push(s.inc.worker);
                scope.dead_pools.insert(s.witness_pool);
                if scope.reads_capped {
                    scope.retained_dirty.push(k);
                } else {
                    let skip = (!scope.batch.dead_ids.is_empty()).then_some(&scope.batch.dead_ids);
                    let es = scope.kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
                    match next_live_before(es, s.cursor, skip) {
                        Some(cand) => {
                            scope.def.push(Arc::clone(&cand.worker));
                            to_stage.push((k, cand, s.needs_rt));
                        }
                        None => retire_all_members(scope, k, &mut to_restaff),
                    }
                }
            }
            continue;
        }
        let Some(h) = scope.kept.workers.get_mut(&k) else {
            continue;
        };
        let es = scope.kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
        let (obj, retired) = (h.object(), h.retired());
        let (by, use_set) = (&scope.kept.known_by_number, h.of.len() > 1);
        let single = (!use_set)
            .then(|| {
                h.of.first()
                    .and_then(|m| by.get(&m.load_limits.number()).map(|&a| (a, m.pool)))
            })
            .flatten();
        let mut live_pairs = FxHashSet::default();
        let mut expired = ExpiredRefs::default();
        let (mut named, mut first_ref, mut single_live) = (false, None, false);
        for (idx, e) in es.iter_rev_from(es.len()) {
            if scope.batch.dead_ids.contains(&e.2) || !e.3.is_live() {
                record_parkable(&mut expired, (e.0, e.1), &e.3);
                continue;
            }
            if !retired && e.4.as_ptr().cast::<()>() == obj {
                named = true;
            }
            if !named && first_ref.is_none() {
                first_ref = Some((idx, e.0, e.1, e.2, &e.3, &e.4));
            }
            if use_set {
                live_pairs.insert((e.0, e.1));
            } else if single == Some((e.0, e.1)) {
                single_live = true;
            }
        }
        let cand = (!named).then(|| {
            first_ref
                .and_then(|(cursor, eki, ep, lid, l, w)| {
                    l.is_live()
                        .then(|| {
                            w.upgrade().map(|worker| LiveCand {
                                cursor,
                                pool: (eki, ep),
                                list_id: lid,
                                list: l.clone(),
                                worker,
                            })
                        })
                        .flatten()
                })
                .or_else(|| {
                    let skip = (!scope.batch.dead_ids.is_empty()).then_some(&scope.batch.dead_ids);
                    first_ref.and_then(|(cursor, ..)| next_live_before(es, cursor, skip))
                })
        });
        let none = matches!(cand, Some(None));
        if none {
            if let Some((_, eki, ep, _, l, _)) = first_ref {
                record_parkable(&mut expired, (eki, ep), l);
            }
        }
        let is_live = |m: &Member| {
            !none
                && by.get(&m.load_limits.number()).is_some_and(|&a| {
                    if use_set {
                        live_pairs.contains(&(a, m.pool))
                    } else {
                        single_live
                    }
                })
        };
        if !h.of.iter().all(&is_live) {
            let left = h.leaving(&is_live);
            scope.kept.retry.sync_left(k, h, &left);
            for m in left {
                mark_dirty(&mut scope.kept.dirty, k, h.ranks);
                if m.unobservable {
                    unindex_unobservable(&mut scope.kept.unobservable, m.load_limits.number(), k);
                }
                m.since.gone();
                m.load_limits.close(m.pool);
                park_leaving(
                    &mut scope.kept.parked,
                    &scope.batch.expired_lists,
                    k,
                    &h.worker,
                    &m,
                );
                if let Some(&a) = by.get(&m.load_limits.number()) {
                    park_expired_refs(
                        &mut scope.kept.parked,
                        &expired,
                        (a, m.pool),
                        (k, &h.worker, &m),
                    );
                    scope.kept.pending_latches.insert(a);
                    to_restaff.insert((a, m.pool));
                }
            }
        }
        if !h.in_a_pool() {
            if let Some(Some(cand)) = cand {
                scope.def.push(cand.worker);
            }
            retire_empty(scope.kept, k, scope.def);
        } else if let Some(Some(cand)) = cand {
            let needs_rt =
                h.of.iter()
                    .any(|m| m.pool == 0 && m.load_limits.reads_in_flight());
            scope.def.push(Arc::clone(&cand.worker));
            mark_dirty(&mut scope.kept.dirty, k, h.ranks);
            scope.kept.retry.remove(k, Some(h));
            let ds = (&mut scope.kept.expiries, &mut scope.kept.live_deadlines);
            h.invalidate_outgoing(
                k,
                &scope.kept.known_by_number,
                &mut scope.kept.pending_latches,
                ds,
            );
            to_stage.push((k, cand, needs_rt));
        }
    }
    to_restaff.for_each(|(a, pool)| {
        if !scope.batch.pool_set.contains((a, pool)) {
            restaff(
                &scope.kept.known[a],
                a,
                pool,
                scope.unlisted_said,
                scope.reopened,
            );
        }
    });
    to_restaff.clear();
    for (k, cand, needs_rt) in to_stage {
        if scope.reads_capped {
            if !cand.list.is_live() {
                scope.dead_pools.insert(cand.pool);
            }
            scope.retained_dirty.push(k);
            continue;
        }
        if stage_survivor(scope, k, cand, needs_rt) {
            follow_up.push(k);
        } else {
            retire_all_members(scope, k, &mut to_restaff);
        }
    }
    to_restaff.for_each(|(a, pool)| {
        if !scope.batch.pool_set.contains((a, pool)) {
            restaff(
                &scope.kept.known[a],
                a,
                pool,
                scope.unlisted_said,
                scope.reopened,
            );
        }
    });
}

enum Pairs {
    None,
    One((usize, usize)),
    Many(FxHashSet<(usize, usize)>),
}

impl Pairs {
    fn insert(&mut self, pair: (usize, usize)) -> bool {
        match self {
            Self::None => {
                *self = Self::One(pair);
                true
            }
            Self::One(one) if *one == pair => false,
            Self::One(one) => {
                let mut set = FxHashSet::default();
                set.insert(*one);
                set.insert(pair);
                *self = Self::Many(set);
                true
            }
            Self::Many(set) => set.insert(pair),
        }
    }

    fn contains(&self, pair: (usize, usize)) -> bool {
        match self {
            Self::None => false,
            Self::One(one) => *one == pair,
            Self::Many(set) => set.contains(&pair),
        }
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }

    fn for_each(&self, mut f: impl FnMut((usize, usize))) {
        match self {
            Self::None => {}
            Self::One(one) => f(*one),
            Self::Many(set) => {
                for &pair in set {
                    f(pair);
                }
            }
        }
    }

    fn clear(&mut self) {
        *self = Self::None;
    }
}

type Witness = (ListLive, (usize, usize));

struct PruneBatch {
    pools: Vec<(usize, usize)>,
    pool_set: Pairs,
    dead_ids: FxHashSet<u64>,
    dead_keys: FxHashSet<Key>,
    expired_lists: FxHashMap<(u64, usize, Key), Vec<WeakWorkers>>,
    deferred: FxHashMap<Key, Witness>,
    dead_retry_pools: FxHashMap<usize, FxHashSet<(usize, Key)>>,
}

impl PruneBatch {
    fn new() -> Self {
        Self {
            pools: Vec::new(),
            pool_set: Pairs::None,
            dead_ids: FxHashSet::default(),
            dead_keys: FxHashSet::default(),
            expired_lists: FxHashMap::default(),
            deferred: FxHashMap::default(),
            dead_retry_pools: FxHashMap::default(),
        }
    }

    fn is_empty(&self) -> bool {
        self.pools.is_empty()
    }

    fn clear(&mut self) {
        self.pools.clear();
        self.pool_set.clear();
        self.dead_ids.clear();
        self.dead_keys.clear();
        self.expired_lists.clear();
        self.deferred.clear();
        self.dead_retry_pools.clear();
    }
}

struct StagedSurvivor {
    cursor: usize,
    witness_pool: (usize, usize),
    list_id: u64,
    list: ListLive,
    inc: Held,
    rt: Rt,
    needs_rt: bool,
}

struct PruneScope<'a> {
    kept: &'a mut Kept,
    def: &'a mut Vec<Arc<dyn Worker>>,
    reopened: &'a mut bool,
    unlisted_said: &'a mut Pairs,
    batch: PruneBatch,
    dead_pools: Pairs,
    staged: FxHashMap<Key, Option<StagedSurvivor>>,
    staged_order: Vec<Key>,
    staged_live: usize,
    staged_dirty: bool,
    reval_passes: u8,
    reads_capped: bool,
    /// Keys left retired once `reads_capped`; `staffed_into_pools` marks them dirty again after
    /// clearing `kept.dirty`, so the next join or sweep rebinds them.
    retained_dirty: Vec<Key>,
}

impl<'a> PruneScope<'a> {
    fn new(
        kept: &'a mut Kept,
        (def, reopened): (&'a mut Vec<Arc<dyn Worker>>, &'a mut bool),
        unlisted_said: &'a mut Pairs,
    ) -> Self {
        Self {
            kept,
            def,
            reopened,
            unlisted_said,
            batch: PruneBatch::new(),
            dead_pools: Pairs::None,
            staged: FxHashMap::default(),
            staged_order: Vec::new(),
            staged_live: 0,
            staged_dirty: false,
            reval_passes: 0,
            reads_capped: false,
            retained_dirty: Vec::new(),
        }
    }

    fn staged(&self, k: Key) -> Option<&StagedSurvivor> {
        self.staged.get(&k).and_then(Option::as_ref)
    }

    fn take_staged(&mut self, k: Key) -> Option<StagedSurvivor> {
        let taken = self.staged.get_mut(&k).and_then(Option::take);
        if taken.is_some() {
            self.staged_live -= 1;
        }
        taken
    }

    fn drop_staged(&mut self, k: Key) {
        if let Some(old) = self.take_staged(k) {
            if !old.list.is_live() {
                self.dead_pools.insert(old.witness_pool);
            }
            self.def.push(old.inc.worker);
        }
    }

    fn put_staged(&mut self, k: Key, s: StagedSurvivor) {
        match self.staged.entry(k) {
            Entry::Occupied(mut e) => {
                if let Some(old) = e.insert(Some(s)) {
                    self.def.push(old.inc.worker);
                } else {
                    self.staged_live += 1;
                }
            }
            Entry::Vacant(e) => {
                self.staged_order.push(k);
                e.insert(Some(s));
                self.staged_live += 1;
            }
        }
        self.staged_dirty = true;
    }
}

impl Drop for PruneScope<'_> {
    fn drop(&mut self) {
        for (_, s) in self.staged.drain() {
            if let Some(s) = s {
                if !s.list.is_live() {
                    self.dead_pools.insert(s.witness_pool);
                }
                self.def.push(s.inc.worker);
            }
        }
        self.staged_order.clear();
        for (w, wpool) in self.batch.deferred.values() {
            if !w.is_live() {
                self.dead_pools.insert(*wpool);
            }
        }
        let open = !self.batch.is_empty() || !self.dead_pools.is_empty() || self.staged_live != 0;
        if open {
            // Success paths finalize the batch and commit staged survivors first; anything left
            // here means a fallible read unwound.
            debug_assert!(thread::panicking(), "PruneScope dropped with an open batch");
        }
        if open || thread::panicking() {
            self.dead_pools.for_each(|p| {
                if self.batch.pool_set.insert(p) {
                    self.batch.pools.push(p);
                }
            });
            self.dead_pools.clear();
            flush_departed_on_unwind(
                self.kept,
                &mut self.batch,
                (self.def, self.reopened),
                self.unlisted_said,
            );
        }
    }
}

fn apply_leaving_entry(
    kept: &mut Kept,
    k: Key,
    pool_set: &Pairs,
    live_in_pruned: &Pairs,
    expired_lists: &FxHashMap<(u64, usize, Key), Vec<WeakWorkers>>,
    def: &mut Vec<Arc<dyn Worker>>,
) {
    let Some(e) = kept.workers.get_mut(&k) else {
        return;
    };
    let by = &kept.known_by_number;
    let stays = |m: &Member| {
        by.get(&m.load_limits.number()).is_none_or(|&ki| {
            !pool_set.contains((ki, m.pool)) || live_in_pruned.contains((ki, m.pool))
        })
    };
    if !e.of.iter().all(stays) {
        let left = e.leaving(stays);
        kept.retry.sync_left(k, e, &left);
        for m in left {
            mark_dirty(&mut kept.dirty, k, e.ranks);
            if m.unobservable {
                unindex_unobservable(&mut kept.unobservable, m.load_limits.number(), k);
            }
            m.since.gone();
            m.load_limits.close(m.pool);
            park_leaving(&mut kept.parked, expired_lists, k, &e.worker, &m);
            if let Some(&ki) = kept.known_by_number.get(&m.load_limits.number()) {
                kept.pending_latches.insert(ki);
            }
        }
    }
    if !e.in_a_pool() {
        retire_empty(kept, k, def);
    }
}

fn apply_leaving(
    kept: &mut Kept,
    pool_set: &Pairs,
    leaving: Vec<(Key, Pairs)>,
    expired_lists: &FxHashMap<(u64, usize, Key), Vec<WeakWorkers>>,
    def: &mut Vec<Arc<dyn Worker>>,
) {
    for (k, live_in_pruned) in leaving {
        apply_leaving_entry(kept, k, pool_set, &live_in_pruned, expired_lists, def);
    }
}

#[cold]
fn flush_departed_on_unwind(
    kept: &mut Kept,
    batch: &mut PruneBatch,
    (def, reopened): (&mut Vec<Arc<dyn Worker>>, &mut bool),
    unlisted_said: &mut Pairs,
) {
    fn enqueue_known(ki: usize, seen: &mut FxHashSet<usize>, queue: &mut Vec<usize>) {
        #[cfg(test)]
        tests::join_scope::count_unwind_known_probe();
        if seen.insert(ki) {
            queue.push(ki);
        }
    }

    let mut seen_known = FxHashSet::default();
    let mut known_queue = Vec::new();
    for &ki in &kept.pending_latches {
        enqueue_known(ki, &mut seen_known, &mut known_queue);
    }
    for &(ki, _) in &batch.pools {
        enqueue_known(ki, &mut seen_known, &mut known_queue);
    }
    let mut scan_from = 0usize;
    let mut round_keys: FxHashSet<Key> = batch.dead_keys.clone();
    loop {
        while let Some(ki) = known_queue.pop() {
            let required = required_pools(&kept.known[ki].load_limits);
            for (o, lists) in kept.known[ki].lists.iter().enumerate() {
                if required & (1 << o) == 0 || batch.pool_set.contains((ki, o)) {
                    continue;
                }
                if lists
                    .iter()
                    .any(|(id, l, ..)| !l.is_live() && !batch.dead_ids.contains(id))
                {
                    batch.pools.push((ki, o));
                    batch.pool_set.insert((ki, o));
                }
            }
        }
        for &(ki, pool) in &batch.pools[scan_from..] {
            let number = kept.known[ki].load_limits.number();
            for (id, list, _, ks) in kept.known[ki].lists[pool].iter() {
                if !list.is_live() && batch.dead_ids.insert(*id) {
                    let keep_park = list.parkable();
                    for &k in ks {
                        batch.dead_keys.insert(k);
                        round_keys.insert(k);
                        if keep_park {
                            batch
                                .expired_lists
                                .entry((number, pool, k))
                                .or_default()
                                .push(Weak::clone(&list.workers));
                        }
                    }
                }
            }
        }
        scan_from = batch.pools.len();
        for k in round_keys.drain() {
            if batch.deferred.get(&k).is_some_and(|(w, _)| w.is_live()) {
                continue;
            }
            let Some((obj, retired)) = kept.workers.get(&k).map(|h| (h.object(), h.retired()))
            else {
                batch.deferred.remove(&k);
                continue;
            };
            let es = kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
            let (mut live_in_pruned, mut witness) = (Pairs::None, None);
            for (_, &(eki, ep, lid, ref l, ref w)) in es.iter_rev_from(es.len()) {
                if !batch.dead_ids.contains(&lid) && l.is_live() {
                    if !retired && w.as_ptr().cast::<()>() == obj {
                        witness = Some((l.clone(), (eki, ep)));
                        break;
                    }
                    if batch.pool_set.contains((eki, ep)) {
                        live_in_pruned.insert((eki, ep));
                    }
                } else if !batch.dead_ids.contains(&lid)
                    && l.parkable()
                    && batch.pool_set.contains((eki, ep))
                {
                    let number = kept.known[eki].load_limits.number();
                    batch
                        .expired_lists
                        .entry((number, ep, k))
                        .or_default()
                        .push(Weak::clone(&l.workers));
                }
            }
            if let Some(wit) = witness {
                batch.deferred.insert(k, wit);
                continue;
            }
            batch.deferred.remove(&k);
            apply_leaving_entry(
                kept,
                k,
                &batch.pool_set,
                &live_in_pruned,
                &batch.expired_lists,
                def,
            );
            if let Some(entry) = kept.workers.get_mut(&k) {
                mark_dirty(&mut kept.dirty, k, entry.ranks);
                kept.retry.remove(k, Some(entry));
                let ds = (&mut kept.expiries, &mut kept.live_deadlines);
                entry.invalidate_outgoing(k, &kept.known_by_number, &mut kept.pending_latches, ds);
                for m in &entry.of {
                    if let Some(&ki) = kept.known_by_number.get(&m.load_limits.number()) {
                        enqueue_known(ki, &mut seen_known, &mut known_queue);
                    }
                }
            }
        }
        if !known_queue.is_empty() {
            continue;
        }
        if batch.deferred.is_empty() {
            break;
        }
        for (k, (wit, wpool)) in std::mem::take(&mut batch.deferred) {
            if !wit.is_live() {
                if batch.pool_set.insert(wpool) {
                    batch.pools.push(wpool);
                    enqueue_known(wpool.0, &mut seen_known, &mut known_queue);
                } else {
                    let number = kept.known[wpool.0].load_limits.number();
                    for (id, list, _, ks) in kept.known[wpool.0].lists[wpool.1].iter() {
                        if !list.is_live() && batch.dead_ids.insert(*id) {
                            let keep_park = list.parkable();
                            for &dk in ks {
                                batch.dead_keys.insert(dk);
                                round_keys.insert(dk);
                                if keep_park {
                                    batch
                                        .expired_lists
                                        .entry((number, wpool.1, dk))
                                        .or_default()
                                        .push(Weak::clone(&list.workers));
                                }
                            }
                        }
                    }
                }
            }
            let Some((obj, retired)) = kept.workers.get(&k).map(|h| (h.object(), h.retired()))
            else {
                continue;
            };
            let es = kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
            let (mut live_in_pruned, mut named) = (Pairs::None, false);
            for &(eki, ep, lid, ref l, ref w) in es.iter() {
                if !batch.dead_ids.contains(&lid) && l.is_live() {
                    named |= !retired && w.as_ptr().cast::<()>() == obj;
                    if batch.pool_set.contains((eki, ep)) {
                        live_in_pruned.insert((eki, ep));
                    }
                } else if !batch.dead_ids.contains(&lid)
                    && l.parkable()
                    && batch.pool_set.contains((eki, ep))
                {
                    let number = kept.known[eki].load_limits.number();
                    batch
                        .expired_lists
                        .entry((number, ep, k))
                        .or_default()
                        .push(Weak::clone(&l.workers));
                }
            }
            apply_leaving_entry(
                kept,
                k,
                &batch.pool_set,
                &live_in_pruned,
                &batch.expired_lists,
                def,
            );
            if !named {
                if let Some(entry) = kept.workers.get_mut(&k) {
                    mark_dirty(&mut kept.dirty, k, entry.ranks);
                    kept.retry.remove(k, Some(entry));
                    let ds = (&mut kept.expiries, &mut kept.live_deadlines);
                    entry.invalidate_outgoing(
                        k,
                        &kept.known_by_number,
                        &mut kept.pending_latches,
                        ds,
                    );
                    for m in &entry.of {
                        if let Some(&ki) = kept.known_by_number.get(&m.load_limits.number()) {
                            enqueue_known(ki, &mut seen_known, &mut known_queue);
                        }
                    }
                }
            }
        }
        if known_queue.is_empty() && scan_from == batch.pools.len() && round_keys.is_empty() {
            break;
        }
    }
    for &(ki, pool) in &batch.pools {
        restaff(&kept.known[ki], ki, pool, unlisted_said, reopened);
        kept.pending_latches.insert(ki);
    }
    batch.clear();
}

fn commit_staged(
    scope: &mut PruneScope<'_>,
    wake: Option<&InFlightWake>,
    restate_keys: &mut Vec<Key>,
    seen_keys: &mut Option<FxHashSet<Key>>,
) -> bool {
    let mut rebound = false;
    let order = std::mem::take(&mut scope.staged_order);
    for k in order {
        let Some(Some(s)) = scope.staged.remove(&k) else {
            continue;
        };
        scope.staged_live -= 1;
        if let Some(e) = scope.kept.workers.get_mut(&k) {
            mark_dirty(&mut scope.kept.dirty, k, e.ranks);
            if e.filed != s.inc.filed {
                unindex_url(&mut scope.kept.by_url, &e.filed, k);
                index_url(&mut scope.kept.by_url, &s.inc.filed, k);
            }
            let old_v = e.valid_through;
            update_expiry(&mut scope.kept.expiries, k, old_v, 0);
            track_deadline(&mut scope.kept.live_deadlines, old_v, 0);
            let (old, woke) = e.stand_as((s.inc, s.rt), k, wake);
            scope.def.push(old);
            *scope.reopened |= woke;
            scope.kept.retry.remove(k, Some(e));
            sync_unobservable(&mut scope.kept.unobservable, k, e);
            let seen = seen_keys.get_or_insert_with(|| restate_keys.iter().copied().collect());
            if seen.insert(k) {
                restate_keys.push(k);
            }
            rebound = true;
        } else {
            scope.def.push(s.inc.worker);
        }
    }
    scope.staged.clear();
    debug_assert_eq!(scope.staged_live, 0);
    rebound
}

fn prune_batch(
    scope: &mut PruneScope<'_>,
    new_pools: Option<&[(usize, usize)]>,
    follow_up: &mut Vec<Key>,
    may_flush: bool,
) -> bool {
    let finalize = new_pools.is_none();
    let eager_leaving = finalize || may_flush;
    let mut keys = if let Some(pools) = new_pools {
        for &p in pools {
            if scope.batch.pool_set.insert(p) {
                scope.batch.pools.push(p);
            }
        }
        FxHashSet::default()
    } else {
        for (w, wpool) in scope.batch.deferred.values() {
            if !w.is_live() && !scope.batch.pool_set.contains(*wpool) {
                scope.dead_pools.insert(*wpool);
            }
        }
        scope.batch.deferred.keys().copied().collect()
    };
    let (mut unnamed_leaving, mut named_leaving, mut stale_empty) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut to_invalidate = Vec::new();
    let mut to_rebind = Vec::new();
    let mut named_witnesses = Vec::new();
    let mut drop_deferred = Vec::new();
    let mut scan_all = finalize;
    'classify: loop {
        unnamed_leaving.clear();
        named_leaving.clear();
        to_invalidate.clear();
        to_rebind.clear();
        named_witnesses.clear();
        drop_deferred.clear();
        stale_empty.clear();
        let scan_pools = match new_pools {
            Some(pools) if !scan_all => pools,
            _ => scope.batch.pools.as_slice(),
        };
        scan_all = true;
        for &(ki, pool) in scan_pools {
            let number = scope.kept.known[ki].load_limits.number();
            let mut dead_retry = FxHashSet::default();
            for (id, list, _, ks) in scope.kept.known[ki].lists[pool].iter() {
                if !list.is_live() && scope.batch.dead_ids.insert(*id) {
                    let keep_park = list.parkable();
                    for &k in ks {
                        scope.batch.dead_keys.insert(k);
                        keys.insert(k);
                        if keep_park {
                            scope
                                .batch
                                .expired_lists
                                .entry((number, pool, k))
                                .or_default()
                                .push(Weak::clone(&list.workers));
                        }
                        if !finalize && scope.kept.retry.contains(&k) {
                            dead_retry.insert(k);
                        }
                    }
                }
            }
            if !dead_retry.is_empty() {
                for (id, list, _, ks) in scope.kept.known[ki].lists[pool].iter() {
                    if !scope.batch.dead_ids.contains(id) && list.is_live() {
                        for k in ks {
                            dead_retry.remove(k);
                        }
                        if dead_retry.is_empty() {
                            break;
                        }
                    }
                }
                if !dead_retry.is_empty() {
                    let entry = scope.batch.dead_retry_pools.entry(ki).or_default();
                    for k in dead_retry {
                        entry.insert((pool, k));
                    }
                }
            }
        }
        for &k in &keys {
            if !finalize {
                if let Some((w, wpool)) = scope.batch.deferred.get(&k) {
                    if w.is_live() {
                        continue;
                    }
                    if !scope.batch.pool_set.contains(*wpool) {
                        scope.dead_pools.insert(*wpool);
                    }
                }
            }
            let Some(entry) = scope.kept.workers.get(&k) else {
                if scope.batch.deferred.contains_key(&k) {
                    drop_deferred.push(k);
                }
                continue;
            };
            let es = scope.kept.key_lists.get(&k).unwrap_or(&provenance::EMPTY);
            let staged_live = scope
                .staged(k)
                .is_some_and(|s| !scope.batch.dead_ids.contains(&s.list_id) && s.list.is_live());
            let (obj, retired) = (entry.object(), entry.retired());
            let (mut live_in_pruned, mut witness, mut newest_ref) = (Pairs::None, None, None);
            for (idx, &(eki, ep, lid, ref l, ref w)) in es.iter_rev_from(es.len()) {
                if scope.batch.dead_ids.contains(&lid) {
                    continue;
                }
                let in_pruned = scope.batch.pool_set.contains((eki, ep));
                if l.is_live() {
                    if !staged_live
                        && !retired
                        && witness.is_none()
                        && w.as_ptr().cast::<()>() == obj
                    {
                        witness = Some((l, (eki, ep)));
                        if !eager_leaving {
                            break;
                        }
                    }
                    if !staged_live && newest_ref.is_none() {
                        newest_ref = Some((idx, eki, ep, lid, l, w));
                    }
                    if in_pruned {
                        live_in_pruned.insert((eki, ep));
                    }
                } else if in_pruned {
                    debug_assert!(scope.kept.known[eki].lists[ep]
                        .iter()
                        .any(|(id, ..)| *id == lid));
                    continue 'classify;
                }
            }
            if let Some((l, wpool)) = witness {
                if eager_leaving {
                    let by = &scope.kept.known_by_number;
                    let any_leaves = entry.of.iter().any(|m| {
                        by.get(&m.load_limits.number()).is_some_and(|&ki| {
                            scope.batch.pool_set.contains((ki, m.pool))
                                && !live_in_pruned.contains((ki, m.pool))
                        })
                    });
                    if any_leaves {
                        named_leaving.push((k, live_in_pruned));
                    }
                }
                named_witnesses.push((k, (l.clone(), wpool)));
                continue;
            }
            if scope.batch.deferred.contains_key(&k) {
                drop_deferred.push(k);
            }
            let by = &scope.kept.known_by_number;
            let stays = |m: &Member| {
                by.get(&m.load_limits.number()).is_none_or(|&ki| {
                    !scope.batch.pool_set.contains((ki, m.pool))
                        || live_in_pruned.contains((ki, m.pool))
                })
            };
            let (mut any_leaves, mut any_stays) = (false, false);
            for m in &entry.of {
                if stays(m) {
                    any_stays = true;
                } else {
                    any_leaves = true;
                }
            }
            if any_stays && !staged_live {
                let live_cand = newest_ref
                    .and_then(|(cursor, eki, ep, lid, l, w)| {
                        l.is_live()
                            .then(|| {
                                w.upgrade().map(|worker| LiveCand {
                                    cursor,
                                    pool: (eki, ep),
                                    list_id: lid,
                                    list: l.clone(),
                                    worker,
                                })
                            })
                            .flatten()
                    })
                    .or_else(|| {
                        newest_ref.and_then(|(cursor, ..)| {
                            next_live_before(es, cursor, Some(&scope.batch.dead_ids))
                        })
                    });
                match live_cand {
                    Some(cand) => {
                        let needs_rt = entry
                            .of
                            .iter()
                            .any(|m| stays(m) && m.pool == 0 && m.load_limits.reads_in_flight());
                        scope.def.push(Arc::clone(&cand.worker));
                        to_rebind.push((k, cand, needs_rt));
                    }
                    None if !live_in_pruned.is_empty() => continue 'classify,
                    None => stale_empty.push(k),
                }
                to_invalidate.push(k);
            }
            if any_leaves {
                unnamed_leaving.push((k, live_in_pruned));
            }
        }
        break;
    }
    for (k, live_in_pruned) in unnamed_leaving {
        apply_leaving_entry(
            scope.kept,
            k,
            &scope.batch.pool_set,
            &live_in_pruned,
            &scope.batch.expired_lists,
            scope.def,
        );
        if !scope.kept.workers.contains_key(&k) {
            scope.drop_staged(k);
        }
    }
    for k in to_invalidate {
        scope.drop_staged(k);
        if let Some(entry) = scope.kept.workers.get_mut(&k) {
            mark_dirty(&mut scope.kept.dirty, k, entry.ranks);
            scope.kept.retry.remove(k, Some(entry));
            let ds = (&mut scope.kept.expiries, &mut scope.kept.live_deadlines);
            entry.invalidate_outgoing(
                k,
                &scope.kept.known_by_number,
                &mut scope.kept.pending_latches,
                ds,
            );
        }
    }
    let mut to_restaff = Pairs::None;
    for k in stale_empty {
        retire_all_members(scope, k, &mut to_restaff);
    }
    let (mut did_read, mut re_staged) = (false, false);
    for (k, cand, needs_rt) in to_rebind {
        if !scope.kept.workers.contains_key(&k) {
            continue;
        }
        if scope.reads_capped {
            if !cand.list.is_live() {
                scope.dead_pools.insert(cand.pool);
            }
            scope.retained_dirty.push(k);
            follow_up.push(k);
            continue;
        }
        re_staged |= scope.staged.contains_key(&k);
        did_read = true;
        if stage_survivor(scope, k, cand, needs_rt) {
            follow_up.push(k);
        } else {
            retire_all_members(scope, k, &mut to_restaff);
        }
    }
    if did_read && (finalize || re_staged) {
        scope.reval_passes = scope.reval_passes.saturating_add(1);
        if scope.reval_passes >= MAX_REVAL_PASSES {
            scope.reads_capped = true;
        }
    }
    to_restaff.for_each(|(a, pool)| {
        if !scope.batch.pool_set.contains((a, pool)) {
            restaff(
                &scope.kept.known[a],
                a,
                pool,
                scope.unlisted_said,
                scope.reopened,
            );
        }
    });
    let can_flush = !did_read && scope.dead_pools.is_empty() && follow_up.is_empty();
    let flush = can_flush && eager_leaving;
    if flush {
        for &(ki, pool) in &scope.batch.pools {
            scope.kept.known[ki].lists[pool].retain(|(id, ..)| !scope.batch.dead_ids.contains(id));
        }
        drop_key_refs(
            &mut scope.kept.key_lists,
            &scope.batch.dead_keys,
            &scope.batch.dead_ids,
        );
        if !named_leaving.is_empty() {
            apply_leaving(
                scope.kept,
                &scope.batch.pool_set,
                named_leaving,
                &scope.batch.expired_lists,
                scope.def,
            );
        }
        for &(ki, pool) in &scope.batch.pools {
            restaff(
                &scope.kept.known[ki],
                ki,
                pool,
                scope.unlisted_said,
                scope.reopened,
            );
            scope.kept.pending_latches.insert(ki);
        }
        scope.batch.clear();
        return true;
    }
    for k in drop_deferred {
        scope.batch.deferred.remove(&k);
    }
    for (k, wit) in named_witnesses {
        scope.batch.deferred.insert(k, wit);
    }
    false
}

fn expand_and_prune_affected(
    kept: &mut Kept,
    (known_idx, joined): (usize, u8),
    restate_keys: &mut Vec<Key>,
    wake: Option<&InFlightWake>,
    deferred: (&mut Vec<Arc<dyn Worker>>, &mut bool),
    unlisted_said: &mut Pairs,
) -> (bool, Vec<Key>) {
    restate_keys.sort_unstable();
    restate_keys.dedup();
    let mut seen_keys: Option<FxHashSet<Key>> = None;
    let mut seen_prune = FxHashSet::default();
    let mut prune_worklist = Vec::new();
    let mut seen_retry = FxHashSet::default();
    let mut retry_worklist = Vec::new();
    let mut touched_pools = Pairs::None;
    let mut touched_worklist = Vec::new();
    let retry_non_empty = !kept.retry.is_empty();

    let push_known = |ki: usize,
                      known: &[Known],
                      seen_prune: &mut FxHashSet<usize>,
                      prune_worklist: &mut Vec<usize>,
                      seen_retry: &mut FxHashSet<u64>,
                      retry_worklist: &mut Vec<u64>| {
        let Some(k) = known.get(ki) else {
            return;
        };
        let mask = required_pools(&k.load_limits);
        let unpruned = if ki == known_idx {
            mask & !joined
        } else {
            mask
        };
        if unpruned != 0 && seen_prune.insert(ki) {
            prune_worklist.push(ki);
        }
        if retry_non_empty {
            let num = k.load_limits.number();
            if seen_retry.insert(num) {
                retry_worklist.push(num);
            }
        }
    };

    push_known(
        known_idx,
        &kept.known,
        &mut seen_prune,
        &mut prune_worklist,
        &mut seen_retry,
        &mut retry_worklist,
    );
    for &ki in &kept.pending_latches {
        push_known(
            ki,
            &kept.known,
            &mut seen_prune,
            &mut prune_worklist,
            &mut seen_retry,
            &mut retry_worklist,
        );
    }

    let (mut expanded, mut reconciled) = (0usize, 0usize);
    let mut pools = Vec::new();
    let mut follow_up = Vec::new();
    let mut scope = PruneScope::new(kept, deferred, unlisted_said);
    for o in 0..POOLS {
        if joined & (1 << o) != 0
            && scope.kept.known[known_idx].lists[o]
                .iter()
                .any(|(_, l, ..)| !l.is_live())
        {
            scope.dead_pools.insert((known_idx, o));
        }
    }

    let has_new_dead = |known: &[Known], dead_ids: &FxHashSet<u64>, (ki, o): (usize, usize)| {
        known[ki].lists[o]
            .iter()
            .any(|(id, l, ..)| !l.is_live() && !dead_ids.contains(id))
    };

    loop {
        while expanded < restate_keys.len() {
            let k = restate_keys[expanded];
            expanded += 1;
            #[cfg(test)]
            tests::join_scope::count_scope_key_visit();
            if let Some(h) = scope.kept.workers.get(&k) {
                for m in &h.of {
                    let num = m.load_limits.number();
                    if let Some(&ki) = scope.kept.known_by_number.get(&num) {
                        if touched_pools.insert((ki, m.pool))
                            && !(ki == known_idx && joined & (1 << m.pool) != 0)
                        {
                            touched_worklist.push((ki, m.pool));
                        }
                        push_known(
                            ki,
                            &scope.kept.known,
                            &mut seen_prune,
                            &mut prune_worklist,
                            &mut seen_retry,
                            &mut retry_worklist,
                        );
                    } else if retry_non_empty && seen_retry.insert(num) {
                        retry_worklist.push(num);
                    }
                }
            }
        }

        if reconciled < restate_keys.len() {
            follow_up.clear();
            reconcile_keys(&mut scope, &restate_keys[reconciled..], &mut follow_up);
            reconciled = restate_keys.len();
            for k in follow_up.drain(..) {
                let seen = seen_keys.get_or_insert_with(|| restate_keys.iter().copied().collect());
                if seen.insert(k) {
                    restate_keys.push(k);
                }
            }
        }

        scope.dead_pools.for_each(|(ki, _)| {
            push_known(
                ki,
                &scope.kept.known,
                &mut seen_prune,
                &mut prune_worklist,
                &mut seen_retry,
                &mut retry_worklist,
            );
        });

        pools.clear();
        let mut pool_dedup = Pairs::None;
        let mut enqueue = |p: (usize, usize), pools: &mut Vec<(usize, usize)>| {
            if pool_dedup.insert(p) && has_new_dead(&scope.kept.known, &scope.batch.dead_ids, p) {
                pools.push(p);
            }
        };
        scope.dead_pools.for_each(|p| enqueue(p, &mut pools));
        scope.dead_pools.clear();
        while let Some(ki) = prune_worklist.pop() {
            let required = required_pools(&scope.kept.known[ki].load_limits);
            for o in 0..scope.kept.known[ki].lists.len() {
                if required & (1 << o) == 0 || (ki == known_idx && joined & (1 << o) != 0) {
                    continue;
                }
                enqueue((ki, o), &mut pools);
            }
        }
        while let Some(p) = touched_worklist.pop() {
            enqueue(p, &mut pools);
        }
        if !pools.is_empty() {
            follow_up.clear();
            let may_flush = scope.batch.is_empty()
                && expanded == restate_keys.len()
                && (scope.kept.retry.is_empty() || retry_worklist.is_empty())
                && scope.staged_live == 0
                && !scope.staged_dirty;
            prune_batch(&mut scope, Some(&pools), &mut follow_up, may_flush);
            for k in follow_up.drain(..) {
                let seen = seen_keys.get_or_insert_with(|| restate_keys.iter().copied().collect());
                if seen.insert(k) {
                    restate_keys.push(k);
                }
            }
            continue;
        }
        if expanded < restate_keys.len() {
            continue;
        }

        if scope.kept.retry.is_empty() {
            retry_worklist.clear();
        } else if !retry_worklist.is_empty() {
            while let Some(num) = retry_worklist.pop() {
                let Some(keys) = scope.kept.retry.for_limits(num) else {
                    continue;
                };
                let ki = scope.kept.known_by_number.get(&num).copied();
                let dead_for_ki = ki.and_then(|i| scope.batch.dead_retry_pools.get(&i));
                let mut live_in_pool: [Option<FxHashSet<Key>>; POOLS] = Default::default();
                for &k in keys {
                    if let (Some(i), Some(dead)) = (ki, dead_for_ki) {
                        if (0..POOLS).any(|p| dead.contains(&(p, k))) {
                            let still_live = (0..POOLS).any(|o| {
                                if dead.contains(&(o, k)) {
                                    return false;
                                }
                                let lists = &scope.kept.known[i].lists[o];
                                if lists.is_empty() {
                                    return false;
                                }
                                live_in_pool[o]
                                    .get_or_insert_with(|| {
                                        let mut set = FxHashSet::default();
                                        for (id, l, _, ks) in lists.iter() {
                                            if !scope.batch.dead_ids.contains(id) && l.is_live() {
                                                set.extend(ks.iter().copied());
                                            }
                                        }
                                        set
                                    })
                                    .contains(&k)
                            });
                            if !still_live {
                                continue;
                            }
                        }
                    }
                    #[cfg(test)]
                    tests::join_scope::count_pending_retry_probe();
                    let seen =
                        seen_keys.get_or_insert_with(|| restate_keys.iter().copied().collect());
                    if seen.insert(k) {
                        restate_keys.push(k);
                    }
                }
            }
            if expanded < restate_keys.len() {
                continue;
            }
        }

        if scope.staged_live != 0 {
            follow_up.clear();
            let reval = revalidate_staged(&mut scope, &mut follow_up);
            for k in follow_up.drain(..) {
                let seen = seen_keys.get_or_insert_with(|| restate_keys.iter().copied().collect());
                if seen.insert(k) {
                    restate_keys.push(k);
                }
            }
            if reval {
                continue;
            }
        }
        if scope.staged_dirty {
            if scope.staged_live != 0 && reconcile_staged_memberships(&mut scope) {
                continue;
            }
            scope.staged_dirty = false;
            let check_pool = |p: (usize, usize), scope: &mut PruneScope<'_>| {
                if !scope.batch.pool_set.contains(p)
                    && !scope.dead_pools.contains(p)
                    && has_new_dead(&scope.kept.known, &scope.batch.dead_ids, p)
                {
                    scope.dead_pools.insert(p);
                }
            };
            for o in 0..POOLS {
                if joined & (1 << o) != 0 {
                    check_pool((known_idx, o), &mut scope);
                }
            }
            touched_pools.for_each(|p| check_pool(p, &mut scope));
            for &ki in &seen_prune {
                let required = required_pools(&scope.kept.known[ki].load_limits);
                for o in 0..scope.kept.known[ki].lists.len() {
                    if required & (1 << o) != 0 {
                        check_pool((ki, o), &mut scope);
                    }
                }
            }
            if !scope.dead_pools.is_empty() {
                continue;
            }
        }

        if !scope.batch.is_empty() {
            follow_up.clear();
            let flushed = prune_batch(&mut scope, None, &mut follow_up, false);
            for k in follow_up.drain(..) {
                let seen = seen_keys.get_or_insert_with(|| restate_keys.iter().copied().collect());
                if seen.insert(k) {
                    restate_keys.push(k);
                }
            }
            if !flushed || expanded < restate_keys.len() || !scope.dead_pools.is_empty() {
                continue;
            }
        }
        break;
    }

    let rebound = commit_staged(&mut scope, wake, restate_keys, &mut seen_keys);
    let retained_dirty = std::mem::take(&mut scope.retained_dirty);
    (rebound, retained_dirty)
}

fn mark_dirty(dirty: &mut FxHashMap<Key, u16>, key: Key, ranks: u16) {
    let span = dirty.entry(key).or_insert(0);
    *span = (*span).max(ranks);
}

/// Pinned `(id, r)` members precede the wide `(id, 0)` members covering `r`, so lookups prefer
/// them. A member sharing any rank gets `memberships > 1`, so its booked sends reach the others.
fn sync_senders(
    workers: &mut FxHashMap<Key, Held>,
    senders: &ArcSwap<Senders>,
    dirty: &FxHashMap<Key, u16>,
) {
    fn live(ws: &FxHashMap<Key, Held>, k: Key) -> Option<&Held> {
        #[cfg(test)]
        tests::count_sender_probe();
        ws.get(&k).filter(|h| h.in_a_pool())
    }
    let pack = |h: &Held| -> Arc<[_]> { h.of.iter().map(|m| Arc::clone(&m.since)).collect() };
    let prev = senders.load();
    let mut next = Senders::clone(&prev);
    for (&(id, first), &old_span) in dirty {
        let wide = live(workers, (id, 0));
        let w_ranks = wide.map_or(0, |h| h.ranks);
        if first != 0 && dirty.get(&(id, 0)).is_some_and(|&s| first < s.max(w_ranks)) {
            continue;
        }
        let entry = if first == 0 {
            wide
        } else {
            live(workers, (id, first))
        };
        let span = old_span.max(entry.map_or(0, |h| h.ranks));
        debug_assert!(first == 0 || span <= 1);
        let pools = wide.filter(|_| first == 0).map(pack);
        let (mut overlaps, mut delta) = (0u16, 0i16);
        for rank in first..first.saturating_add(span) {
            let pinned = match rank {
                0 => None,
                r if r == first => entry,
                r => live(workers, (id, r)),
            };
            let covering = wide.filter(|h| rank < h.ranks);
            if let Some(w) = covering.filter(|_| first != 0) {
                let was = prev.get(&(id, rank)).is_some_and(|m| m.len() > w.of.len());
                delta += i16::from(pinned.is_some()) - i16::from(was);
            }
            match (pinned, covering) {
                (Some(p), Some(w)) => {
                    overlaps += 1;
                    let both = p.of.iter().chain(&w.of);
                    let both: Arc<[_]> = both.map(|m| Arc::clone(&m.since)).collect();
                    p.set_memberships(both.len());
                    next.insert((id, rank), both);
                }
                (Some(p), None) => {
                    p.set_memberships(p.of.len());
                    next.insert((id, rank), pack(p));
                }
                (None, Some(w)) => {
                    let packed = pools.as_ref().or_else(|| prev.get(&(id, 0)));
                    next.insert((id, rank), packed.map_or_else(|| pack(w), Arc::clone));
                }
                (None, None) => next.remove(&(id, rank)),
            }
        }
        if wide.is_none_or(|w| first >= w.ranks) || (first != 0 && delta == 0) {
            continue;
        }
        #[cfg(test)]
        tests::count_sender_probe();
        if let Some(w) = workers.get_mut(&(id, 0)) {
            debug_assert!(first == 0 || delta >= 0 || w.overlapped >= delta.unsigned_abs());
            w.overlapped = if first == 0 {
                overlaps
            } else {
                w.overlapped.saturating_add_signed(delta)
            };
            w.set_memberships(w.of.len() + usize::from(w.of.len() == 1 && w.overlapped > 0));
        }
    }
    senders.store(Arc::new(next));
}

pub(crate) type JoinList<'a> = (
    &'a Workers,
    Option<&'a Arc<()>>,
    &'a [WorkerId],
    Option<&'a [u32]>,
    u64,
);

pub(crate) type PoolJoin<'a> = (usize, JoinList<'a>);

enum Update {
    Publication,
    /// A named value aged out: restate those workers alone.
    Refresh,
    Sweep,
}

type Senders = table::PersistentMap<Key, Arc<[Arc<Since>]>>;
type ListedSet = table::PersistentMap<WorkerId, ()>;

const SMALL_ROOMS: usize = 8;

#[derive(Debug, Default)]
enum KnownRooms {
    #[default]
    Empty,
    Single(Arc<str>, Arc<LoadLimits>),
    Small(Box<[(Arc<str>, Arc<LoadLimits>)]>),
    Map(table::PersistentMap<Arc<str>, Arc<LoadLimits>>),
}

impl KnownRooms {
    #[inline(always)]
    fn get(&self, model: &str) -> Option<&Arc<LoadLimits>> {
        match self {
            Self::Empty => None,
            Self::Single(name, lim) => (&**name == model).then_some(lim),
            Self::Small(entries) => entries
                .iter()
                .find(|(name, _)| &**name == model)
                .map(|(_, lim)| lim),
            Self::Map(map) => map.get(model),
        }
    }

    fn with(&self, model: Arc<str>, load_limits: Arc<LoadLimits>) -> Self {
        debug_assert!(self.get(&model).is_none());
        match self {
            Self::Empty => Self::Single(model, load_limits),
            Self::Single(name, lim) => Self::Small(Box::from([
                (Arc::clone(name), Arc::clone(lim)),
                (model, load_limits),
            ])),
            Self::Small(entries) if entries.len() < SMALL_ROOMS => Self::Small(
                entries
                    .iter()
                    .cloned()
                    .chain([(model, load_limits)])
                    .collect(),
            ),
            Self::Small(entries) => {
                let mut map = table::PersistentMap::default();
                for (name, lim) in entries.iter().cloned() {
                    map.insert(name, lim);
                }
                map.insert(model, load_limits);
                Self::Map(map)
            }
            Self::Map(map) => {
                let mut next = map.clone();
                next.insert(model, load_limits);
                Self::Map(next)
            }
        }
    }
}

#[derive(Debug)]
struct Admission {
    name: Box<str>,
    bands: (i32, i32),
    rules: Arc<[LoadLimitRule]>,
    hold: Hold,
    part: AtomicU64,
    counts: ArcSwap<Counts>,
    /// Rooms by model, read without a lock; written only under `Admitted::kept`.
    rooms: ArcSwap<KnownRooms>,
}

impl Admission {
    fn sizes_prompts(&self) -> bool {
        (self.hold.enforce && self.hold.entries.by_size())
            || self
                .rules
                .iter()
                .any(|r| r.terms.sizes_sends() || r.left.is_some() || r.request_terms.prompt != 0.0)
    }
}

#[derive(Debug)]
struct Limited {
    name: Box<str>,
    limits: Box<[Limit]>,
    enforces: bool,
    trues: bool,
    by_kind: bool,
    estimates: bool,
}

#[derive(Debug)]
pub(crate) struct Admitted {
    admissions: Vec<Admission>,
    of_binding: Vec<Option<usize>>,
    limited: Vec<Limited>,
    limited_of_binding: Vec<Option<usize>>,
    trues: bool,
    valid_through: AtomicU64,
    senders: ArcSwap<Senders>,
    kept: Mutex<Kept>,
    generation: u64,
    active: OnceLock<Arc<booked::ActiveBookings>>,
    /// By request key until lease end, keep the booked part and the amount charged.
    bookings: booked::LazyBookings,
    columns: Box<[SignalColumn]>,
    untold: Vec<(usize, Arc<DispatchCredit>)>,
    sized: bool,
    reads_sends: bool,
    takes_ends: bool,
    reads_in_flight: bool,
    reads_window: bool,
    listed: ArcSwap<ListedSet>,
    /// Publish additions before advancing this generation and both before reading send counts.
    /// A reader of the previous generation placed before entry. Removals leave it unchanged.
    listed_born: AtomicU64,
    keeps: bool,
    hears_no_report: AtomicBool,
    alone: bool,
    follows: bool,
    /// Zero until the first positive count. Publish last so [`Self::awaits_hosts`] sees the
    /// turn's other writes when it observes the count.
    hosts: AtomicU32,
    first: OnceLock<FirstPass>,
    waits: (AtomicU64, AtomicU64),
    turning: Mutex<()>,
    owes: Arc<(AtomicBool, AtomicI32)>,
    in_flight_wake: OnceLock<InFlightWake>,
}

impl Drop for Admitted {
    fn drop(&mut self) {
        if let Some(bookings) = self.bookings.get().filter(|b| Arc::strong_count(b) > 1) {
            bookings.clear_auxiliary();
        }
    }
}

impl Admitted {
    pub(crate) fn new(bindings: usize) -> Self {
        Self {
            admissions: Vec::new(),
            of_binding: vec![None; bindings],
            limited: Vec::new(),
            limited_of_binding: vec![None; bindings],
            trues: false,
            valid_through: AtomicU64::new(u64::MAX),
            senders: ArcSwap::default(),
            kept: Mutex::default(),
            generation: 0,
            active: OnceLock::new(),
            bookings: booked::LazyBookings::default(),
            columns: Box::default(),
            untold: Vec::new(),
            sized: false,
            reads_sends: false,
            takes_ends: false,
            reads_in_flight: false,
            reads_window: false,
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

    pub(crate) fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }
    pub(crate) fn share_active(&self, active: Arc<booked::ActiveBookings>) {
        let shared = self.active.set(active).is_ok();
        debug_assert!(shared, "shared once");
    }

    pub(crate) fn bookings(&self) -> &booked::Bookings {
        self.bookings.table()
    }

    pub(in crate::engine) fn shared_bookings(&self) -> Arc<booked::Bookings> {
        Arc::clone(self.bookings.table())
    }

    pub(crate) fn share_in_flight_wake(&self, id: usize, wake: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.in_flight_wake.set(InFlightWake { id, wake });
    }

    pub(crate) const fn sized(&self) -> bool {
        self.sized
    }

    pub(crate) const fn reads_sends(&self) -> bool {
        self.reads_sends
    }

    pub(crate) const fn reads_in_flight(&self) -> bool {
        self.reads_in_flight
    }

    /// A cached negative [`Self::lists_one`] needs the same generation. A cached positive
    /// needs no check. Read and increment with sequential consistency.
    #[inline]
    pub(crate) fn listed_born(&self) -> u64 {
        self.listed_born.load(SeqCst)
    }

    pub(crate) fn lists_one(&self, ids: &[WorkerId]) -> bool {
        let listed = self.listed.load();
        ids.iter().any(|id| listed.contains(id))
    }

    /// Callers hold the restate lock. Only new IDs advance [`Self::listed_born`].
    fn list(&self, ids: impl Iterator<Item = WorkerId>) {
        let listed = self.listed.load_full();
        let new: Vec<WorkerId> = ids.filter(|id| !listed.contains(id)).collect();
        if new.is_empty() {
            return;
        }
        let mut next = ListedSet::clone(&listed);
        new.into_iter().for_each(|id| next.insert(id, ()));
        self.relist(next);
    }

    fn relist(&self, next: ListedSet) {
        self.listed.store(Arc::new(next));
        self.listed_born.fetch_add(1, SeqCst);
    }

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

    pub(crate) fn takes_estimates(&self) -> bool {
        self.limited.iter().any(|limited| limited.estimates)
    }

    pub(crate) fn estimates_at(&self, place: usize) -> bool {
        let limited = self.limited.get(place);
        limited.is_some_and(|limited| limited.estimates)
    }

    pub(crate) fn limited_of(&self, at: u32) -> Option<(&[Limit], bool, &str)> {
        let limited = self.limited_of_binding.get(at as usize).copied();
        let limited = limited.flatten().and_then(|at| self.limited.get(at))?;
        Some((&limited.limits, limited.enforces, &limited.name))
    }

    pub(crate) fn limits_of(&self, at: u32) -> &[Limit] {
        self.limited_of(at).map_or(&[], |(limits, ..)| limits)
    }

    pub(crate) fn limited_place_of(&self, at: u32) -> Option<usize> {
        self.limited_of_binding.get(at as usize).copied().flatten()
    }

    pub(crate) fn trued_at(&self, place: usize) -> (&[Limit], bool) {
        match self.limited.get(place) {
            Some(limited) => (&limited.limits, limited.by_kind),
            None => (&[], false),
        }
    }

    pub(crate) fn kept_of(&self, at: u32) -> Option<(&[Limit], bool, Option<usize>)> {
        let place = self.limited_place_of(at)?;
        let limited = self.limited.get(place)?;
        let kept = limited.trues.then_some(place);
        Some((&limited.limits, limited.enforces, kept))
    }

    pub(crate) const fn trues_up(&self) -> bool {
        self.trues
    }

    pub(crate) fn trues_at(&self, at: u32) -> bool {
        let limited = self.limited_place_of(at);
        let limited = limited.and_then(|place| self.limited.get(place));
        limited.is_some_and(|limited| limited.trues)
    }

    pub(crate) fn sized_at(&self, at: u32) -> bool {
        let named = self.of_binding(at);
        let of = named.and_then(|admission| self.admissions.get(admission));
        of.is_some_and(|of| of.rules.iter().any(|rule| rule.left.is_some()))
    }

    pub(crate) fn named_at(&self, at: u32) -> bool {
        self.of_binding(at).is_some() || !self.limits_of(at).is_empty()
    }

    pub(crate) fn has_load_limits(&self) -> bool {
        !self.admissions.is_empty()
    }

    pub(crate) fn reads(&self, count: &Arc<DispatchCredit>) -> bool {
        let mut rules = self.admissions.iter().flat_map(|of| &*of.rules);
        let reads = |sent: &Arc<DispatchCredit>| Arc::ptr_eq(sent, count);
        rules.any(|rule| rule.sent.as_ref().is_some_and(reads))
    }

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

    pub(crate) fn has_limits(&self) -> bool {
        !self.limited.is_empty()
    }

    pub(crate) fn reads_encoders(&self) -> bool {
        let mut rules = self.admissions.iter().flat_map(|of| &*of.rules);
        rules.any(|rule| rule.pool == LoadLimits::ENCODERS)
    }

    pub(crate) fn admission_reads_encoders(&self, admission: usize) -> bool {
        self.admissions.get(admission).is_some_and(|of| {
            of.rules
                .iter()
                .any(|rule| rule.pool == LoadLimits::ENCODERS)
        })
    }

    pub(crate) fn limits_by_tenant(&self) -> bool {
        let mut limits = self.limited.iter().flat_map(|limited| &*limited.limits);
        limits.any(|limit| limit.by() == RateLimitBy::Tenant)
    }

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
        self.takes_ends |= rules
            .iter()
            .any(|r| r.reads_dispatch_credits() && r.counts_take_ends());
        self.reads_in_flight |= rules.iter().any(|rule| rule.terms.in_flight != 0.0);
        self.reads_window |= rules
            .iter()
            .any(|rule| matches!(rule.capacity, Some(OwnLimit::RunningWindow)));
        let ends = |r: &LoadLimitRule| r.reads_dispatch_credits() && r.counts_take_ends();
        if rules.iter().any(|r| r.reads_request() && ends(r)) {
            self.owes.1.fetch_add(1, SeqCst);
        }
        self.keeps |= bands.0 <= bands.1 && hold.keeps();
        self.follows |= hold.follows();
        self.admissions.push(Admission {
            name: name.into(),
            bands,
            rules: rules.into(),
            hold,
            part: AtomicU64::new(Hold::FOLLOWS.to_bits()),
            counts: ArcSwap::default(),
            rooms: ArcSwap::default(),
        });
    }

    pub(crate) fn name_signals(&mut self, columns: &[SignalColumn]) {
        self.columns = columns.into();
    }

    pub(crate) fn of_binding(&self, at: u32) -> Option<usize> {
        *self.of_binding.get(at as usize)?
    }

    pub(crate) fn needs(&self) -> (bool, bool) {
        let sizes = self.admissions.iter().any(Admission::sizes_prompts);
        (self.has_load_limits(), sizes || self.trues)
    }

    pub(crate) fn sizes_prompts_at(&self, at: u32) -> bool {
        let load = self
            .of_binding(at)
            .and_then(|admission| self.admissions.get(admission))
            .is_some_and(Admission::sizes_prompts);
        load || self.trues_at(at)
    }

    #[cfg(feature = "follower")]
    pub(crate) fn held_wait(&self, admission: usize, priority: i32) -> Option<Duration> {
        let of = self.admissions.get(admission)?;
        let holds = of.hold.enforce && of.bands.0 <= priority && priority <= of.bands.1;
        let own = of.hold.entries.of_band(priority);
        let wait = own.map_or(of.hold.queue_timeout_ms, |entry| entry.queue_timeout_ms);
        holds.then(|| Duration::from_millis(wait.into()))
    }

    #[cfg(feature = "follower")]
    pub(crate) fn hold_of(&self, admission: usize) -> Option<(&str, Hold)> {
        let of = self.admissions.get(admission)?;
        Some((&*of.name, of.hold))
    }

    #[cfg(feature = "follower")]
    pub(crate) fn judged(&self, admission: usize, priority: i32, judged: Judged) {
        if let Some(of) = self.admissions.get(admission) {
            of.counts.load().count(priority, judged);
        }
    }

    pub(crate) fn hear_no_report(&self) {
        let mut kept = self.kept.lock();
        if self.hears_no_report.swap(true, Relaxed) {
            return;
        }
        for known in &kept.known {
            known.load_limits.hear_no_report();
        }
        let Kept {
            workers,
            expiries,
            live_deadlines,
            last_cursor,
            ..
        } = &mut *kept;
        expiries.clear();
        live_deadlines.clear();
        let mut due = 0u32;
        for (&key, held) in workers.iter_mut() {
            held.forget_report();
            if held.all_retired() {
                held.valid_through = u64::MAX;
            } else {
                held.valid_through = 0;
                expiries.insert((0, key));
                due = due.saturating_add(1);
            }
        }
        if due != 0 {
            live_deadlines.insert(0, due);
        }
        *last_cursor = LoadCursor::default();
        self.valid_through.store(0, Release);
    }

    pub(crate) fn schedules(&self, admission: usize) -> bool {
        self.admissions
            .get(admission)
            .is_some_and(|of| of.bands.0 <= of.bands.1)
    }

    pub(crate) fn queues_requests(&self) -> bool {
        (0..self.admissions.len()).any(|admission| self.schedules(admission))
    }

    pub(crate) fn load_limits(&self, admission: usize, model: &str) -> Option<Arc<LoadLimits>> {
        let of = self.admissions.get(admission)?;
        if let Some(load_limits) = of.rooms.load().get(model) {
            return Some(Arc::clone(load_limits));
        }
        Some(self.create_load_limits(admission, of, model))
    }

    #[cold]
    #[inline(never)]
    fn create_load_limits(&self, admission: usize, of: &Admission, model: &str) -> Arc<LoadLimits> {
        let mut kept = self.kept.lock();
        let current = of.rooms.load();
        if let Some(load_limits) = current.get(model) {
            return Arc::clone(load_limits);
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
        // Set before the first restate so report-dependent limits emit no edges here.
        if self.hears_no_report.load(Relaxed) {
            load_limits.hear_no_report();
        }
        // Hold the same lock as `turn` from reading the share through insertion.
        if of.hold.follows() {
            load_limits.share_among(of.part.load(Relaxed));
        }
        let model: Arc<str> = Arc::from(model);
        let next = Arc::new(current.with(Arc::clone(&model), Arc::clone(&load_limits)));
        drop(current);
        let said = vec![edges::Said::default(); of.rules.len()].into();
        let idx = kept.known.len();
        kept.known_by_number.insert(load_limits.number(), idx);
        kept.known.push(Known {
            admission,
            model,
            load_limits: Arc::clone(&load_limits),
            lists: Default::default(),
            said,
        });
        // Publish last so lock-free readers see a room already registered in `kept.known`.
        of.rooms.store(next);
        load_limits
    }

    /// Lists join their pools' live lists in one `kept` turn so no concurrent pass observes a
    /// mid-batch pair as unstaffed. Only label matches contribute reports and sends (`cut` in
    /// ascending order, or `None` for the whole list).
    pub(crate) fn staffed_into_pools(
        &self,
        load_limits: &Arc<LoadLimits>,
        pools: &[Option<PoolJoin<'_>>],
        loads: Option<&Arc<LoadSnapshot>>,
        (clock, now): (&DecisionClock, Instant),
        deferred: &mut DeferredDrops,
        (mut should_join, mut commit): (impl FnMut(usize) -> bool, impl FnMut(usize)),
    ) -> (bool, u64) {
        let now_micros = clock.micros(now);
        let DeferredDrops {
            workers,
            reopened,
            payloads,
        } = deferred;
        let mut defer = LoadDefer::enter(payloads);
        let before = defer.sink().faults;
        let mut guard = self.kept.lock();
        let kept = &mut *guard;
        let Some(&known_idx) = kept.known_by_number.get(&load_limits.number()) else {
            return (false, 0);
        };
        let prev_cursor = kept.last_cursor;
        let mut restate_keys: Vec<Key> = kept.dirty.keys().copied().collect();
        let (mut rebound, mut joined_new) = (false, false);
        let mut joined = 0_u8;
        let mut join_panic = None;
        for &(pool, list) in pools.iter().flatten() {
            if !should_join(pool) {
                continue;
            }
            let step = || {
                self.join_pool(
                    kept,
                    (known_idx, load_limits, pool),
                    list,
                    (&mut restate_keys, &mut rebound, &mut joined_new),
                    (workers, reopened),
                );
            };
            match catch_unwind(AssertUnwindSafe(step)) {
                Ok(()) => {
                    joined |= 1 << pool;
                    #[cfg(test)]
                    tests::index::run_the_between_pools_step(pool);
                }
                Err(panic) => {
                    join_panic = Some(panic);
                    break;
                }
            }
        }
        let mut restate_panic: Option<Box<dyn Any + Send>> = None;
        let woke = if joined != 0 {
            let mut reopened_pass = false;
            let mut unlisted_said = Pairs::None;
            kept.pending_latches.insert(known_idx);
            for (o, ls) in kept.known[known_idx].lists.iter().enumerate() {
                if joined & (1 << o) != 0
                    || (ls.is_empty() && load_limits.members[o].load(Relaxed) == UNLISTED)
                {
                    let any_k =
                        usize::from(ls.iter().any(|(_, l, _, ks)| l.is_live() && !ks.is_empty()));
                    load_limits.staff(
                        o,
                        (joined & (1 << o) != 0 && !ls.is_empty()).then_some(any_k),
                        false,
                    );
                }
            }
            if load_limits.has_waiters() && load_limits.unstaffed() {
                *reopened = true;
            }
            kept.last_cursor = LoadCursor::default();
            let wake = self.in_flight_wake.get();
            let expand = catch_unwind(AssertUnwindSafe(|| {
                expand_and_prune_affected(
                    kept,
                    (known_idx, joined),
                    &mut restate_keys,
                    wake,
                    (workers, reopened),
                    &mut unlisted_said,
                )
            }));
            match expand {
                Ok((rebound_scope, retained_dirty)) => {
                    rebound |= rebound_scope;
                    if !rebound && !joined_new {
                        kept.last_cursor = prev_cursor;
                    }
                    let no_report = self.hears_no_report.load(Relaxed);
                    let (given, published) = if no_report {
                        (None, None)
                    } else {
                        (loads, kept.latest.as_deref())
                    };
                    if !kept.dirty.is_empty() {
                        sync_senders(&mut kept.workers, &self.senders, &kept.dirty);
                    }
                    let ctx = (clock, now_micros, &*self.columns);
                    let mut cleared = Vec::new();
                    let by_num =
                        |m: &Member| kept.known_by_number.get(&m.load_limits.number()).copied();
                    for &key in &restate_keys {
                        if let Some(h) = kept.workers.get_mut(&key) {
                            let pend = kept.retry.contains(&key);
                            let retained = pend
                                .then(|| kept.retry.get(&key).and_then(Option::as_ref).cloned())
                                .flatten()
                                .filter(|_| !no_report);
                            let ds = (&mut kept.expiries, &mut kept.live_deadlines);
                            let out = (
                                &mut kept.retry,
                                &mut cleared,
                                defer.sink(),
                                Some(&mut restate_panic),
                            );
                            let (old, until, woke, _) = h.step_update(
                                key,
                                (given, published, retained.as_deref()),
                                ctx,
                                (true, false, pend),
                                ds,
                                out,
                            );
                            update_expiry(&mut kept.expiries, key, old, until);
                            reopened_pass |= woke;
                            kept.pending_latches.extend(h.of.iter().filter_map(by_num));
                        }
                    }
                    for key in cleared {
                        kept.retry.remove(key, kept.workers.get(&key));
                    }
                    let mut through = kept.live_deadlines.keys().next().map_or(u64::MAX, |&a| a);
                    let waits =
                        |&i: &usize| kept.known[i].load_limits.latch.load(Relaxed) & WAITS != 0;
                    let wakes = reopened_pass
                        || *reopened
                        || self.owes.0.load(Relaxed)
                        || kept.pending_latches.iter().any(waits);
                    if wakes && (through == 0 || now_micros > through) {
                        let (w, e, l, r) = (
                            &mut kept.workers,
                            &mut kept.expiries,
                            &mut kept.live_deadlines,
                            &mut kept.retry,
                        );
                        reopened_pass |= self.restate_expired(
                            w,
                            (e, l),
                            r,
                            now_micros,
                            defer.sink(),
                            Some(&mut restate_panic),
                        );
                        self.latched(&mut kept.known);
                        kept.pending_latches.clear();
                        through = kept.live_deadlines.keys().next().map_or(u64::MAX, |&a| a);
                    } else {
                        for &i in &kept.pending_latches {
                            self.latched(&mut kept.known[i..=i]);
                        }
                        kept.pending_latches.clear();
                    }
                    if !(rebound && given.is_none() && published.is_none()) {
                        kept.last_cursor = prev_cursor;
                    }
                    kept.dirty.clear();
                    for key in retained_dirty {
                        if let Some(h) = kept.workers.get(&key).filter(|h| h.retired()) {
                            mark_dirty(&mut kept.dirty, key, h.ranks);
                        }
                    }
                    self.valid_through.store(through, Release);
                    if restate_panic.is_none() {
                        for pool in 0..POOLS {
                            if joined & (1 << pool) != 0 {
                                commit(pool);
                            }
                        }
                    }
                    let woke = reopened_pass | self.takes_owed();
                    *reopened |= woke;
                    *reopened
                }
                Err(panic) => {
                    restate_panic = Some(panic);
                    *reopened
                }
            }
        } else {
            false
        };
        if let Some(restate) = restate_panic.take() {
            if join_panic.is_some() {
                defer.sink().payloads.push(restate);
            } else {
                join_panic = Some(restate);
            }
        }
        let faults = defer.sink().faults - before;
        drop(guard);
        drop(defer);
        if let Some(panic) = join_panic {
            resume_unwind(panic);
        }
        (woke, faults)
    }

    fn join_pool(
        &self,
        kept: &mut Kept,
        (known_idx, load_limits, pool): (usize, &Arc<LoadLimits>, usize),
        (workers, live, ids, cut, labels): JoinList<'_>,
        (restate_keys, rebound, joined_new): (&mut Vec<Key>, &mut bool, &mut bool),
        (out_workers, reopened): (&mut Vec<Arc<dyn Worker>>, &mut bool),
    ) {
        let n = ids.len().min(workers.len());
        let r = |w: &Arc<dyn Worker>| stated_rank(&w.metadata().spec);
        let of = |i| Some(((*ids.get(i)?, r(workers.get(i)?)), &workers[i]));
        let members: Vec<_> = match cut {
            Some(c) => c.iter().filter_map(|&p| of(p as usize)).collect(),
            None => (0..n).filter_map(of).collect(),
        };
        let mut ukeys = Vec::with_capacity(members.len());
        let mut last_pos = FxHashMap::default();
        let mut has_dups = false;
        for (idx, &(key, _)) in members.iter().enumerate() {
            if last_pos.insert(key, idx).is_none() {
                ukeys.push(key);
            } else {
                has_dups = true;
            }
        }
        let Kept {
            last_cursor,
            known,
            known_by_number,
            workers: held,
            key_lists,
            next_list_id,
            dirty,
            pending_latches,
            by_url,
            unobservable,
            expiries,
            live_deadlines,
            parked,
            retry,
            ..
        } = kept;
        let wake = self.in_flight_wake.get();
        let pool_reads_if = pool == 0 && load_limits.reads_in_flight();
        let mut resumed_parked = Vec::new();
        let mut staged_retired: Staged<'_, StagedKey> = Staged(Vec::new(), out_workers);
        let mut staged_slots: FxHashMap<StagedKey, usize> = FxHashMap::default();
        for (idx, &(key, worker)) in members.iter().enumerate() {
            if has_dups && last_pos[&key] != idx && held.get(&key).is_none_or(|h| !h.retired()) {
                continue;
            }
            restate_keys.push(key);
            let held = match held.entry(key) {
                Entry::Occupied(entry) => {
                    let held = entry.into_mut();
                    if held.retired() {
                        let needs_rt = pool_reads_if
                            || held
                                .of
                                .iter()
                                .any(|m| m.pool == 0 && m.load_limits.reads_in_flight());
                        #[cfg(test)]
                        tests::run_the_rebind_step(worker);
                        let mut incoming = Held::of(worker);
                        incoming.valid_through = 0;
                        let rt = incoming.resolve_runtime(needs_rt);
                        let skey = StagedKey(key);
                        match staged_slots.entry(skey) {
                            Entry::Occupied(slot) => {
                                let old = std::mem::replace(
                                    &mut staged_retired.0[*slot.get()],
                                    (skey, incoming, rt),
                                );
                                staged_retired.1.push(old.1.worker);
                            }
                            Entry::Vacant(slot) => {
                                slot.insert(staged_retired.0.len());
                                staged_retired.0.push((skey, incoming, rt));
                            }
                        }
                        continue;
                    }
                    if !held.holds(worker) {
                        // The last list asked wins, even an older registration; unready, it does
                        // not count. After its list drops, a whole pass can restore the current
                        // object. A sweep reads no report: a later snapshot must supply it.
                        mark_dirty(dirty, key, held.ranks);
                        let pre_woke = if key_lists
                            .get(&key)
                            .is_none_or(|es| !is_named(es, held.object()))
                        {
                            retry.remove(key, Some(held));
                            let ds = (&mut *expiries, &mut *live_deadlines);
                            Some(held.invalidate_outgoing(
                                key,
                                known_by_number,
                                pending_latches,
                                ds,
                            ))
                        } else {
                            None
                        };
                        let ds = (&mut *expiries, &mut *live_deadlines);
                        let (old, woke) = rebind_held(held, worker, key, wake, by_url, ds);
                        *last_cursor = LoadCursor::default();
                        retry.remove(key, Some(held));
                        if pre_woke.unwrap_or(woke) {
                            *reopened = true;
                        }
                        sync_unobservable(unobservable, key, held);
                        staged_retired.1.push(old);
                        *rebound = true;
                    }
                    held
                }
                Entry::Vacant(entry) => {
                    let mut incoming = Held::of(worker);
                    if let Some(Some(pk)) = incoming.join(
                        load_limits,
                        pool,
                        key,
                        wake,
                        None,
                        Some(Reuse::Parked(workers, parked)),
                    ) {
                        resumed_parked.push(pk);
                    }
                    *last_cursor = LoadCursor::default();
                    index_url(by_url, &incoming.filed, key);
                    mark_dirty(dirty, key, incoming.ranks);
                    *joined_new = true;
                    entry.insert(incoming)
                }
            };
            if let Some(resumed) = held.join(
                load_limits,
                pool,
                key,
                wake,
                None,
                Some(Reuse::Parked(workers, parked)),
            ) {
                mark_dirty(dirty, key, held.ranks);
                retry.joined(key, load_limits.number());
                if let Some(pk) = resumed {
                    resumed_parked.push(pk);
                }
            }
            if held.of.last().is_some_and(|m| m.unobservable) {
                sync_unobservable(unobservable, key, held);
            }
        }
        let retired_rebinds = std::mem::take(&mut staged_retired.0);
        drop(staged_retired);
        if !retired_rebinds.is_empty() {
            *last_cursor = LoadCursor::default();
        }
        for (StagedKey(key), incoming, rt) in retired_rebinds {
            if let Some(h) = held.get_mut(&key) {
                mark_dirty(dirty, key, h.ranks);
                if h.filed != incoming.filed {
                    unindex_url(by_url, &h.filed, key);
                    index_url(by_url, &incoming.filed, key);
                }
                let old_v = h.valid_through;
                update_expiry(expiries, key, old_v, 0);
                track_deadline(live_deadlines, old_v, 0);
                let join_rt = rt.clone().filter(|_| pool_reads_if);
                let (old, woke) = h.stand_as((incoming, rt), key, wake);
                out_workers.push(old);
                if woke {
                    *reopened = true;
                }
                retry.remove(key, Some(h));
                if let Some(Some(pk)) = h.join(
                    load_limits,
                    pool,
                    key,
                    wake,
                    Some(join_rt),
                    Some(Reuse::Parked(workers, parked)),
                ) {
                    resumed_parked.push(pk);
                }
                sync_unobservable(unobservable, key, h);
                *rebound = true;
            }
        }
        let ukeys: Box<[_]> = ukeys.into_boxed_slice();
        // From the new generation on, placements whose lists include these IDs owe sends.
        self.list(ukeys.iter().map(|&(id, _)| id));
        let listed = ListLive {
            workers: Arc::downgrade(workers),
            token: live.map(Arc::downgrade),
        };
        let standing = &mut known[known_idx].lists[pool];
        let same = |(_, kept_live, kept_labels, ks): &Listed| {
            kept_live.same_pub(&listed) && *kept_labels == labels && *ks == ukeys
        };
        if !standing.iter().any(same) {
            let lid = *next_list_id;
            *next_list_id += 1;
            for &key in &ukeys {
                let worker = members[last_pos[&key]].1;
                let (es, w) = (key_lists.entry(key).or_default(), Arc::downgrade(worker));
                es.record((known_idx, pool, lid, listed.clone(), w));
            }
            standing.push((lid, listed, labels, ukeys));
        }
        for pk in resumed_parked {
            parked.remove(&pk);
        }
    }

    #[cfg(test)]
    pub(crate) fn is_locked(&self) -> bool {
        self.kept.is_locked()
    }

    /// Call when [`LoadLimits::needs_unobservable_recheck`] is true; holds `kept` through count and
    /// latch publication to serialize with restates.
    pub(crate) fn recheck_unobservable_in_flight(&self, load_limits: &LoadLimits) -> bool {
        #[cfg(test)]
        run_the_unobservable_recheck_step(self.kept.is_locked());
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let kept = self.kept.lock();
        let stale_gen = load_limits.unobservable_stale_gen();
        let mut reopened = false;
        if let Some(members) = kept.unobservable.get(&load_limits.number()) {
            for since in members.values() {
                reopened |= since.recheck_unobservable();
            }
        }
        if stale_gen != 0 {
            let stale = |m: &&Member| !m.unobservable && std::ptr::eq(&*m.load_limits, load_limits);
            for held in kept.workers.values() {
                for m in held.of.iter().filter(stale) {
                    reopened |= m.since.rejudged();
                }
            }
        }
        if stale_gen != 0 && load_limits.clear_unobservable_stale(stale_gen) {
            reopened = true;
        }
        reopened
    }

    pub(crate) fn reported(
        &self,
        loads: &Arc<LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) -> u64 {
        let mut p = DeferredPayloads::default();
        let mut defer = LoadDefer::enter(&mut p);
        let mut kept = self.kept.lock();
        kept.latest = self.has_load_limits().then(|| Arc::clone(loads));
        let _ = self.restated(
            &mut kept,
            Update::Publication,
            None,
            defer.sink(),
            clock,
            now,
        );
        let faults = defer.sink().faults;
        drop(kept);
        drop(defer);
        faults
    }

    /// Once a second, refresh health and list membership. Sweep ended eviction
    /// entries after restating, even for lists nobody visits. Outside the restate lock,
    /// drop refilled rate counters and report once why a request passed uncounted.
    pub(crate) fn swept(&self, clock: &DecisionClock, now: Instant) -> (DeferredDrops, u64) {
        let mut deferred = DeferredDrops::default();
        {
            let DeferredDrops {
                workers,
                reopened,
                payloads,
            } = &mut deferred;
            let mut defer = LoadDefer::enter(payloads);
            let mut kept = self.kept.lock();
            let _ = self.restated(
                &mut kept,
                Update::Sweep,
                Some((workers, reopened)),
                defer.sink(),
                clock,
                now,
            );
            for known in &kept.known {
                known.load_limits.sweep_put_out();
            }
        }
        let faults = deferred.payloads.faults;
        let now_micros = clock.micros(now);
        for limited in &self.limited {
            for (place, limit) in limited.limits.iter().enumerate() {
                limit.sweep(now_micros);
                limit.say(&limited.name, place);
            }
        }
        (deferred, faults)
    }

    /// Set during validation when an automatic share gets the whole amount because the
    /// host supplies no host count.
    pub(crate) fn stand_alone(&mut self) {
        self.alone = true;
    }

    pub(crate) fn alone(&self) -> bool {
        self.alone
    }

    /// Called before the document can answer its first request, including on a reload.
    pub(crate) fn share_first(&self, first: &FirstPass) {
        if self.follows {
            self.first.get_or_init(|| first.clone());
        }
    }

    pub(crate) fn awaits_hosts(&self) -> bool {
        self.follows && self.hosts.load(Acquire) == 0
    }

    /// Settle rate limits before locking workers. Invalidate thresholds before publishing shares.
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
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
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
        let among = f64::from(hosts).to_bits();
        {
            let mut kept = self.kept.lock();
            kept.share_changed = true;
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
            for m in kept.workers.values().flat_map(|w| &w.of) {
                if m.load_limits.reads_request() && m.load_limits.hold.follows() {
                    m.since.publish_request_room();
                }
            }
        }
        self.hosts.store(hosts, Release);
    }

    pub(crate) fn waited_micros(&self) -> u64 {
        self.waits.1.load(Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn hosts(&self) -> u32 {
        self.hosts.load(Relaxed)
    }

    /// Settle the outgoing spec just before the swap so only time after `now` accrues at the
    /// new rates on inherited counters (see [`Self::succeed`]).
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
        update: Update,
        mut deferred: Option<(&mut Vec<Arc<dyn Worker>>, &mut bool)>,
        payloads: &mut DeferredPayloads,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let now_micros = clock.micros(now);
        let Kept {
            latest,
            last_cursor,
            known,
            known_by_number,
            workers,
            key_lists,
            next_list_id: _,
            dirty,
            pending_latches,
            by_url,
            unobservable,
            expiries,
            live_deadlines,
            parked,
            retry,
            share_changed,
        } = kept;
        let latest = latest.as_deref();
        let refresh = matches!(update, Update::Refresh);
        let (published, is_sweep) = match update {
            Update::Publication => (latest, false),
            Update::Refresh => (None, false),
            Update::Sweep => (None, true),
        };
        let whole = deferred.is_some();
        debug_assert_eq!(whole, is_sweep);
        if let Some((deferred_workers, deferred_reopened)) = deferred.as_mut() {
            let (mut dead_ids, mut dead_keys) = (FxHashSet::default(), FxHashSet::default());
            let mut standing = FxHashSet::default();
            let mut expired_lists: FxHashMap<(u64, usize, Key), Vec<WeakWorkers>> =
                FxHashMap::default();
            for (at, known) in known.iter_mut().enumerate() {
                // A ticket can survive a reload onto limits no request has used.
                let listed = known
                    .lists
                    .iter()
                    .flat_map(PoolLists::iter)
                    .any(|(_, list, ..)| list.is_live());
                let unasked = !listed && known.load_limits.never_listed();
                let number = known.load_limits.number();
                for (pool, lists) in known.lists.iter_mut().enumerate() {
                    lists.retain(|(id, list, _, ks)| {
                        if list.is_live() {
                            return true;
                        }
                        dead_ids.insert(*id);
                        dead_keys.extend(ks.iter().copied());
                        if list.parkable() {
                            for &key in ks {
                                expired_lists
                                    .entry((number, pool, key))
                                    .or_default()
                                    .push(Weak::clone(&list.workers));
                            }
                        }
                        false
                    });
                    let keys = lists.iter().flat_map(|(.., keys)| keys.iter());
                    let before = standing.len();
                    standing.extend(keys.map(|key| (at, pool, *key)));
                    let stand = (!lists.is_empty()).then(|| standing.len() - before);
                    known.load_limits.staff(pool, stand, unasked);
                }
                if !is_sweep && known.load_limits.has_waiters() && known.load_limits.unstaffed() {
                    **deferred_reopened = true;
                }
            }
            drop_key_refs(key_lists, &dead_keys, &dead_ids);
            let at_of = |l: &Arc<LoadLimits>| known_by_number.get(&l.number()).copied();
            for (key, held) in workers.iter_mut() {
                let stands = |member: &Member| {
                    let at = at_of(&member.load_limits);
                    at.is_some_and(|at| standing.contains(&(at, member.pool, *key)))
                };
                let leave = held.leaving(stands);
                if !leave.is_empty() {
                    mark_dirty(dirty, *key, held.ranks);
                    retry.sync_left(*key, held, &leave);
                }
                for member in leave {
                    let number = member.load_limits.number();
                    if member.unobservable {
                        unindex_unobservable(unobservable, number, *key);
                    }
                    member.since.gone();
                    member.load_limits.close(member.pool);
                    park_leaving(parked, &expired_lists, *key, &held.worker, &member);
                }
                let es = held.in_a_pool().then(|| key_lists.get(key)).flatten();
                if let Some(es) = es.filter(|es| held.retired() || !is_named(es, held.object())) {
                    // A surviving list may name another registration at this address.
                    if let Some(LiveCand { worker: stands, .. }) =
                        next_live_before(es, es.len(), None)
                    {
                        deferred_workers.push(Arc::clone(&stands));
                        mark_dirty(dirty, *key, held.ranks);
                        retry.remove(*key, Some(held));
                        let pre_woke = held.invalidate_outgoing(
                            *key,
                            known_by_number,
                            pending_latches,
                            (expiries, live_deadlines),
                        );
                        let (old, _) = rebind_held(
                            held,
                            &stands,
                            *key,
                            self.in_flight_wake.get(),
                            by_url,
                            (expiries, live_deadlines),
                        );
                        if pre_woke {
                            **deferred_reopened = true;
                        }
                        deferred_workers.push(old);
                        sync_unobservable(unobservable, *key, held);
                        if published.is_none() {
                            *last_cursor = LoadCursor::default();
                        }
                    }
                }
            }
            for (key, held) in workers.extract_if(|_, held| !held.in_a_pool()) {
                mark_dirty(dirty, key, held.ranks);
                unindex_url(by_url, &held.filed, key);
                track_deadline(live_deadlines, held.valid_through, u64::MAX);
                retry.remove(key, Some(&held));
                deferred_workers.push(held.worker);
            }
            if is_sweep {
                expiries
                    .retain(|&(at, key)| workers.get(&key).is_some_and(|h| h.valid_through == at));
            }
            // Publish before reading credit: a send writes credit before reading this table, and
            // sequential consistency lets a send missed by the first restate see the joining
            // member.
            if !dirty.is_empty() {
                sync_senders(workers, &self.senders, dirty);
                dirty.clear();
            }
            if !parked.is_empty() {
                parked.retain(|_, entry| entry.live());
            }
        }
        let no_report = self.hears_no_report.load(Relaxed);
        let published = published.filter(|_| !no_report);
        let latest_heard = latest.filter(|_| !no_report);
        let mut reopened = false;
        let mut stale_gens: Vec<u64> = if whole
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
        let incremental = if whole {
            None
        } else {
            published.and_then(|loads| loads.changed_since(*last_cursor))
        };
        let ctx = (clock, now_micros, &*self.columns);
        let mut cleared = Vec::new();
        let through = if let Some(changed_urls) = incremental {
            let mut pending = if retry.is_empty() {
                FxHashMap::default()
            } else {
                retry.clone_keys()
            };
            let mut visit = |key: Key, pend: Option<Option<Arc<LoadSnapshot>>>| {
                let Some(held) = workers.get_mut(&key) else {
                    return;
                };
                let was_pending = pend.is_some();
                let retained = pend.flatten().filter(|_| !no_report);
                let ds = (&mut *expiries, &mut *live_deadlines);
                let out = (&mut *retry, &mut cleared, &mut *payloads, None);
                let (old, until, woke, _) = held.step_update(
                    key,
                    (None, published, retained.as_deref()),
                    ctx,
                    (was_pending, false, was_pending),
                    ds,
                    out,
                );
                update_expiry(expiries, key, old, until);
                reopened |= woke;
            };
            for url in changed_urls {
                if let Some(keys) = by_url.get(url) {
                    for &key in keys {
                        visit(key, pending.remove(&key));
                    }
                }
            }
            for (key, snap) in pending {
                visit(key, Some(snap));
            }
            if let Some(loads) = published {
                *last_cursor = loads.cursor();
            }
            reopened |= self.restate_expired(
                workers,
                (expiries, live_deadlines),
                retry,
                now_micros,
                payloads,
                None,
            );
            next_live_expiry(workers, expiries)
        } else if !whole && !refresh && published.is_none() {
            reopened |= self.restate_expired(
                workers,
                (expiries, live_deadlines),
                retry,
                now_micros,
                payloads,
                None,
            );
            next_live_expiry(workers, expiries)
        } else {
            let force_all = whole
                && (*share_changed
                    || !stale_gens.is_empty()
                    || self.reads_sends
                    || self.reads_window);
            if force_all {
                *share_changed = false;
            }
            let mut through = u64::MAX;
            for (&key, held) in workers.iter_mut() {
                let pend = !refresh && retry.contains(&key);
                let retained = pend
                    .then(|| retry.get(&key).and_then(Option::as_ref).cloned())
                    .flatten()
                    .filter(|_| !no_report);
                let pub_snap = published.or_else(|| pend.then_some(latest_heard).flatten());
                let flags = (force_all || pend, is_sweep, pend);
                let ds = (&mut *expiries, &mut *live_deadlines);
                let out = (&mut *retry, &mut cleared, &mut *payloads, None);
                let (old, until, woke, ok) = held.step_update(
                    key,
                    (None, pub_snap, retained.as_deref()),
                    ctx,
                    flags,
                    ds,
                    out,
                );
                if !ok {
                    keep_stale(&mut stale_gens, known, held);
                }
                if whole || published.is_some() || !ok {
                    update_expiry(expiries, key, old, until);
                    if is_sweep && old == until && until != u64::MAX {
                        expiries.insert((until, key));
                    }
                }
                through = through.min(until);
                reopened |= woke;
            }
            if !whole {
                if let Some(loads) = published {
                    *last_cursor = loads.cursor();
                }
            }
            through
        };
        for (known, stale_gen) in known.iter().zip(stale_gens) {
            if stale_gen != 0 && known.load_limits.clear_unobservable_stale(stale_gen) {
                reopened = true;
            }
        }
        self.latched(known);
        pending_latches.clear();
        self.valid_through.store(through, Release);
        for key in cleared {
            retry.remove(key, workers.get(&key));
        }
        let woke = reopened | self.takes_owed();
        if let Some((_, deferred_reopened)) = deferred {
            *deferred_reopened |= woke;
            return *deferred_reopened;
        }
        woke
    }

    fn restate_expired(
        &self,
        workers: &mut FxHashMap<Key, Held>,
        (expiries, live_deadlines): Deadlines<'_>,
        retry: &mut Retry,
        now_micros: u64,
        payloads: &mut DeferredPayloads,
        mut panic_out: Option<PanicSlot<'_>>,
    ) -> bool {
        struct KeepZero<'a>(&'a mut BTreeSet<(u64, Key)>, Vec<Key>);
        impl Drop for KeepZero<'_> {
            fn drop(&mut self) {
                self.0.extend(self.1.drain(..).map(|k| (0, k)));
            }
        }
        let (mut reopened, mut zeros) = (false, KeepZero(expiries, Vec::new()));
        while let Some(&(at, key)) = zeros.0.first() {
            if at != 0 && now_micros <= at {
                break;
            }
            if let Some(held) = workers.get_mut(&key) {
                let old = held.valid_through;
                let refreshed = match panic_out.as_deref_mut() {
                    Some(slot) => {
                        let step = || {
                            held.refresh_until(
                                key,
                                now_micros,
                                &self.columns,
                                (false, false),
                                payloads,
                            )
                        };
                        match catch_unwind(AssertUnwindSafe(step)) {
                            Ok(res) => res,
                            Err(panic) => {
                                if slot.is_none() {
                                    *slot = Some(panic);
                                } else {
                                    payloads.payloads.push(panic);
                                }
                                None
                            }
                        }
                    }
                    None => {
                        held.refresh_until(key, now_micros, &self.columns, (false, false), payloads)
                    }
                };
                let Some((until, woke)) = refreshed else {
                    zeros.0.pop_first();
                    let parked = park_due(held, now_micros, &self.columns, None);
                    track_deadline(live_deadlines, old, parked);
                    if parked == 0 {
                        zeros.1.push(key);
                    } else if parked != u64::MAX {
                        zeros.0.insert((parked, key));
                    }
                    retry.insert(key, held);
                    continue;
                };
                zeros.0.pop_first();
                track_deadline(live_deadlines, old, until);
                if until == 0 {
                    zeros.1.push(key);
                } else if until != u64::MAX {
                    zeros.0.insert((until, key));
                }
                reopened |= woke;
            } else {
                zeros.0.pop_first();
            }
        }
        reopened
    }

    /// Keep the restate lock through logging to preserve transition order.
    fn latched(&self, known: &mut [Known]) {
        for known in known {
            known.load_limits.latched();
            if let Some(admission) = self.admissions.get(known.admission) {
                let (load_limits, said) = (&known.load_limits, &mut known.said);
                load_limits.say(said, &admission.name, &known.model);
            }
        }
    }

    /// As with reports and upkeep, release `kept` before taking the tickets lock.
    #[inline(never)]
    #[must_use]
    pub(crate) fn restated_of(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
    ) -> (bool, u64) {
        self.restated_of_with(went, clock, now, true)
    }

    #[inline(never)]
    #[must_use]
    pub(crate) fn restated_of_added(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
    ) -> (bool, u64) {
        self.restated_of_with(went, clock, now, false)
    }

    fn restated_of_with(
        &self,
        went: &crate::engine::Target,
        clock: &DecisionClock,
        now: Instant,
        wake_sized: bool,
    ) -> (bool, u64) {
        let now_micros = clock.micros(now);
        let decode = went.pair.map(|pair| (pair.decode_id, pair.decode_dp_rank));
        let mut payloads = DeferredPayloads::default();
        let mut defer = LoadDefer::enter(&mut payloads);
        let mut kept = self.kept.lock();
        let Kept {
            known,
            workers,
            retry,
            ..
        } = &mut *kept;
        let mut reopened_for_waiters = false;
        for (id, rank) in [Some((went.id, went.dp_rank)), decode]
            .into_iter()
            .flatten()
        {
            // The rank can belong to an object keyed by an earlier first rank of this worker.
            for first in 0..=rank {
                let key = (id, first);
                let covers = |held: &&mut Held| rank - first < held.ranks;
                if let Some(held) = workers.get_mut(&key).filter(covers) {
                    match held.restate(key, now_micros, (wake_sized, false), defer.sink()) {
                        Some(reopened) => reopened_for_waiters |= reopened,
                        None => {
                            retry.insert(key, held);
                        }
                    }
                }
            }
        }
        self.latched(known);
        let faults = defer.sink().faults;
        drop(kept);
        drop(defer);
        (reopened_for_waiters | self.takes_owed(), faults)
    }

    /// Write dispatch credit first so a concurrent join cannot miss the send on both sides; keep
    /// the [`Senders`] table through the additions.
    pub(crate) fn sent(&self, worker: WorkerId, rank: u16, part: Part) {
        self.sent_as(worker, rank, part, None, None);
    }

    pub(crate) fn sent_left(&self, worker: WorkerId, rank: u16, part: Part, held: u32) {
        self.sent_as(worker, rank, part, Some(held), None);
    }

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
        self.ended_on(went);
    }

    #[inline(always)]
    pub(crate) fn ended_on(&self, rank: (WorkerId, u16)) {
        if self.takes_ends && self.owes.1.load(SeqCst) != 0 {
            self.rejudge_ended(rank);
        }
    }

    #[cold]
    #[inline(never)]
    fn rejudge_ended(&self, rank: (WorkerId, u16)) {
        if let Some(members) = self.senders.load().get(&rank) {
            for since in &**members {
                if !since.load_limits.takes_ends {
                    continue;
                }
                let over = since.load.over.load(SeqCst);
                if over & OVER_MASK != 0
                    || since.load.restating.load(SeqCst) & 1 != 0
                    || since.load.load_panicked.load(SeqCst)
                {
                    since.rejudged();
                    continue;
                }
                if since.load_limits.reads_request() {
                    since.publish_request_room();
                    if since.load.load_panicked.load(SeqCst) {
                        since.rejudged();
                        continue;
                    }
                }
                if over & ((UNCOUNTED & since.load_limits.queue_rules) | RETIRED) == 0 {
                    since.mark_sizing_dirty();
                    since.load_limits.resized(since.pool);
                }
            }
        }
    }

    pub(crate) fn membership(&self, change: &crate::tracking::Membership<'_>) {
        for (_, count) in &self.untold {
            count.membership(change);
        }
        self.unlisted(change);
    }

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
                    let mut left = ListedSet::clone(&listed);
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
                let (mut left, mut changed) = (ListedSet::clone(&listed), false);
                listed.for_each(&mut |id, &()| {
                    if !stays(id) {
                        left.remove(id);
                        changed = true;
                    }
                });
                if changed {
                    self.listed.store(Arc::new(left));
                }
            }
            Membership::Added(_)
            | Membership::Relabelled(_)
            | Membership::Resized(_)
            | Membership::Left { .. } => {}
        }
    }

    /// Call before the first decision because load limits take counters at creation.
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
        let stood = standing.listed.load_full();
        if !stood.is_empty() {
            let _kept = self.kept.lock();
            self.relist(ListedSet::clone(&stood));
        }
    }

    /// Run at takeover and again just before publication (`Engine::succeed_again`). Pass `None`
    /// after an engine without admissions. Match by pool, time limit and report delay.
    /// Follow the leader directly to avoid chains. Both engines then share even new ranks,
    /// and each end finds its send. Otherwise copy from that pool's standing counts afresh
    /// on each pass so a pick reported before either pass counts once. Pass the matched count's
    /// first generation for ends to `ends_behind`, or `None` for a copy.
    ///
    /// Copies receive no forwarded updates. With changed settings, a pick hidden from its
    /// profile and reported to the old engine after the final pass leaves use low until its
    /// request ends. That end removes nothing from the new count.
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
                Some(leader) if Arc::ptr_eq(count.leader(), leader) => {}
                Some(leader) => count.follow(leader),
                None => {
                    let prior: Vec<_> = of_pool.map(|stood| Arc::clone(stood.leader())).collect();
                    count.copy_fullest(&prior);
                }
            }
            ends_behind(count, handed.map(|stood| stood.ends_since()));
        }
    }

    pub(crate) fn rate_limits(&self) -> impl Iterator<Item = (&str, usize, &Limit)> {
        self.limited.iter().flat_map(|list| {
            let limits = list.limits.iter().enumerate();
            limits.map(move |(at, limit)| (list.name.as_ref(), at, limit))
        })
    }

    pub(crate) fn limit_counts(&self, mut each: impl FnMut(&str, usize, &limits::Counts)) {
        for (name, place, limit) in self.rate_limits() {
            each(name, place, &limit.read());
        }
    }

    pub(crate) fn counts(&self, mut each: impl FnMut(AdmissionCount<'_>)) {
        for admission in &self.admissions {
            let holds = held_bands(admission.bands);
            let bands = BANDS.iter().map(|band| Some(*band)).chain([None]);
            let kept = admission.counts.load();
            for ((band, counts), held) in bands.zip(&kept.judged).zip(holds) {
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

    pub(crate) fn ticket_ended(&self, name: &str, priority: i32, end: TicketEnd, waited: Duration) {
        let mut on = self.admissions.iter();
        if let Some(admission) = on.find(|admission| *admission.name == *name) {
            admission.counts.load().ended(priority, end, waited);
        }
    }

    pub(crate) fn uses(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>)) {
        self.uses_told(|load_limit, _| each(load_limit));
    }

    pub(crate) fn uses_told(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>, bool)) {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        let kept = self.kept.lock();
        // A pass that unwound out of the host's `each` skipped the reset at the end: drop its
        // per-pass bits (`> USAGE_WARNED`, since `USAGE_WARNED` is bit 0) before starting.
        for worker in kept.workers.values() {
            let state = worker.usage_panic_state.load(Relaxed);
            if state > USAGE_WARNED {
                worker
                    .usage_panic_state
                    .store(state & USAGE_WARNED, Relaxed);
            }
        }
        for known in &kept.known {
            let Some(admission) = self.admissions.get(known.admission) else {
                continue;
            };
            let load_limits = &known.load_limits;
            for (load_limit, (rule, counted)) in load_limits.limits().enumerate() {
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
        for worker in kept.workers.values() {
            let state = worker.usage_panic_state.load(Relaxed);
            if state != 0 {
                let next = if state & USAGE_FAILED == 0 && state & USAGE_READ != 0 {
                    0
                } else {
                    state & USAGE_WARNED
                };
                worker.usage_panic_state.store(next, Relaxed);
            }
        }
    }

    /// Check after each call that may end a turn or remove a part. On `true` the host must
    /// wake its ticket orders.
    #[inline(always)]
    pub(crate) fn takes_owed(&self) -> bool {
        self.owes.0.load(Relaxed) && self.owes.0.swap(false, SeqCst)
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
    pub(crate) fn admit(&mut self, admitted: Admitted) {
        if admitted.has_load_limits() {
            self.seat_flags |= ADMISSIONS;
        }
        if admitted.puts_out() {
            self.seat_flags |= PUTS_OUT;
        }
        let (loads, sizes) = admitted.needs();
        self.needs.loads |= loads;
        self.needs.prompt_size |= sizes;
        if sizes {
            for phase in PHASES {
                for (at, entry) in (0_u32..).zip(&self.bindings) {
                    if !entry.covers(phase) {
                        continue;
                    }
                    if admitted.sizes_prompts_at(at) {
                        self.phase_needs[slot(phase)].prompt_size = true;
                    }
                    if entry.binding.model == "*" && !self.asks_at(at) {
                        break;
                    }
                }
            }
        }
        self.admitted = Some(Arc::new(admitted));
        self.count_sends();
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) const fn puts_out(&self) -> bool {
        self.seat_flags & PUTS_OUT != 0
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) const fn decides_apart(&self) -> bool {
        self.seat_flags & (super::ESTIMATES | PUTS_OUT) != 0
    }

    #[inline]
    pub(crate) fn admitted(&self) -> Option<&Arc<Admitted>> {
        self.admitted.as_ref()
    }

    pub(crate) fn share_admitted(&mut self, whole: &Self) {
        if self.admitted.is_some() {
            self.admitted.clone_from(&whole.admitted);
        }
    }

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

    pub(crate) fn limits_by_tenant(&self) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.limits_by_tenant())
    }

    pub(crate) fn orders_by_tenant(&self) -> bool {
        let mut admissions = self.admitted.iter().flat_map(|on| &on.admissions);
        admissions.any(|of| of.hold.entries.by_tenant())
    }

    /// `every`: each binding that can take the model's requests names an admission.
    /// `catches`: one of them asks nothing of the request, so every request finds a binding.
    pub(crate) fn admission_for(
        &self,
        model: &str,
        phase: Phase,
    ) -> Option<(usize, bool, bool, u64)> {
        let admitted = self.admitted.as_ref()?;
        let named = |at: usize| admitted.of_binding(u32::try_from(at).ok()?);
        let at_of = |taker: &super::Entry| {
            let mut bindings = self.bindings.iter();
            bindings.position(|entry| std::ptr::eq(entry, taker))
        };
        let takers = self.takers(model, phase);
        let (mut admission, mut every, mut any, mut catches) = (None, true, false, false);
        for (taker, asks) in takers {
            let name = at_of(taker).and_then(named);
            let held = name.map(|name| (name, taker.labels));
            catches |= asks.is_none();
            (admission, every, any) = (admission.or(held), every && name.is_some(), true);
        }
        if !any {
            let at = self.binding_position(model, phase)?;
            admission = named(at as usize).map(|name| (name, self.labels_at(at)));
        }
        let (admission, labels) = admission?;
        Some((admission, every, !any || catches, labels))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TicketCounts<'a> {
    pub(crate) admission: &'a str,
    pub(crate) ages: bool,
    pub(crate) ended: [Option<(Option<i32>, [u64; ENDS])>; BANDS.len() + 1],
    pub(crate) waits: [u64; WAIT_BOUNDS_MICROS.len() + 1],
    pub(crate) waited_micros: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PutOutCount<'a> {
    pub(crate) admission: &'a str,
    pub(crate) band: Option<i32>,
    pub(crate) by: Option<i32>,
    pub(crate) count: u64,
}

/// Outcome for a held-band request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdmissionResult {
    Passed,
    WouldHold,
    Held,
    Full,
    Closed,
    BandFull,
}

/// A held-band count from [`admission_counts`](crate::engine::InProcess::admission_counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AdmissionCount<'a> {
    pub admission: &'a str,
    pub band: Option<i32>,
    pub result: AdmissionResult,
    pub count: u64,
}

/// Per-model [load limit use](crate::engine::InProcess::admission_load_limits).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AdmissionLoadLimitUse<'a> {
    pub admission: &'a str,
    pub model: &'a str,
    pub role: &'a str,
    pub load_limit: usize,
    pub used: f64,
    pub ceiling: f64,
    pub workers: u32,
    pub without_window: u32,
}

#[cfg(test)]
pub(crate) use tests::{
    at_the_room_step, clear_set_step,
    index::{on_between_pools, on_rebind},
    load_panics::on_worker_load,
    on_set_step,
};

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/admission/tests.rs"]
mod tests;
