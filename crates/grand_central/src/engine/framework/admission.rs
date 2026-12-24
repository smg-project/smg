//! Placement reads all load limits; only limits that read sends can hold a queue.

use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::{hash_map::Entry, BTreeSet},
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
use parking_lot::{Mutex, ReentrantMutex};
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::{
    identity::basic::Worker,
    load::state::{LoadCursor, LoadSnapshot},
    runtime::{LoadObserverGuard, WorkerLoadObserver},
    UNKNOWN_MODEL_ID,
};

use super::{
    contained,
    limits::{self, Limit, SLACK},
    release, release_all, slot, Engine, ADMISSIONS, PHASES, PUTS_OUT,
};
use crate::{
    document::spec::{RateLimitBy, ViewLists, LOAD_LIMIT_MAX, LOAD_LIMIT_MIN},
    engine::{
        in_process::lists::ModelLists,
        records::{
            object_stated, stated_rank, stated_ranks, stated_report, stated_role, stated_signals,
            DecisionClock,
        },
        view::{Candidate, LoadRow, Phase, RequestFacts, Role, SignalSource, WireModes, WorkerId},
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
/// The engine holds no load record of the worker: report-only limits do not
/// veto it ([`LoadLimits::report_rules`]), and report-reading limits count no worker.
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

    /// Returns use, ceiling, the host's sends in that use (for share accounting) and reported use.
    /// Supply the worker's rank range and signal row. Only a running-window limit reads `window`.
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
        (window, report, idle_missing): (Option<u32>, Option<&(StatedReport, u64)>, bool),
        cells: &[SignalCell],
        now_micros: u64,
        stated_out: &Stated,
    ) -> Option<(f64, f64, f64, f64)> {
        let absent = report.is_none() && idle_missing;
        let mut used = 0.0;
        if self.loads {
            if let Some((stated, _)) = report {
                used = self.terms.report_sum(&stated.row)?;
            } else if !absent {
                return None;
            }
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
            self.by_own((used, reported), cells, now_micros, window, absent)?
        } else {
            (used, self.bound, reported)
        };
        if let Some(before_end) = stated_out.before_end.as_deref() {
            before_end.state(reported, units);
        }
        Some((used, bound, sends, reported))
    }

    fn by_own(
        &self,
        (mut used, mut reported): (f64, f64),
        cells: &[SignalCell],
        now_micros: u64,
        window: Option<u32>,
        absent: bool,
    ) -> Option<(f64, f64, f64)> {
        let facts = RequestFacts {
            now_micros,
            ..RequestFacts::default()
        };
        if !absent {
            for (signal, coefficient) in &*self.signals {
                let value = signal.among(cells, signal.oldest(&facts))?;
                let value = if value < 0.0 { 0.0 } else { value };
                used += value * coefficient;
                reported += value * coefficient;
            }
        }
        let capacity = match &self.capacity {
            None => return Some((used, self.bound, reported)),
            Some(OwnLimit::Signal(_)) if absent => return Some((used, f64::INFINITY, reported)),
            Some(OwnLimit::Signal(signal)) => signal.among(cells, signal.oldest(&facts))?,
            Some(OwnLimit::RunningWindow) => {
                let bound = |window| percent_of(f64::from(window), self.rest);
                return Some((used, window.map_or(f64::INFINITY, bound), reported));
            }
        };
        let bound = percent_of(capacity.clamp(LOAD_LIMIT_MIN, LOAD_LIMIT_MAX), self.rest);
        (capacity > 0.0).then_some((used, bound, reported))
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
    #[cfg(feature = "controller")]
    remembered_offers: AtomicU64,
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
            if rule.reads_report() && !rule.reads_sends() {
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
            #[cfg(feature = "controller")]
            remembered_offers: AtomicU64::new(0),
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

    fn no_parts(&self) -> Vec<Option<(f64, f64, f64, f64)>> {
        vec![None; self.rules.len()]
    }

    fn never_listed(&self) -> bool {
        let mut counts = self.members.iter();
        counts.all(|count| count.load(Relaxed) & !UNLISTED == 0)
    }

    #[cfg(feature = "controller")]
    pub(super) fn remember_offer(&self) {
        self.remembered_offers.fetch_add((1_u64 << 32) | 1, SeqCst);
    }

    #[cfg(feature = "controller")]
    pub(super) fn unremember_offer(&self) {
        self.remembered_offers.fetch_sub(1, SeqCst);
    }

    #[cfg(feature = "controller")]
    fn remembered_offers_word(limits: &Self) -> u64 {
        limits.remembered_offers.load(SeqCst)
    }

    #[cfg(not(feature = "controller"))]
    const fn remembered_offers_word(_limits: &Self) -> u64 {
        0
    }

    fn is_quiescent(&self) -> bool {
        self.latch.load(SeqCst) & WAITS == 0
            && self
                .pools
                .iter()
                .all(|room| room.turns_out.load(SeqCst) == 0)
            && !self.unbooking_closed()
            && !self.needs_unobservable_recheck()
            && !self.first.reserved_by(self.number)
            && self.outs.as_deref().is_none_or(put_out::List::is_quiescent)
            && Self::remembered_offers_word(self) & u64::from(u32::MAX) == 0
    }

    /// Preserve [`Self::members`] between lists. Set [`UNLISTED`] even on zero if no pool
    /// was asked, so a ticket requests a list. A never-asked pool beside one that was
    /// asked needs no list for this model.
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
        members.store(1 + u32::from(stand != 0), Relaxed);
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
    /// Leaf lock held across each judgment of marks and room, taken after a booking shard or
    /// `kept`. Reentrant: `Held::restate` holds it while `Since::restated` rejudges the member.
    judging: ReentrantMutex<()>,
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

    pub(super) fn in_flight_past_near_deferred(
        &self,
        deferred: &mut worker::DeferredPanics,
    ) -> bool {
        self.live_worker.is_some()
            && self.read_in_flight(ReadMode::AdmitDeferred(deferred))
                >= self.near.requests.load(SeqCst)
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
    parts: Vec<Option<(f64, f64, f64, f64)>>,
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

pub(super) fn caught<T>(read: impl FnOnce() -> T, payloads: &mut DeferredPayloads) -> Option<T> {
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

fn park_due(held: &mut Held, now_micros: u64) -> u64 {
    if held.valid_through == 0 || now_micros > held.valid_through {
        held.valid_through = u64::MAX;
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
    /// Per-worker usage-scrape panic state (`USAGE_WARNED`, `USAGE_FAILED`, `USAGE_READ`).
    usage_panic_state: AtomicU8,
    of: Vec<Member>,
}

impl Held {
    fn of(worker: &Arc<dyn Worker>) -> Self {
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
        (retry, cleared, payloads): (&mut RetryMap, &mut Vec<Key>, &mut DeferredPayloads),
    ) -> (u64, bool, bool) {
        let read = self.read(
            [given.map(Arc::as_ref), published, retained],
            clock,
            columns,
            payloads,
        );
        let read_ok = read.is_some();
        if was_pending && read_ok {
            if let Some(slot) = retry.get_mut(&key) {
                *slot = None;
            }
        }
        let step = (|| {
            let changed = read.unwrap_or(false)
                || force
                || (check_ready && self.readiness_changed(payloads)?);
            self.refresh_until(key, now, columns, (changed, !read_ok), payloads)
        })();
        let Some((until, woke)) = step else {
            retain_retry(retry, key, self, (!read_ok).then_some(given).flatten());
            return (park_due(self, now), false, false);
        };
        if was_pending && read_ok {
            cleared.push(key);
        } else if !read_ok {
            retain_retry(retry, key, self, given);
        }
        (until, woke, true)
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
        let worker = &self.worker;
        let ready = worker_ready(&**worker, payloads)?;
        let (ranks, report) = ((first, self.ranks), self.report);
        let needs_window = self.of.iter().any(|m| {
            m.load_limits.limits().any(|(r, _)| {
                r.pool == m.pool
                    && matches!(r.capacity, Some(OwnLimit::RunningWindow))
                    && (!r.loads
                        || report.is_some()
                        || (r.reads_sends() && !m.load_limits.counts_nothing(r)))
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
                    prev_parts[at] = part.map(|(u, c, _, _)| (u, c));
                }
                let idle_missing = rule.reads_sends() && !load_limits.counts_nothing(rule);
                *part = rule.part(
                    id,
                    ranks,
                    (window, report.as_ref(), idle_missing),
                    cells,
                    now_micros,
                    stated,
                );
                if rule.reads_report() && report.is_none() {
                    is |= UNREPORTED;
                }
                let Some((used, cap, sends, _)) = *part else {
                    if !load_limits.counts_nothing(rule) || load_limits.needs_reports_to_hold() {
                        is |= uncounted_bit(at) | (was & (entries.every_level() * over_bit(at, 0)));
                    }
                    continue;
                };
                if ready
                    && !(rule.reads_report() && report.is_none())
                    && rule.unbound(cap)
                    && member.warned & (1 << at) == 0
                {
                    to_warn |= 1 << at;
                }
                if rule.reads_sends() {
                    let lowest = rule.marks(entries, entries.levels() - 1, cap).0;
                    rule.nears(load_limits.near(lowest, (used, sends)), &mut near);
                }
            }
            let judging = load.judging.lock();
            for ((rule, stated), part) in load_limits.readings(load).zip(&member.parts) {
                if rule.pool != pool {
                    continue;
                }
                if let Some((used, cap, sends, reported)) = *part {
                    stated.load.store(used.to_bits(), SeqCst);
                    #[cfg(test)]
                    tests::run_the_stated_step();
                    stated.sends.store(sends.to_bits(), SeqCst);
                    stated.cap.store(cap.to_bits(), SeqCst);
                    stated.reported.store(reported.to_bits(), SeqCst);
                } else {
                    stated.cap.store(f64::INFINITY.to_bits(), SeqCst);
                }
            }
            // Publish only the minimum over all rules, before rechecking the tally.
            load.near.state(near);
            let mut freed_sized_room = false;
            let mut rooms = [[f64::INFINITY; BandEntries::LEVELS]; put_out::RULES];
            for (at, ((rule, _), part)) in load_limits.readings(load).zip(&member.parts).enumerate()
            {
                let Some((used, cap, sends, _)) = *part else {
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
            let finite_in_flight = |rule: &LoadLimitRule, part: &Option<(f64, f64, f64, f64)>| {
                rule.terms.in_flight != 0.0 && part.is_some_and(|(_, cap, _, _)| cap.is_finite())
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
            if load_limits.reads_request() {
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
            drop(judging);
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

    fn readiness_changed(&self, payloads: &mut DeferredPayloads) -> Option<bool> {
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

    /// Replaces the registration, returning the old one, its retired memberships, and whether any
    /// retired member carried an overload or not-ready bit.
    fn stand_as(&mut self, new: Self) -> (Arc<dyn Worker>, Vec<Member>, bool) {
        let old = std::mem::replace(self, new);
        let mut reopened = false;
        for member in &old.of {
            reopened |= member.since.load.over.load(SeqCst) & (NOT_READY | OVER_MASK) != 0;
            member.since.gone();
        }
        (old.worker, old.of, reopened)
    }

    fn resumed_parked(
        &self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        key: Key,
        unobservable: bool,
        rejoin: Option<(&Workers, &ParkedMap)>,
    ) -> Option<(Arc<Since>, ParkedKey)> {
        let (workers, parked) = rejoin?;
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
        check_dup: bool,
        rejoin: Option<(&Workers, &ParkedMap)>,
    ) -> Option<Option<ParkedKey>> {
        let stands = |member: &Member| {
            #[cfg(test)]
            tests::count_rebind_probe();
            member.pool == pool && Arc::ptr_eq(&member.load_limits, load_limits)
        };
        if !check_dup || !self.of.iter().any(stands) {
            let reads_if = pool == 0 && load_limits.reads_in_flight();
            #[cfg(test)]
            tests::run_the_join_step(reads_if, &*self.worker);
            let runtime = reads_if.then(|| self.worker.runtime_state()).flatten();
            let unobservable = reads_if && runtime.is_none();
            let resumed = self.resumed_parked(load_limits, pool, (id, first), unobservable, rejoin);
            let (since, resumed_key) = match resumed {
                Some((since, pk)) => (since, Some(pk)),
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
                        judging: ReentrantMutex::new(()),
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
            if resumed_key.is_some() {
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
        let needs_report = rule.reads_report();
        for member in self.of.iter().filter(|member| {
            member.since.stands_in(limits, rule.pool)
                && (!needs_report || member.since.load.over.load(Relaxed) & UNREPORTED == 0)
        }) {
            if let Some(Some((used, cap, _, _))) = member.parts.get(at) {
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
            if memberships.load(Relaxed) != count {
                memberships.store(count, SeqCst);
            }
        }
    }
}

type Workers = Arc<[Arc<dyn Worker>]>;

/// Weak pool list, optional per-publication liveness token, filtered keys, `(phase, role)` slot
/// bit, wire source, and label filter.
#[derive(Debug)]
struct Listed {
    list: Weak<[Arc<dyn Worker>]>,
    token: Option<Weak<()>>,
    keys: Box<[(u32, Key)]>,
    slot: u16,
    source: u8,
    labels: Option<u64>,
    cut_id: u64,
    confirmed: bool,
}

impl Listed {
    fn live(&self) -> bool {
        self.list.strong_count() != 0 && self.token.as_ref().is_none_or(|t| t.strong_count() != 0)
    }

    fn upgrade(&self) -> Option<Workers> {
        let _pin = match &self.token {
            Some(t) => Some(t.upgrade()?),
            None => None,
        };
        self.list.upgrade()
    }
}

#[derive(Clone, Copy)]
struct EnterMeta {
    known: usize,
    pool: usize,
    slot: u16,
    labels: Option<u64>,
    cut_id: u64,
    confirmed: bool,
}

#[derive(Debug)]
struct KeyListing {
    known: usize,
    pool: usize,
    slot: u16,
    labels: Option<u64>,
    cut_id: u64,
    list: Weak<[Arc<dyn Worker>]>,
    token: Option<Weak<()>>,
    pos: u32,
}

impl KeyListing {
    fn upgrade(&self) -> Option<Workers> {
        let _pin = match &self.token {
            Some(t) => Some(t.upgrade()?),
            None => None,
        };
        self.list.upgrade()
    }
}

fn same_token(a: Option<&Weak<()>>, b: Option<&Weak<()>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.ptr_eq(b),
        (None, None) => true,
        _ => false,
    }
}

type WeakWorkers = Weak<[Arc<dyn Worker>]>;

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
        self.list.strong_count() != 0
            && self.worker.strong_count() != 0
            && self
                .since
                .upgrade()
                .is_some_and(|s| s.load.over.load(SeqCst) & RETIRED != 0)
    }
}

type ParkedMap = FxHashMap<ParkedKey, ParkedSince>;
type ExpiredLists = FxHashMap<(u64, usize, Key), Vec<WeakWorkers>>;
type RetryMap = FxHashMap<Key, Option<Arc<LoadSnapshot>>>;

fn retain_retry(retry: &mut RetryMap, key: Key, held: &Held, given: Option<&Arc<LoadSnapshot>>) {
    let slot = retry.entry(key).or_insert(None);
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

#[derive(Debug)]
struct Known {
    admission: usize,
    model: Arc<str>,
    alias_target: Option<Arc<str>>,
    load_limits: Arc<LoadLimits>,
    lists: [Vec<Listed>; POOLS],
    slots: [u16; POOLS],
    refresh: [u16; POOLS],
    staff_seq: [u64; POOLS],
    said: Box<[edges::Said]>,
}

pub(crate) const fn slot_bit(phase: Phase, role: Role) -> u16 {
    1 << ((phase as u8) * 4 + (role as u8))
}

#[cfg(test)]
const fn default_pool_slot(pool: usize) -> u16 {
    match pool {
        1 => slot_bit(Phase::Prefill, Role::Decode),
        LoadLimits::ENCODERS => slot_bit(Phase::Prefill, Role::Encode),
        _ => slot_bit(Phase::Single, Role::Single),
    }
}

pub(crate) type OwnedPoolList = (
    Workers,
    Option<Arc<()>>,
    Box<[WorkerId]>,
    Option<Box<[u32]>>,
);
pub(crate) type UnlistedPool = (usize, Arc<str>, Arc<LoadLimits>, usize, u16, u64);
pub(crate) type PoolRestaff = (
    Arc<LoadLimits>,
    usize,
    u16,
    u64,
    Vec<(OwnedPoolList, u16, u64)>,
);

#[derive(Debug, Default)]
struct Kept {
    latest: Option<Arc<LoadSnapshot>>,
    last_cursor: LoadCursor,
    known: Vec<Known>,
    known_by_number: FxHashMap<u64, usize>,
    aliased_known: FxHashSet<usize>,
    alias_generation: Option<u64>,
    workers: FxHashMap<Key, Held>,
    /// Keys whose senders entries the next whole pass republishes, with the widest rank span each
    /// stood for; kept across an unwind so that pass catches up.
    dirty: FxHashMap<Key, u16>,
    /// Bound keys grouped by each binding's `filed` address; kept in lockstep with `workers`.
    by_url: FxHashMap<Box<str>, FxHashSet<Key>>,
    /// Pool listings naming each worker key; kept in lockstep with `known[*].lists[*]`.
    by_key: FxHashMap<Key, Vec<KeyListing>>,
    /// Pool-0 `Since::unobservable` members keyed by `LoadLimits::number`; kept in lockstep with `workers`.
    unobservable: Unobservable,
    expiries: BTreeSet<(u64, Key)>,
    parked: ParkedMap,
    expired_lists: ExpiredLists,
    /// Keys whose last read or restate failed, or that a sweep rebound, with any unread request
    /// snapshot; publications and sweeps force them, never `Update::Refresh`. A continuing key
    /// leaves only when a pass that reread and restated it ends, so an unwind keeps it (retire
    /// and a join's rebind remove it).
    retry: RetryMap,
    share_changed: bool,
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

fn index_unobservable_member(map: &mut Unobservable, key: Key, member: &Member) {
    if member.pool == 0 && member.unobservable {
        map.entry(member.load_limits.number())
            .or_default()
            .insert(key, Arc::clone(&member.since));
    }
}

pub(super) struct RetiredRoom {
    room: Arc<LoadLimits>,
    retired_log: Option<(Arc<str>, Box<[edges::Said]>)>,
}

/// Retired workers, rooms, pinned lists, pending staffing wakes, and caught panic payloads
/// deferred past
/// `kept` so wakes run before drops.
#[derive(Default)]
pub(crate) struct DeferredDrops {
    pub(crate) workers: Vec<Arc<dyn Worker>>,
    pub(crate) lists: Vec<Workers>,
    pub(crate) reopened: bool,
    pub(super) payloads: DeferredPayloads,
    pub(super) rooms: Vec<RetiredRoom>,
}

type DeferredOut<'a> = (
    &'a mut Vec<Arc<dyn Worker>>,
    &'a mut Vec<Workers>,
    &'a mut bool,
    &'a mut Vec<RetiredRoom>,
);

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
        for list in self.lists.drain(..) {
            if thread::panicking() || first.is_some() {
                contained(|| drop(list));
            } else {
                first = catch_unwind(AssertUnwindSafe(|| drop(list))).err();
            }
        }
        for RetiredRoom { room, retired_log } in self.rooms.drain(..) {
            if let Some((model, mut said)) = retired_log {
                let say = || room.say_retired(&mut said, &room.name, &model);
                if thread::panicking() || first.is_some() {
                    contained(say);
                } else {
                    first = catch_unwind(AssertUnwindSafe(say)).err();
                }
            }
            if thread::panicking() || first.is_some() {
                contained(|| drop(room));
            } else {
                first = catch_unwind(AssertUnwindSafe(|| drop(room))).err();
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
        if !self.workers.is_empty()
            || !self.lists.is_empty()
            || !self.payloads.payloads.is_empty()
            || !self.rooms.is_empty()
        {
            self.drain_drop();
        }
    }
}

type RebindIndex<'a> = (
    &'a mut FxHashMap<Box<str>, FxHashSet<Key>>,
    &'a mut BTreeSet<(u64, Key)>,
    &'a mut Unobservable,
);

/// Rebinds `held` and returns the old worker to drop after the pass publishes.
fn rebind_held(
    held: &mut Held,
    worker: &Arc<dyn Worker>,
    key: Key,
    (by_url, expiries, unobservable): RebindIndex<'_>,
) -> (Arc<dyn Worker>, bool) {
    let old_valid = held.valid_through;
    // Build incoming before touching the index so a panicking read leaves both unchanged.
    #[cfg(test)]
    tests::run_the_rebind_step(worker);
    let mut incoming = Held::of(worker);
    incoming.valid_through = 0;
    if held.filed != incoming.filed {
        unindex_url(by_url, &held.filed, key);
        index_url(by_url, &incoming.filed, key);
    }
    update_expiry(expiries, key, old_valid, 0);
    let (old, retired, reopened) = held.stand_as(incoming);
    for m in retired {
        if m.unobservable {
            unindex_unobservable(unobservable, m.load_limits.number(), key);
        }
    }
    (old, reopened)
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

#[derive(Clone, Copy)]
enum Prune<'a> {
    None,
    Many(&'a [(usize, usize, u16)]),
    All,
    Uncovered(&'a [(u64, usize, u16)]),
}

impl Prune<'_> {
    fn mask(&self, at: usize, pool: usize, known: &Known) -> u16 {
        match *self {
            Self::None => 0,
            Self::All => u16::MAX,
            Self::Many(ts) => ts
                .iter()
                .find(|x| (x.0, x.1) == (at, pool))
                .map_or(0, |x| x.2),
            Self::Uncovered(_) if known.slots[pool] == 0 => u16::MAX,
            Self::Uncovered(u) => slot_mask(u, known.load_limits.number(), pool),
        }
    }
}

pub(crate) type JoinList<'a> = (
    &'a Workers,
    Option<&'a Arc<()>>,
    &'a [WorkerId],
    Option<&'a [u32]>,
    u64,
);

pub(crate) type PoolJoin<'a> = (usize, JoinList<'a>);
pub(crate) type StaffPools<'a> = (
    &'a [Option<PoolJoin<'a>>],
    [u16; POOLS],
    bool,
    Option<&'a dyn ModelLists>,
);

enum Update<'a> {
    Join(
        Prune<'a>,
        Option<&'a Arc<LoadSnapshot>>,
        Option<&'a mut Option<Box<dyn Any + Send>>>,
    ),
    Publication,
    /// A named value aged out: restate those workers alone.
    Refresh,
    Sweep(Prune<'a>),
}

fn slot_mask(entries: &[(u64, usize, u16)], num: u64, pool: usize) -> u16 {
    entries
        .iter()
        .filter(|&&(n, p, _)| n == num && p == pool)
        .fold(0, |acc, &(_, _, m)| acc | m)
}

fn index_listed(
    by_key: &mut FxHashMap<Key, Vec<KeyListing>>,
    known: usize,
    pool: usize,
    entry: &Listed,
) {
    for &(pos, key) in &entry.keys {
        by_key.entry(key).or_default().push(KeyListing {
            known,
            pool,
            slot: entry.slot,
            labels: entry.labels,
            cut_id: entry.cut_id,
            list: Weak::clone(&entry.list),
            token: entry.token.clone(),
            pos,
        });
    }
}

fn unindex_listed(
    by_key: &mut FxHashMap<Key, Vec<KeyListing>>,
    known: usize,
    pool: usize,
    entry: &Listed,
) {
    for &(pos, key) in &entry.keys {
        let empty = by_key.get_mut(&key).is_some_and(|v| {
            if let Some(at) = v.iter().position(|e| {
                e.known == known
                    && e.pool == pool
                    && e.slot == entry.slot
                    && e.labels == entry.labels
                    && e.cut_id == entry.cut_id
                    && e.pos == pos
                    && e.list.ptr_eq(&entry.list)
                    && same_token(e.token.as_ref(), entry.token.as_ref())
            }) {
                v.swap_remove(at);
            }
            v.is_empty()
        });
        if empty {
            by_key.remove(&key);
        }
    }
}

fn dead_weak_workers() -> WeakWorkers {
    let empty: Workers = Arc::from([]);
    Arc::downgrade(&empty)
}

fn dead_weak_token() -> Weak<()> {
    let tok = Arc::new(());
    Arc::downgrade(&tok)
}

const fn slot_role(slot: u16) -> Option<Role> {
    const ROLES: [Role; 4] = [Role::Single, Role::Prefill, Role::Decode, Role::Encode];
    if slot == 0 {
        return None;
    }
    Some(ROLES[(slot.trailing_zeros() as usize) % 4])
}

fn record_expired(expired: &mut ExpiredLists, number: u64, pool: usize, entry: &Listed) {
    if entry.list.strong_count() != 0 {
        for &(_, key) in &entry.keys {
            expired
                .entry((number, pool, key))
                .or_default()
                .push(Weak::clone(&entry.list));
        }
    }
}

fn retain_listed(
    lists: &mut Vec<Listed>,
    by_key: &mut FxHashMap<Key, Vec<KeyListing>>,
    known: usize,
    pool: usize,
    mut keep: impl FnMut(&Listed) -> bool,
    mut on_removed: impl FnMut(&Listed),
) {
    let mut i = 0;
    while i < lists.len() {
        if keep(&lists[i]) {
            i += 1;
        } else {
            let removed = lists.remove(i);
            on_removed(&removed);
            unindex_listed(by_key, known, pool, &removed);
        }
    }
}

fn compact_provisional(
    lists: &mut Vec<Listed>,
    by_key: &mut FxHashMap<Key, Vec<KeyListing>>,
    known: usize,
    pool: usize,
    mut on_removed: impl FnMut(&Listed),
) {
    let (mut seen_nonempty, mut seen_empty) = ([0u8; 16], [0u8; 16]);
    let mut i = lists.len();
    while i > 0 {
        i -= 1;
        let entry = &lists[i];
        if entry.confirmed {
            continue;
        }
        let slot_idx = entry.slot.trailing_zeros() as usize;
        let bit = 1u8 << (entry.source & 7);
        let empty = entry.keys.is_empty();
        let superseded = slot_idx < seen_nonempty.len()
            && if empty {
                (seen_empty[slot_idx] | seen_nonempty[slot_idx]) & bit != 0
            } else {
                seen_nonempty[slot_idx] & bit != 0
            };
        if slot_idx < seen_nonempty.len() {
            if empty {
                seen_empty[slot_idx] |= bit;
            } else {
                seen_nonempty[slot_idx] |= bit;
            }
        }
        if superseded && !entry.live() {
            let removed = lists.remove(i);
            on_removed(&removed);
            unindex_listed(by_key, known, pool, &removed);
        }
    }
}

fn same_listed(standing: &[Listed], covered: u16, lists: &[(OwnedPoolList, u16, u64)]) -> bool {
    let mut cur = standing.iter().filter(|e| e.slot & covered != 0);
    for ((w, tok, _, c), slot, labels) in lists {
        let Some(e) = cur.next() else {
            return false;
        };
        let cut_ok = c.as_deref().map_or_else(
            || e.keys.len() == w.len(),
            |cut| {
                e.keys.len() == cut.len()
                    && e.keys.iter().zip(cut).all(|(&(pos, _), &at)| pos == at)
            },
        );
        let tok_weak = tok.as_ref().map(Arc::downgrade);
        if !e.live()
            || e.slot != *slot
            || e.labels != Some(*labels)
            || e.cut_id != *labels
            || !e.list.ptr_eq(&Arc::downgrade(w))
            || !same_token(e.token.as_ref(), tok_weak.as_ref())
            || !cut_ok
        {
            return false;
        }
    }
    cur.next().is_none()
}

fn push_listed(standing: &mut Vec<Listed>, entry: Listed) -> bool {
    if let Some(existing) = standing.iter_mut().find(|e| {
        e.list.ptr_eq(&entry.list)
            && same_token(e.token.as_ref(), entry.token.as_ref())
            && *e.keys == *entry.keys
            && e.slot == entry.slot
            && e.labels == entry.labels
            && e.cut_id == entry.cut_id
    }) {
        existing.confirmed |= entry.confirmed;
        return false;
    }
    standing.push(entry);
    true
}

type AliasCache = FxHashMap<usize, Option<Option<Arc<str>>>>;
type EnterList<'a> = (
    &'a Workers,
    Option<&'a Arc<()>>,
    &'a [WorkerId],
    Option<&'a [u32]>,
);
type EnterOut<'a> = (
    &'a mut AliasCache,
    &'a mut Vec<Arc<dyn Worker>>,
    &'a mut bool,
    &'a mut DeferredPayloads,
);

fn serves_canonical(worker: &Arc<dyn Worker>, model: &str) -> bool {
    let mut has_cards = false;
    let matched = worker.any_model(&mut |card| {
        has_cards = true;
        card.id == model
    });
    matched || (!has_cards && worker.model_id() == model)
}

/// Whether `worker` serves `model`, an alias of `target` when one is given: by the worker's own
/// published models, else the host's index, else its cards. `None` when a read panicked.
fn worker_serves(
    (model, target): (&str, Option<&str>),
    worker: &Arc<dyn Worker>,
    lists: Option<&dyn ModelLists>,
    payloads: &mut DeferredPayloads,
) -> Option<bool> {
    let canonical = target.unwrap_or(model);
    if let Some(ok) = caught(|| worker.published_under(canonical), payloads)? {
        return Some(ok);
    }
    // The host is asked by the alias's own name: it reads the literal `unknown` as every worker.
    let listed = match lists {
        Some(lists) => caught(|| lists.model_has_worker(model, worker), payloads)?,
        None => None,
    };
    match listed {
        Some(ok) => Some(ok),
        None if target.is_some() => Some(false),
        None => caught(|| serves_canonical(worker, model), payloads),
    }
}

/// A request-path join: the known it staffed, the lists it was handed, and the pools it joined.
type Placed<'a> = (usize, &'a [Option<PoolJoin<'a>>], u8);

/// Whether `entry`, listed for known `at` in `pool`, is a list that join was just handed.
fn handed_now((known, pools, joined): Placed<'_>, at: usize, pool: usize, entry: &Listed) -> bool {
    let same = |&(p, (ws, ..)): &PoolJoin<'_>| p == pool && entry.list.ptr_eq(&Arc::downgrade(ws));
    at == known && joined & (1 << pool) != 0 && pools.iter().flatten().any(same)
}

fn set_alias_target(
    idx: usize,
    known: &mut Known,
    aliased_known: &mut FxHashSet<usize>,
    target: Option<Arc<str>>,
) {
    let is = target.is_some();
    known.alias_target = target;
    if is {
        aliased_known.insert(idx);
    } else {
        aliased_known.remove(&idx);
    }
}

fn cached_alias(
    at: usize,
    model: &str,
    lists: &dyn ModelLists,
    cache: &mut AliasCache,
    payloads: &mut DeferredPayloads,
) -> Option<Option<Arc<str>>> {
    match cache.entry(at) {
        Entry::Occupied(e) => e.get().clone(),
        Entry::Vacant(e) => e
            .insert(caught(|| lists.resolve_model_alias(model), payloads))
            .clone(),
    }
}

type Senders = table::PersistentMap<Key, Arc<[Arc<Since>]>>;
type ListedSet = table::PersistentMap<WorkerId, ()>;

const SMALL_ROOMS: usize = 8;
const DEMOTE_ROOMS: usize = SMALL_ROOMS / 2;
const KNOWN_SHRINK_CAP: usize = 64;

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

    fn without(&self, adm: usize, known: &[Known], batch: &[usize], remaining: usize) -> Self {
        if remaining == 0 {
            return Self::Empty;
        }
        match self {
            Self::Empty => Self::Empty,
            Self::Single(name, lim) => {
                debug_assert!(batch.is_empty());
                Self::Single(Arc::clone(name), Arc::clone(lim))
            }
            Self::Small(entries) => {
                let mut kept = Vec::with_capacity(remaining);
                for (name, lim) in entries {
                    if !batch.iter().any(|&idx| *known[idx].model == **name) {
                        kept.push((Arc::clone(name), Arc::clone(lim)));
                    }
                }
                Self::from_small(kept)
            }
            Self::Map(_) if remaining <= DEMOTE_ROOMS => {
                let mut kept = Vec::with_capacity(remaining);
                for (idx, entry) in known.iter().enumerate() {
                    if entry.admission == adm && batch.binary_search(&idx).is_err() {
                        kept.push((Arc::clone(&entry.model), Arc::clone(&entry.load_limits)));
                    }
                }
                Self::from_small(kept)
            }
            Self::Map(map) => {
                let mut next = map.clone();
                for &idx in batch {
                    next.remove(&known[idx].model);
                }
                Self::Map(next)
            }
        }
    }

    fn from_small(mut entries: Vec<(Arc<str>, Arc<LoadLimits>)>) -> Self {
        match entries.len() {
            0 => Self::Empty,
            1 => match entries.pop() {
                Some((name, lim)) => Self::Single(name, lim),
                None => Self::Empty,
            },
            _ => Self::Small(entries.into_boxed_slice()),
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
    name: Arc<str>,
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
    view_lists: ViewLists,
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
            view_lists: ViewLists::default(),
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

    pub(crate) fn set_view_lists(&mut self, view_lists: ViewLists) {
        self.view_lists = view_lists;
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

    pub(crate) fn limited_name_of(&self, at: u32) -> Option<&Arc<str>> {
        let limited = self.limited_of_binding.get(at as usize).copied();
        let limited = limited.flatten().and_then(|at| self.limited.get(at))?;
        Some(&limited.name)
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

    pub(crate) fn sizes_prefill_sends_at(&self, at: u32) -> bool {
        let ok = |r: &LoadLimitRule| r.pool == 0 && (r.terms.sizes_sends() || r.left.is_some());
        let list = &self.admissions;
        self.of_binding(at)
            .is_some_and(|i| list.get(i).is_some_and(|a| a.rules.iter().any(ok)))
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
            last_cursor,
            ..
        } = &mut *kept;
        expiries.clear();
        for (&key, held) in workers.iter_mut() {
            held.forget_report();
            held.valid_through = 0;
            expiries.insert((0, key));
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
            alias_target: None,
            load_limits: Arc::clone(&load_limits),
            lists: Default::default(),
            slots: [0; POOLS],
            refresh: [0; POOLS],
            staff_seq: [0; POOLS],
            said,
        });
        // Publish last so lock-free readers see a room already registered in `kept.known`.
        of.rooms.store(next);
        load_limits
    }

    /// Lists join their pools' live lists in one `kept` turn so no concurrent pass observes a
    /// mid-batch pair as unstaffed. Only label matches contribute reports and sends (`cut` in
    /// ascending order, or `None` for the whole list).
    #[cfg(test)]
    pub(crate) fn staffed_into_pools(
        &self,
        load_limits: &Arc<LoadLimits>,
        pools: &[Option<PoolJoin<'_>>],
        loads: Option<&Arc<LoadSnapshot>>,
        (clock, now): (&DecisionClock, Instant),
        deferred: &mut DeferredDrops,
        hooks: (impl FnMut(usize) -> bool, impl FnMut(usize)),
    ) -> (bool, u64) {
        let mut slots = [0; POOLS];
        for &(pool, _) in pools.iter().flatten() {
            slots[pool] = default_pool_slot(pool);
        }
        self.staffed_into_pools_with(
            load_limits,
            (pools, slots, true, None),
            loads,
            (clock, now),
            deferred,
            hooks,
        )
    }

    pub(crate) fn staffed_into_pools_with(
        &self,
        load_limits: &Arc<LoadLimits>,
        (pools, slots, opaque_cut, lists): StaffPools<'_>,
        loads: Option<&Arc<LoadSnapshot>>,
        (clock, now): (&DecisionClock, Instant),
        deferred: &mut DeferredDrops,
        (mut should_join, mut commit): (impl FnMut(usize) -> bool, impl FnMut(usize)),
    ) -> (bool, u64) {
        let DeferredDrops {
            workers,
            lists: deferred_lists,
            reopened,
            payloads,
            rooms,
        } = deferred;
        let mut defer = LoadDefer::enter(payloads);
        let before = defer.sink().faults;
        let mut join_panic = None;
        let mut restate_panic = None;
        let mut kept = self.kept.lock();
        let Some(&known_idx) = kept.known_by_number.get(&load_limits.number()) else {
            return (false, 0);
        };
        let mut joined = 0_u8;
        let mut resolved_aliases = AliasCache::default();
        let mut alias_gen = None;
        let mut read_alias_gen = false;
        for &(pool, list) in pools.iter().flatten() {
            if !should_join(pool) {
                continue;
            }
            if !read_alias_gen {
                read_alias_gen = true;
                alias_gen = lists.and_then(|provider| {
                    caught(|| provider.model_alias_generation(), defer.sink()).flatten()
                });
            }
            let step = || {
                self.join_pool(
                    &mut kept,
                    known_idx,
                    load_limits,
                    (pool, slots[pool], opaque_cut, lists),
                    list,
                    (&mut resolved_aliases, workers, reopened, defer.sink()),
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
        let woke = if joined != 0 {
            if let Some(provider) = lists {
                self.reconcile_changed_aliases(
                    &mut kept,
                    (provider, alias_gen),
                    Some((known_idx, pools, joined)),
                    &mut resolved_aliases,
                    defer.sink(),
                );
            }
            #[cfg(test)]
            tests::run_the_staff_step();
            let prune = if lists.is_some() {
                Prune::None
            } else {
                Prune::All
            };
            let update = Update::Join(prune, loads, Some(&mut restate_panic));
            let woke = self.restated(
                &mut kept,
                update,
                Some((workers, deferred_lists, reopened, rooms)),
                defer.sink(),
                clock,
                now,
            );
            if restate_panic.is_none() {
                for pool in 0..POOLS {
                    if joined & (1 << pool) != 0 {
                        commit(pool);
                    }
                }
            }
            woke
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
        drop(kept);
        drop(defer);
        if let Some(panic) = join_panic {
            resume_unwind(panic);
        }
        (woke, faults)
    }

    fn join_pool(
        &self,
        kept: &mut Kept,
        known_idx: usize,
        load_limits: &Arc<LoadLimits>,
        (pool, slot, opaque_cut, lists): (usize, u16, bool, Option<&dyn ModelLists>),
        (workers, live, ids, cut, cut_id): JoinList<'_>,
        (resolved_aliases, out_workers, reopened, payloads): EnterOut<'_>,
    ) {
        kept.known[known_idx].slots[pool] |= slot;
        if let Some(provider) = lists {
            let k = &kept.known[known_idx];
            if k.model.as_ref() != UNKNOWN_MODEL_ID
                && k.alias_target.is_none()
                && workers
                    .first()
                    .is_some_and(|w| !serves_canonical(w, &k.model))
            {
                if let Some(Some(target)) =
                    cached_alias(known_idx, &k.model, provider, resolved_aliases, payloads)
                {
                    let Kept {
                        known,
                        aliased_known,
                        ..
                    } = kept;
                    set_alias_target(
                        known_idx,
                        &mut known[known_idx],
                        aliased_known,
                        Some(target),
                    );
                }
            }
        }
        let meta = EnterMeta {
            known: known_idx,
            pool,
            slot,
            labels: (!opaque_cut).then_some(cut_id),
            cut_id,
            confirmed: false,
        };
        let (entry, resumed_parked) = self.enter_one(
            kept,
            (load_limits, meta, lists),
            (workers, live, ids, cut),
            (resolved_aliases, out_workers, reopened, payloads),
        );
        let Kept {
            known,
            by_key,
            parked,
            expired_lists,
            ..
        } = kept;
        let k = &mut known[known_idx];
        let added = push_listed(&mut k.lists[pool], entry);
        if added {
            if let Some(pushed) = k.lists[pool].last() {
                index_listed(by_key, known_idx, pool, pushed);
            }
        }
        if lists.is_some() {
            let dead = k.lists[pool]
                .iter()
                .filter(|e| !e.live())
                .fold(0, |acc, e| acc | e.slot);
            if added || dead != 0 {
                k.refresh[pool] |= slot | dead;
                k.staff_seq[pool] = k.staff_seq[pool].wrapping_add(1);
            }
            let number = k.load_limits.number();
            compact_provisional(&mut k.lists[pool], by_key, known_idx, pool, |removed| {
                record_expired(expired_lists, number, pool, removed);
            });
        }
        for pk in resumed_parked {
            parked.remove(&pk);
        }
    }

    fn reconcile_changed_aliases(
        &self,
        kept: &mut Kept,
        (lists, alias_gen): (&dyn ModelLists, Option<u64>),
        placed: Option<Placed<'_>>,
        resolved: &mut AliasCache,
        payloads: &mut DeferredPayloads,
    ) {
        if kept.aliased_known.is_empty() {
            kept.alias_generation = alias_gen;
            return;
        }
        if alias_gen.is_some() && kept.alias_generation == alias_gen {
            return;
        }
        let indices: Vec<usize> = kept.aliased_known.iter().copied().collect();
        let wake = self.in_flight_wake.get();
        // The keys a request-path join entered, and the canonical model its lists stand for.
        let entered = placed.map(|placed| {
            let k = &kept.known[placed.0];
            let pools = k.lists.iter().enumerate();
            let handed = pools.flat_map(|(pool, ls)| {
                ls.iter()
                    .filter(move |e| handed_now(placed, placed.0, pool, e))
            });
            let keys: FxHashSet<Key> = handed
                .flat_map(|e| e.keys.iter().map(|&(_, key)| key))
                .collect();
            let canonical = k.alias_target.is_none() && k.model.as_ref() != UNKNOWN_MODEL_ID;
            (keys, canonical.then(|| Arc::clone(&k.model)))
        });
        let mut member_of: FxHashMap<Key, FxHashSet<(u64, usize)>> = FxHashMap::default();
        let mut all_checked = true;
        for at in indices {
            let Some(prev) = kept.known[at].alias_target.as_deref() else {
                kept.aliased_known.remove(&at);
                continue;
            };
            let Some(cur) = cached_alias(at, &kept.known[at].model, lists, resolved, payloads)
            else {
                all_checked = false;
                continue;
            };
            if cur.as_deref() == Some(prev) {
                continue;
            }
            let Kept {
                known,
                aliased_known,
                workers,
                dirty,
                by_key,
                unobservable,
                expired_lists,
                ..
            } = kept;
            let k = &mut known[at];
            let number = k.load_limits.number();
            let names = (&*k.model, cur.as_deref());
            let proven = entered
                .as_ref()
                .is_some_and(|(_, model)| model.as_deref() == Some(names.1.unwrap_or(names.0)));
            let mut at_deferred = false;
            for pool in 0..POOLS {
                if k.slots[pool] != 0 {
                    k.refresh[pool] |= k.slots[pool];
                    k.staff_seq[pool] = k.staff_seq[pool].wrapping_add(1);
                }
                if k.lists[pool].is_empty() {
                    continue;
                }
                let old_lists = std::mem::take(&mut k.lists[pool]);
                let mut placeholder_meta: Option<(u16, u8, Option<u64>, u64)> = None;
                for old in old_lists {
                    if placeholder_meta.is_none() {
                        placeholder_meta = Some((old.slot, old.source, old.labels, old.cut_id));
                    }
                    // On the request path, keep a still-live listing of another retargeted alias
                    // until the refresh this pass marks, so unchanged dual-target workers stay
                    // counted while any eligible key this join entered rejoins immediately.
                    if placed.is_some_and(|p| p.0 != at) && cur.is_some() && old.live() {
                        at_deferred = true;
                        all_checked = false;
                        if let (Some((own, _)), Some(role), Some(mask)) =
                            (entered.as_ref(), slot_role(old.slot), old.labels)
                        {
                            let listed_here = |e: &KeyListing| {
                                e.known == at
                                    && e.pool == pool
                                    && e.slot == old.slot
                                    && e.labels == old.labels
                                    && e.cut_id == old.cut_id
                                    && e.list.ptr_eq(&old.list)
                                    && same_token(e.token.as_ref(), old.token.as_ref())
                            };
                            for &key in own {
                                if !by_key
                                    .get(&key)
                                    .is_some_and(|entries| entries.iter().any(listed_here))
                                {
                                    continue;
                                }
                                let Some(held) = workers.get_mut(&key).filter(|h| h.role == role)
                                else {
                                    continue;
                                };
                                let labels = || &held.worker.metadata().spec.labels;
                                let fits =
                                    || mask == 0 || self.view_lists.matches_mask(labels(), mask);
                                let serves = match caught(fits, payloads) {
                                    Some(true) if !proven => {
                                        worker_serves(names, &held.worker, Some(lists), payloads)
                                    }
                                    read => read,
                                };
                                if serves != Some(true) {
                                    continue;
                                }
                                let of = member_of.entry(key).or_insert_with(|| {
                                    let of = held.of.iter();
                                    of.map(|m| (m.load_limits.number(), m.pool)).collect()
                                });
                                if of.insert((number, pool)) {
                                    let join =
                                        || held.join(&k.load_limits, pool, key, wake, false, None);
                                    if caught(join, payloads).is_none() {
                                        of.remove(&(number, pool));
                                        continue;
                                    }
                                    mark_dirty(dirty, key, held.ranks);
                                    if let Some(m) = held.of.last() {
                                        index_unobservable_member(unobservable, key, m);
                                    }
                                }
                            }
                        }
                        k.lists[pool].push(old);
                        continue;
                    }
                    // Every read comes first, under `caught`: a listing whose read panics stays
                    // listed and indexed as it is, until the refresh this pass owes its slot.
                    let stay = 'read: {
                        if placed.is_some_and(|placed| handed_now(placed, at, pool, &old)) {
                            break 'read Some(None);
                        }
                        // Only off the request path is a live list read whole.
                        let whole_read = placed.is_none() && !old.keys.is_empty();
                        if let Some(live) = whole_read.then(|| old.upgrade()).flatten() {
                            let mut whole = true;
                            for &(pos, _) in &*old.keys {
                                let worker = live.get(pos as usize);
                                match worker.map(|w| worker_serves(names, w, Some(lists), payloads))
                                {
                                    Some(Some(true)) => {}
                                    Some(None) => break 'read None,
                                    _ => {
                                        whole = false;
                                        break;
                                    }
                                }
                            }
                            if whole {
                                break 'read Some(None);
                            }
                        }
                        let mut keys = Vec::new();
                        let (Some(role), Some(mask)) = (slot_role(old.slot), old.labels) else {
                            break 'read Some(Some(keys));
                        };
                        for &(_, key) in &*old.keys {
                            if entered.as_ref().is_some_and(|(own, _)| !own.contains(&key)) {
                                continue;
                            }
                            let Some(held) = workers.get(&key).filter(|held| held.role == role)
                            else {
                                continue;
                            };
                            let labels = || &held.worker.metadata().spec.labels;
                            let fits = || mask == 0 || self.view_lists.matches_mask(labels(), mask);
                            let serves = match caught(fits, payloads) {
                                Some(true) if !proven => {
                                    worker_serves(names, &held.worker, Some(lists), payloads)
                                }
                                read => read,
                            };
                            match serves {
                                Some(true) => keys.push(key),
                                Some(false) => {}
                                None => break 'read None,
                            }
                        }
                        Some(Some(keys))
                    };
                    let keys = match stay {
                        Some(Some(keys)) => keys,
                        whole => {
                            if whole.is_none() {
                                all_checked = false;
                                at_deferred = true;
                            }
                            k.lists[pool].push(old);
                            continue;
                        }
                    };
                    unindex_listed(by_key, at, pool, &old);
                    record_expired(expired_lists, number, pool, &old);
                    let mut kept_keys: Vec<(u32, Key)> = Vec::with_capacity(keys.len());
                    for key in keys {
                        let Some(held) = workers.get_mut(&key) else {
                            continue;
                        };
                        let of = member_of.entry(key).or_insert_with(|| {
                            let of = held.of.iter();
                            of.map(|m| (m.load_limits.number(), m.pool)).collect()
                        });
                        if of.insert((number, pool)) {
                            let join = || held.join(&k.load_limits, pool, key, wake, false, None);
                            if caught(join, payloads).is_none() {
                                of.remove(&(number, pool));
                                continue;
                            }
                            mark_dirty(dirty, key, held.ranks);
                            if let Some(m) = held.of.last() {
                                index_unobservable_member(unobservable, key, m);
                            }
                        }
                        kept_keys.push((kept_keys.len() as u32, key));
                    }
                    if !kept_keys.is_empty() {
                        let reconciled = Listed {
                            list: dead_weak_workers(),
                            token: Some(dead_weak_token()),
                            keys: kept_keys.into_boxed_slice(),
                            slot: old.slot,
                            source: old.source,
                            labels: old.labels,
                            cut_id: old.cut_id,
                            confirmed: false,
                        };
                        if push_listed(&mut k.lists[pool], reconciled) {
                            if let Some(pushed) = k.lists[pool].last() {
                                index_listed(by_key, at, pool, pushed);
                            }
                        }
                    }
                }
                if k.lists[pool].is_empty() && cur.is_some() {
                    if let Some((slot, source, labels, cut_id)) = placeholder_meta {
                        let placeholder = Listed {
                            list: dead_weak_workers(),
                            token: Some(dead_weak_token()),
                            keys: Box::default(),
                            slot,
                            source,
                            labels,
                            cut_id,
                            confirmed: false,
                        };
                        let _ = push_listed(&mut k.lists[pool], placeholder);
                    }
                }
            }
            if !at_deferred {
                set_alias_target(at, k, aliased_known, cur);
            }
        }
        if all_checked {
            kept.alias_generation = alias_gen;
        }
    }

    pub(crate) fn unlisted_pools(&self, provider: &dyn ModelLists) -> (Vec<UnlistedPool>, u64) {
        let mut payloads = DeferredPayloads::default();
        let mut defer = LoadDefer::enter(&mut payloads);
        let mut out = Vec::new();
        {
            let mut kept = self.kept.lock();
            let alias_gen = caught(|| provider.model_alias_generation(), defer.sink()).flatten();
            let check_aliases = !kept.aliased_known.is_empty()
                && !(alias_gen.is_some() && kept.alias_generation == alias_gen);
            if check_aliases {
                let indices: Vec<usize> = kept.aliased_known.iter().copied().collect();
                for at in indices {
                    let k = &mut kept.known[at];
                    let alias_changed = k.alias_target.as_deref().is_some_and(|prev| {
                        caught(|| provider.resolve_model_alias(&k.model), defer.sink())
                            .is_some_and(|cur| cur.as_deref() != Some(prev))
                    });
                    if alias_changed {
                        for pool in 0..POOLS {
                            if k.slots[pool] != 0 {
                                k.refresh[pool] |= k.slots[pool];
                            }
                        }
                    }
                }
            }
            for k in &kept.known {
                for (pool, lists) in k.lists.iter().enumerate() {
                    if k.slots[pool] == 0 {
                        continue;
                    }
                    let (mut ask, mut present) = (k.refresh[pool], 0u16);
                    for e in lists {
                        present |= e.slot;
                        if !e.live() || e.keys.is_empty() {
                            ask |= e.slot;
                        }
                    }
                    ask |= k.slots[pool] & !present;
                    if ask != 0 {
                        let lim = Arc::clone(&k.load_limits);
                        out.push((
                            k.admission,
                            Arc::clone(&k.model),
                            lim,
                            pool,
                            ask,
                            k.staff_seq[pool],
                        ));
                    }
                }
            }
        }
        let faults = defer.sink().faults;
        drop(defer);
        (out, faults)
    }

    pub(crate) fn restaff_pools(
        &self,
        batches: &[PoolRestaff],
        provider: &dyn ModelLists,
        loads: Option<&Arc<LoadSnapshot>>,
        (clock, now): (&DecisionClock, Instant),
        deferred: &mut DeferredDrops,
    ) -> (bool, bool, u64) {
        let DeferredDrops {
            workers,
            lists: deferred_lists,
            reopened,
            payloads,
            rooms,
        } = deferred;
        let mut defer = LoadDefer::enter(payloads);
        let mut kept = self.kept.lock();
        let before = defer.sink().faults;
        let mut applied = Vec::new();
        let mut conflicted = false;
        let mut resolved_aliases = AliasCache::default();
        let alias_gen = caught(|| provider.model_alias_generation(), defer.sink()).flatten();
        for (lim, pool, covered, seq, lists) in batches {
            let Some(&idx) = kept.known_by_number.get(&lim.number()) else {
                continue;
            };
            if *covered == 0 {
                continue;
            }
            if kept.known[idx].staff_seq[*pool] != *seq {
                conflicted = true;
                continue;
            }
            if same_listed(&kept.known[idx].lists[*pool], *covered, lists) {
                let Kept {
                    known,
                    aliased_known,
                    ..
                } = &mut *kept;
                let k = &mut known[idx];
                for entry in &mut k.lists[*pool] {
                    if entry.slot & *covered != 0 {
                        entry.confirmed = true;
                    }
                }
                k.refresh[*pool] &= !*covered;
                if k.model.as_ref() != UNKNOWN_MODEL_ID {
                    if !k.lists.iter().flatten().any(|e| !e.keys.is_empty()) {
                        set_alias_target(idx, k, aliased_known, None);
                    } else if let Some(target) =
                        cached_alias(idx, &k.model, provider, &mut resolved_aliases, defer.sink())
                    {
                        set_alias_target(idx, k, aliased_known, target);
                    }
                }
                continue;
            }
            let mut entered = Vec::with_capacity(lists.len());
            let mut resumed_parked = Vec::new();
            for ((ws, live, ids, cut), slot, labels) in lists {
                let one = (ws, live.as_ref(), &**ids, cut.as_deref());
                let meta = EnterMeta {
                    known: idx,
                    pool: *pool,
                    slot: *slot,
                    labels: Some(*labels),
                    cut_id: *labels,
                    confirmed: true,
                };
                let (entry, resumed) = self.enter_one(
                    &mut kept,
                    (lim, meta, Some(provider)),
                    one,
                    (&mut resolved_aliases, workers, reopened, defer.sink()),
                );
                entered.push(entry);
                resumed_parked.extend(resumed);
            }
            let Kept {
                known,
                aliased_known,
                by_key,
                parked,
                expired_lists,
                ..
            } = &mut *kept;
            let k = &mut known[idx];
            let number = k.load_limits.number();
            retain_listed(
                &mut k.lists[*pool],
                by_key,
                idx,
                *pool,
                |e| e.slot & *covered == 0,
                |removed| record_expired(expired_lists, number, *pool, removed),
            );
            for entry in entered {
                if push_listed(&mut k.lists[*pool], entry) {
                    if let Some(pushed) = k.lists[*pool].last() {
                        index_listed(by_key, idx, *pool, pushed);
                    }
                }
            }
            for pk in resumed_parked {
                parked.remove(&pk);
            }
            k.refresh[*pool] &= !*covered;
            if k.model.as_ref() != UNKNOWN_MODEL_ID {
                if !k.lists.iter().flatten().any(|e| !e.keys.is_empty()) {
                    set_alias_target(idx, k, aliased_known, None);
                } else if let Some(target) =
                    cached_alias(idx, &k.model, provider, &mut resolved_aliases, defer.sink())
                {
                    set_alias_target(idx, k, aliased_known, target);
                }
            }
            applied.push((idx, *pool, *covered));
        }
        if applied.is_empty() {
            return (false, conflicted, defer.sink().faults - before);
        }
        self.reconcile_changed_aliases(
            &mut kept,
            (provider, alias_gen),
            None,
            &mut resolved_aliases,
            defer.sink(),
        );
        let up = Update::Join(Prune::Many(&applied), loads, None);
        let _reopened = self.restated(
            &mut kept,
            up,
            Some((workers, deferred_lists, reopened, rooms)),
            defer.sink(),
            clock,
            now,
        );
        (true, conflicted, defer.sink().faults - before)
    }

    fn enter_one(
        &self,
        kept: &mut Kept,
        (load_limits, meta, lists): (&Arc<LoadLimits>, EnterMeta, Option<&dyn ModelLists>),
        (workers, live, ids, cut): EnterList<'_>,
        (resolved_aliases, out_workers, reopened, payloads): EnterOut<'_>,
    ) -> (Listed, Vec<ParkedKey>) {
        let Kept {
            known,
            known_by_number,
            aliased_known: kept_aliased,
            workers: held,
            dirty,
            by_url,
            by_key,
            unobservable,
            expiries,
            parked,
            retry,
            ..
        } = kept;
        let mut wires = WireModes::NONE;
        let ranks = workers.iter().map(|worker| {
            let spec = &worker.metadata().spec;
            wires = wires.union(WireModes::from(spec.connection_mode));
            stated_rank(spec)
        });
        let of_the_cut = |place: &u32| cut.is_none_or(|cut| cut.binary_search(place).is_ok());
        let keys = (0..).zip(ids.iter().copied().zip(ranks));
        let listed = keys.zip(workers.iter());
        let members: Vec<_> = listed.filter(|((place, _), _)| of_the_cut(place)).collect();
        let keys: Box<[(u32, Key)]> = members.iter().map(|(key, _)| *key).collect();
        let wake = self.in_flight_wake.get();
        let mut resumed_parked = Vec::new();
        let mut aliased_known: Vec<(usize, Arc<str>)> = Vec::new();
        for ((_, key), worker) in members {
            let mut rebound = false;
            let held = match held.entry(key) {
                Entry::Occupied(entry) => {
                    let held = entry.into_mut();
                    if !held.holds(worker) {
                        // The last list asked wins, even an older registration; unready, it does
                        // not count. After its list drops, a whole pass can restore the current
                        // object; a sweep rebind reads `latest` if a snapshot is kept.
                        let mut rejoin = FxHashSet::default();
                        rejoin.insert((meta.known, meta.pool));
                        let mut live_at = FxHashSet::default();
                        let mut dead_eligible = FxHashSet::default();
                        let spec = &worker.metadata().spec;
                        let same_role = stated_role(spec) == held.role;
                        if let Some(entries) = by_key.get(&key) {
                            for e in entries {
                                #[cfg(test)]
                                tests::count_rebind_probe();
                                if (e.known, e.pool) == (meta.known, meta.pool) {
                                    continue;
                                }
                                if let Some(live) = e.upgrade() {
                                    live_at.insert((e.known, e.pool));
                                    if live
                                        .get(e.pos as usize)
                                        .is_some_and(|w| Arc::ptr_eq(w, worker))
                                    {
                                        rejoin.insert((e.known, e.pool));
                                    }
                                } else if same_role
                                    && e.labels.is_some_and(|mask| {
                                        self.view_lists.matches_mask(&spec.labels, mask)
                                    })
                                {
                                    dead_eligible.insert((e.known, e.pool));
                                }
                            }
                        }
                        if same_role && !dead_eligible.is_empty() {
                            let mut target_confirmed: FxHashMap<Arc<str>, bool> =
                                FxHashMap::default();
                            for &(k, _) in &rejoin {
                                let k = &known[k];
                                // A wildcard list names every worker: no proof of the literal ID.
                                if k.alias_target.is_none() && k.model.as_ref() != UNKNOWN_MODEL_ID
                                {
                                    target_confirmed.insert(Arc::clone(&k.model), true);
                                }
                            }
                            for m in &held.of {
                                let Some(&at) = known_by_number.get(&m.load_limits.number()) else {
                                    continue;
                                };
                                if live_at.contains(&(at, m.pool))
                                    || rejoin.contains(&(at, m.pool))
                                    || !dead_eligible.contains(&(at, m.pool))
                                {
                                    continue;
                                }
                                let model = &known[at].model;
                                if model.as_ref() == UNKNOWN_MODEL_ID {
                                    rejoin.insert((at, m.pool));
                                    continue;
                                }
                                let resolved = match lists {
                                    Some(lists) => {
                                        let Some(alias) = cached_alias(
                                            at,
                                            model,
                                            lists,
                                            resolved_aliases,
                                            payloads,
                                        ) else {
                                            continue;
                                        };
                                        alias
                                    }
                                    None => None,
                                };
                                #[cfg(test)]
                                {
                                    if resolved.is_some() {
                                        tests::count_rebind_probe();
                                    }
                                }
                                let canonical = resolved.as_ref().unwrap_or(model);
                                let confirmed = match target_confirmed.get(canonical).copied() {
                                    Some(ok) => ok,
                                    None => {
                                        let names = (model.as_ref(), resolved.as_deref());
                                        let Some(ok) =
                                            worker_serves(names, worker, lists, payloads)
                                        else {
                                            continue;
                                        };
                                        target_confirmed.insert(Arc::clone(canonical), ok);
                                        ok
                                    }
                                };
                                if confirmed {
                                    rejoin.insert((at, m.pool));
                                    aliased_known.extend(resolved.map(|target| (at, target)));
                                }
                            }
                        }
                        mark_dirty(dirty, key, held.ranks);
                        let idx = (&mut *by_url, &mut *expiries, &mut *unobservable);
                        let (old, woke) = rebind_held(held, worker, key, idx);
                        out_workers.push(old);
                        if woke {
                            *reopened = true;
                        }
                        mark_dirty(dirty, key, held.ranks);
                        retry.remove(&key);
                        held.of.reserve(rejoin.len());
                        for &(at, p) in &rejoin {
                            let pk_rejoin =
                                (at == meta.known && p == meta.pool).then_some((workers, &*parked));
                            if let Some(Some(pk)) =
                                held.join(&known[at].load_limits, p, key, wake, false, pk_rejoin)
                            {
                                resumed_parked.push(pk);
                            }
                            if let Some(m) = held.of.last() {
                                index_unobservable_member(unobservable, key, m);
                            }
                        }
                        rebound = true;
                    }
                    held
                }
                Entry::Vacant(entry) => {
                    let incoming = Held::of(worker);
                    index_url(by_url, &incoming.filed, key);
                    entry.insert(incoming)
                }
            };
            if !rebound {
                if let Some(resumed) = held.join(
                    load_limits,
                    meta.pool,
                    key,
                    wake,
                    true,
                    Some((workers, parked)),
                ) {
                    mark_dirty(dirty, key, held.ranks);
                    if let Some(pk) = resumed {
                        resumed_parked.push(pk);
                    }
                    if let Some(m) = held.of.last() {
                        index_unobservable_member(unobservable, key, m);
                    }
                }
            }
        }
        for (at, target) in aliased_known {
            if known[at].alias_target.is_none() {
                set_alias_target(at, &mut known[at], kept_aliased, Some(target));
            }
        }
        // From the new generation on, placements whose lists include these IDs owe sends.
        self.list(keys.iter().map(|(_, (id, _))| *id));
        (
            Listed {
                list: Arc::downgrade(workers),
                token: live.map(Arc::downgrade),
                keys,
                slot: meta.slot,
                source: wires.bits(),
                labels: meta.labels,
                cut_id: meta.cut_id,
                confirmed: meta.confirmed,
            },
            resumed_parked,
        )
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
        self.swept_with(clock, now, Prune::All, &[], false)
            .unwrap_or_default()
    }

    pub(crate) fn swept_for_lists(
        &self,
        clock: &DecisionClock,
        now: Instant,
        uncovered: &[(u64, usize, u16)],
        failed: &[(u64, usize, u16)],
        retry: bool,
    ) -> Result<(DeferredDrops, u64), ()> {
        self.swept_with(clock, now, Prune::Uncovered(uncovered), failed, retry)
    }

    fn swept_with(
        &self,
        clock: &DecisionClock,
        now: Instant,
        prune: Prune<'_>,
        failed: &[(u64, usize, u16)],
        retry: bool,
    ) -> Result<(DeferredDrops, u64), ()> {
        let mut deferred = DeferredDrops::default();
        {
            let DeferredDrops {
                workers,
                lists: deferred_lists,
                reopened,
                payloads,
                rooms,
            } = &mut deferred;
            let mut defer = LoadDefer::enter(payloads);
            let mut kept = self.kept.lock();
            if retry
                && kept.known.iter().enumerate().any(|(at, k)| {
                    k.lists.iter().enumerate().any(|(p, ls)| {
                        let skip =
                            prune.mask(at, p, k) | slot_mask(failed, k.load_limits.number(), p);
                        (k.refresh[p] & !skip != 0)
                            || ls.iter().any(|e| !e.live() && e.slot & skip == 0)
                    })
                })
            {
                return Err(());
            }
            let _ = self.restated(
                &mut kept,
                Update::Sweep(prune),
                Some((workers, deferred_lists, reopened, rooms)),
                defer.sink(),
                clock,
                now,
            );
        }
        let faults = deferred.payloads.faults;
        let now_micros = clock.micros(now);
        for limited in &self.limited {
            for (place, limit) in limited.limits.iter().enumerate() {
                limit.sweep(now_micros);
                limit.say(&limited.name, place);
            }
        }
        Ok((deferred, faults))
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
        update: Update<'_>,
        mut deferred: Option<DeferredOut<'_>>,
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
            dirty,
            by_url,
            by_key,
            unobservable,
            expiries,
            parked,
            expired_lists,
            retry,
            share_changed,
            aliased_known,
            alias_generation: _,
        } = kept;
        let latest = latest.as_deref();
        let refresh = matches!(update, Update::Refresh);
        let whole = deferred.is_some();
        debug_assert_eq!(
            whole,
            matches!(update, Update::Join(..) | Update::Sweep(..))
        );
        let (prune, given, published, is_sweep, mut first_panic) = match update {
            Update::Join(prune, loads, panic) => (prune, loads, latest, false, panic),
            Update::Publication => (Prune::All, None, latest, false, None),
            Update::Refresh => (Prune::All, None, None, false, None),
            Update::Sweep(prune) => (prune, None, None, true, None),
        };
        if let Some((deferred_workers, deferred_lists, deferred_reopened, _)) = deferred.as_mut() {
            let mut standing = FxHashSet::default();
            let mut expired = std::mem::take(expired_lists);
            for (at, known) in known.iter_mut().enumerate() {
                // A ticket can survive a reload onto limits no request has used.
                let mut every = known.lists.iter().flatten();
                let listed = every.any(Listed::live);
                let unasked = !listed && known.load_limits.never_listed();
                let number = known.load_limits.number();
                let masks = std::array::from_fn::<_, POOLS, _>(|p| prune.mask(at, p, known));
                for (pool, lists) in known.lists.iter_mut().enumerate() {
                    let mask = masks[pool];
                    if mask != 0 {
                        retain_listed(
                            lists,
                            by_key,
                            at,
                            pool,
                            |e| e.live() || e.slot & mask == 0,
                            |removed| record_expired(&mut expired, number, pool, removed),
                        );
                    }
                    if is_sweep {
                        compact_provisional(lists, by_key, at, pool, |removed| {
                            record_expired(&mut expired, number, pool, removed);
                        });
                    }
                    let keys = lists.iter().flat_map(|e| e.keys.iter());
                    let before = standing.len();
                    standing.extend(keys.map(|(_, key)| (at, pool, *key)));
                    let (mut has_dead, mut live_nonempty) = (false, false);
                    for e in lists.iter() {
                        if !e.live() {
                            has_dead = true;
                        } else if !e.keys.is_empty() {
                            live_nonempty = true;
                        }
                    }
                    let count = standing.len() - before;
                    if has_dead {
                        if live_nonempty {
                            known.load_limits.staff(pool, Some(count), unasked);
                        }
                        continue;
                    }
                    let stand = (!lists.is_empty()).then_some(count);
                    known.load_limits.staff(pool, stand, unasked);
                }
                if !is_sweep && known.load_limits.has_waiters() && known.load_limits.unstaffed() {
                    **deferred_reopened = true;
                }
            }
            let at_of = |l: &Arc<LoadLimits>| known_by_number.get(&l.number()).copied();
            let mut named = FxHashSet::default();
            for k in &*known {
                for ls in &k.lists {
                    for e in ls {
                        if let Some(live) = e.upgrade() {
                            for &(place, _) in &e.keys {
                                if let Some(w) = live.get(place as usize) {
                                    named.insert(object(w));
                                }
                            }
                        }
                    }
                }
            }
            for (key, held) in workers.iter_mut() {
                let stands = |member: &Member| {
                    let at = at_of(&member.load_limits);
                    at.is_some_and(|at| standing.contains(&(at, member.pool, *key)))
                };
                let leave = held.leaving(stands);
                if !leave.is_empty() {
                    mark_dirty(dirty, *key, held.ranks);
                }
                for member in leave {
                    let number = member.load_limits.number();
                    if member.unobservable {
                        unindex_unobservable(unobservable, number, *key);
                    }
                    member.since.gone();
                    if let Some(lists) = expired.get(&(number, member.pool, *key)) {
                        for list in lists {
                            parked.insert(
                                (number, member.pool, *key, list_addr(list.as_ptr())),
                                ParkedSince {
                                    list: Weak::clone(list),
                                    worker: Arc::downgrade(&held.worker),
                                    since: Arc::downgrade(&member.since),
                                },
                            );
                        }
                    }
                }
                if !named.contains(&held.object()) {
                    // A surviving list may name another registration at this address.
                    let mut picked: Option<(Arc<dyn Worker>, Workers)> = None;
                    let mut rejoin = FxHashSet::default();
                    if let Some(entries) = by_key.get(key) {
                        for e in entries {
                            let Some(live) = e.upgrade() else {
                                continue;
                            };
                            let Some(w) = live.get(e.pos as usize) else {
                                continue;
                            };
                            match &picked {
                                None => {
                                    picked = Some((Arc::clone(w), live));
                                    rejoin.insert((e.known, e.pool));
                                }
                                Some((stands, _)) if Arc::ptr_eq(w, stands) => {
                                    rejoin.insert((e.known, e.pool));
                                }
                                Some(_) => {}
                            }
                        }
                    }
                    if let Some((stands, pinned)) = picked {
                        let wake = self.in_flight_wake.get();
                        deferred_lists.push(pinned);
                        mark_dirty(dirty, *key, held.ranks);
                        let idx = (&mut *by_url, &mut *expiries, &mut *unobservable);
                        let (old, woke) = rebind_held(held, &stands, *key, idx);
                        if is_sweep {
                            retry.insert(*key, None);
                        } else {
                            retry.remove(key);
                        }
                        if woke {
                            **deferred_reopened = true;
                        }
                        deferred_workers.push(old);
                        mark_dirty(dirty, *key, held.ranks);
                        held.of.reserve(rejoin.len());
                        for &(at, p) in &rejoin {
                            let _ = held.join(&known[at].load_limits, p, *key, wake, false, None);
                            if let Some(m) = held.of.last() {
                                index_unobservable_member(unobservable, *key, m);
                            }
                        }
                        if published.is_none() {
                            *last_cursor = LoadCursor::default();
                        }
                    }
                }
            }
            for (key, held) in workers.extract_if(|_, held| !held.in_a_pool()) {
                mark_dirty(dirty, key, held.ranks);
                unindex_url(by_url, &held.filed, key);
                retry.remove(&key);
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
        let (given, published) = if no_report {
            (None, None)
        } else {
            (given, published)
        };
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
                retry.clone()
            };
            let mut visit = |key: Key, pend: Option<Option<Arc<LoadSnapshot>>>| {
                let Some(held) = workers.get_mut(&key) else {
                    return;
                };
                let old = held.valid_through;
                let was_pending = pend.is_some();
                let retained = pend.flatten().filter(|_| !no_report);
                let out = (&mut *retry, &mut cleared, &mut *payloads);
                let (until, woke, _) = held.step_update(
                    key,
                    (None, published, retained.as_deref()),
                    ctx,
                    (was_pending, false, was_pending),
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
            reopened |= self.restate_expired(workers, expiries, retry, now_micros, payloads);
            next_live_expiry(workers, expiries)
        } else if !whole && !refresh && published.is_none() {
            reopened |= self.restate_expired(workers, expiries, retry, now_micros, payloads);
            next_live_expiry(workers, expiries)
        } else {
            let force_all = whole
                && (!is_sweep
                    || *share_changed
                    || !stale_gens.is_empty()
                    || self.reads_sends
                    || self.reads_window);
            if force_all {
                *share_changed = false;
            }
            let prev_through = self.valid_through.load(Relaxed);
            let mut through = u64::MAX;
            for (&key, held) in workers.iter_mut() {
                let old = held.valid_through;
                let pend = !refresh && retry.contains_key(&key);
                let retained = pend
                    .then(|| retry.get(&key).and_then(Option::as_ref).cloned())
                    .flatten()
                    .filter(|_| !no_report);
                let pub_snap = published.or_else(|| pend.then_some(latest_heard).flatten());
                let flags = (force_all || pend, is_sweep, pend);
                let mut step = || {
                    let out = (&mut *retry, &mut cleared, &mut *payloads);
                    held.step_update(key, (given, pub_snap, retained.as_deref()), ctx, flags, out)
                };
                let (until, woke, ok) = match first_panic.as_deref_mut() {
                    Some(slot) => match catch_unwind(AssertUnwindSafe(step)) {
                        Ok(res) => res,
                        Err(panic) => {
                            if slot.is_none() {
                                *slot = Some(panic);
                            } else {
                                payloads.payloads.push(panic);
                            }
                            keep_stale(&mut stale_gens, known, held);
                            let keep = if old == 0 { prev_through } else { old };
                            through = through.min(keep);
                            continue;
                        }
                    },
                    None => step(),
                };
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
        if is_sweep {
            for entry in &*known {
                entry.load_limits.sweep_put_out();
            }
        }
        self.latched(known, payloads);
        if let Some((_, _, _, deferred_rooms)) = deferred.as_mut() {
            self.retire_quiescent(
                known,
                known_by_number,
                aliased_known,
                by_key,
                deferred_rooms,
            );
        }
        self.valid_through.store(through, Release);
        for key in cleared {
            retry.remove(&key);
        }
        let woke = reopened | self.takes_owed();
        if let Some((_, _, deferred_reopened, _)) = deferred {
            *deferred_reopened |= woke;
            return *deferred_reopened;
        }
        woke
    }

    /// Unpublish candidates from `Admission::rooms` before re-checking `Arc::strong_count == 1`
    /// and quiescence so a racing lock-free reader cannot obtain a retired room; restore any
    /// room whose refcount or state moved before releasing `Admitted::kept`.
    fn retire_quiescent(
        &self,
        known: &mut Vec<Known>,
        known_by_number: &mut FxHashMap<u64, usize>,
        aliased_known: &mut FxHashSet<usize>,
        by_key: &mut FxHashMap<Key, Vec<KeyListing>>,
        deferred_rooms: &mut Vec<RetiredRoom>,
    ) {
        let mut candidates = Vec::new();
        for (idx, entry) in known.iter().enumerate() {
            if entry.lists.iter().all(Vec::is_empty)
                && entry.refresh.iter().all(|&r| r == 0)
                && Arc::strong_count(&entry.load_limits) == 2
                && entry.load_limits.is_quiescent()
            {
                candidates.push(idx);
            }
        }
        if candidates.is_empty() {
            return;
        }
        candidates.sort_unstable_by_key(|&idx| (known[idx].admission, idx));
        let mut retired = Vec::new();
        let mut start = 0;
        while start < candidates.len() {
            let adm = known[candidates[start]].admission;
            let mut end = start + 1;
            while end < candidates.len() && known[candidates[end]].admission == adm {
                end += 1;
            }
            let batch = &candidates[start..end];
            start = end;
            let Some(of) = self.admissions.get(adm) else {
                continue;
            };
            let total = if self.admissions.len() == 1 {
                known.len()
            } else {
                known.iter().filter(|entry| entry.admission == adm).count()
            };
            let next = {
                let current = of.rooms.load();
                current.without(adm, known, batch, total.saturating_sub(batch.len()))
            };
            of.rooms.store(Arc::new(next));
            let mut failed = Vec::new();
            for &idx in batch {
                let limits = &known[idx].load_limits;
                let offers = LoadLimits::remembered_offers_word(limits);
                let unique = Arc::strong_count(limits) == 1;
                // Pairs with the `Release` decrement in `Arc::drop`, as `Arc::is_unique` does.
                fence(Acquire);
                if unique
                    && offers & u64::from(u32::MAX) == 0
                    && limits.is_quiescent()
                    && LoadLimits::remembered_offers_word(limits) == offers
                {
                    retired.push(idx);
                } else {
                    failed.push(idx);
                }
            }
            if let Some((&first, rest)) = failed.split_first() {
                let k = &known[first];
                let mut restored = of
                    .rooms
                    .load()
                    .with(Arc::clone(&k.model), Arc::clone(&k.load_limits));
                for &idx in rest {
                    let k = &known[idx];
                    restored = restored.with(Arc::clone(&k.model), Arc::clone(&k.load_limits));
                }
                of.rooms.store(Arc::new(restored));
            }
        }
        if retired.is_empty() {
            return;
        }
        retired.sort_unstable();
        for idx in retired.into_iter().rev() {
            let removed = known.swap_remove(idx);
            known_by_number.remove(&removed.load_limits.number());
            aliased_known.remove(&idx);
            if let Some(moved) = known.get(idx) {
                let from = known.len();
                known_by_number.insert(moved.load_limits.number(), idx);
                if aliased_known.remove(&from) {
                    aliased_known.insert(idx);
                }
                for ls in &moved.lists {
                    for entry in ls {
                        for &(_, key) in &entry.keys {
                            if let Some(listings) = by_key.get_mut(&key) {
                                for listing in listings {
                                    if listing.known == from {
                                        listing.known = idx;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let retired_log = removed
                .said
                .iter()
                .copied()
                .any(edges::Said::is_stale)
                .then_some((removed.model, removed.said));
            deferred_rooms.push(RetiredRoom {
                room: removed.load_limits,
                retired_log,
            });
        }
        if known.capacity() > KNOWN_SHRINK_CAP && known.len() * 4 < known.capacity() {
            known.shrink_to_fit();
        }
        if known_by_number.capacity() > KNOWN_SHRINK_CAP
            && known_by_number.len() * 4 < known_by_number.capacity()
        {
            known_by_number.shrink_to_fit();
        }
    }

    fn restate_expired(
        &self,
        workers: &mut FxHashMap<Key, Held>,
        expiries: &mut BTreeSet<(u64, Key)>,
        retry: &mut RetryMap,
        now_micros: u64,
        payloads: &mut DeferredPayloads,
    ) -> bool {
        let mut reopened = false;
        let mut reinsert_zero = Vec::new();
        while let Some(&(at, key)) = expiries.first() {
            if at != 0 && now_micros <= at {
                break;
            }
            expiries.pop_first();
            if let Some(held) = workers.get_mut(&key) {
                let Some((until, woke)) =
                    held.refresh_until(key, now_micros, &self.columns, (false, false), payloads)
                else {
                    park_due(held, now_micros);
                    retry.entry(key).or_insert(None);
                    continue;
                };
                if until == 0 {
                    reinsert_zero.push(key);
                } else if until != u64::MAX {
                    expiries.insert((until, key));
                }
                reopened |= woke;
            }
        }
        for key in reinsert_zero {
            expiries.insert((0, key));
        }
        reopened
    }

    /// Keep the restate lock through logging to preserve transition order.
    fn latched(&self, known: &mut [Known], payloads: &mut DeferredPayloads) {
        for known in &*known {
            known.load_limits.latched();
        }
        for known in known {
            if let Some(admission) = self.admissions.get(known.admission) {
                let (load_limits, said) = (&known.load_limits, &mut known.said);
                load_limits.say(said, &admission.name, &known.model, payloads);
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
                            retry.entry(key).or_insert(None);
                        }
                    }
                }
            }
        }
        self.latched(known, defer.sink());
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
    on_set_step, on_staff_step, rebind_probes,
};

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/admission/tests.rs"]
mod tests;
