//! Placement reads all load limits. Only limits that read sends can hold a queue.
//! A turn reserves room without naming a worker. The profile may pick one already over
//! its mark. Its load rises by the part until later restates. Automatic load shares
//! allow one pass across the gateway before the first host count.
//!
//! Reports, membership changes and upkeep restate workers. Between passes a pick books
//! its part, dispatch transfers it to the sent count at the dispatched size, and an
//! unsent release cancels it. The next restate reads dispatch credit net of tracked ends.
//! A booking that outlives its member credits the current members (see [`Admitted::sent`]).
//!
//! Until both a spec and its number are published, a thread may enter under the old spec
//! and keep sending updates to its engine until that entry ends. Kept counts share rows.
//! `DispatchCredit::copy_told` copies ended sends and forwards later updates. Reading and
//! marking each row under one lock hold ensures each update is copied or forwarded once.
//! Each descendant applies its own cutoff even if an intermediate copy disappears.
//! Entries under a spec without load limits name no teller and forward no updates.
//! See [`Admitted::reads`] and [`Admitted::read_before`] for the effect on earlier sends.
//!
//! Just before publication, `Engine::succeed_again` marks existing sends ended again for
//! counts starting to track ends. A later send to the old engine can count one part high
//! until that worker's next report or membership change. Copies without forwarding miss it.
//!
//! Rate limits charge the admission of the request's binding independently of load limits.
//! An admission with rate limits alone holds no requests. Use ratios sum workers at scrape time.

use std::{
    cell::{Cell, RefCell},
    collections::{hash_map::Entry, BTreeSet},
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
    load::state::{LoadCursor, LoadSnapshot},
    runtime::{LoadObserverGuard, WorkerLoadObserver},
};

use super::{
    limits::{self, Limit, SLACK},
    Engine, ADMISSIONS, PUTS_OUT,
};
use crate::{
    document::spec::{RateLimitBy, ViewLists, LOAD_LIMIT_MAX, LOAD_LIMIT_MIN},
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

/// Highest level (full mark). Bands under a reserve use their own bit in [`crossed_for`].
const CROSSED: u64 = 1;
/// A ticket waits for this model. Held bands seeing this bit must enter the queue
/// without passing any waiting ticket.
const WAITS: u64 = 1 << BandEntries::LEVELS;
/// A reserve or permission to evict keeps this bit set for the lifetime of the limits,
/// forcing a band check even when every level is open.
const BANDED: u64 = WAITS << 1;
const BEFORE_COUNT: u64 = BANDED << 1;
/// Each publication advances the high bits, even a close over an already closed level.
const REVISION: u64 = BEFORE_COUNT << 1;

/// Some pool lacks room at this level's mark. Without reserves only [`CROSSED`] applies.
const fn crossed_for(level: usize) -> u64 {
    CROSSED << level
}

/// No current list. See [`LoadLimits::staff`] for when this includes a never-asked pool.
const UNLISTED: u32 = 1 << 31;

/// Set at the level's crossing mark until the load clears its reopen mark (see
/// [`LoadLimitRule::marks`]).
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

/// An uncounted worker has no room at any level checked against this rule.
/// See [`LoadLimitRule::part`] for required inputs.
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

const fn has_room(word: u64, level: usize) -> bool {
    word & (UNCOUNTED | OVER << level) == 0
}

static MADE: AtomicU64 = AtomicU64::new(0);

/// Contract order. All other bands share a final cell.
const BANDS: [i32; 4] = [200, 100, 0, -100];

/// Pool 0 is single or prefill, 1 decode and 2 the `epd` encoders.
pub(crate) const POOLS: usize = 3;

/// One request with its stated or estimated prompt tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Part {
    pub(crate) tokens: u32,
    /// Estimated tokens left to prefill when sizing a booking, otherwise zero.
    pub(crate) uncached: u32,
}

impl Part {
    pub(crate) const fn of(facts: &RequestFacts<'_>) -> Self {
        Self {
            tokens: facts.prompt_size(),
            uncached: 0,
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

/// For 1–100 percent, preserve representable whole results exactly and stay within two
/// floating-point steps otherwise. Above the exact integer range, reduce before multiplying.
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
/// Add `beside` without slack so a large offset cannot inflate the tolerance.
const UNDER_SLACK: f64 = 2.0 - SLACK;

/// Inclusive for request fit and reopening.
pub(crate) fn fits(total: f64, bound: f64, beside: f64) -> bool {
    total <= bound * SLACK + beside
}

/// Inclusive for crossing a ceiling or level.
pub(crate) fn reaches(used: f64, bound: f64, beside: f64) -> bool {
    used >= bound * UNDER_SLACK + beside
}

/// Strict for returning below a limit.
pub(crate) fn under(used: f64, bound: f64, beside: f64) -> bool {
    used < bound * UNDER_SLACK + beside
}

/// Per-worker alternative to a numeric `limit`.
#[derive(Clone, Debug)]
pub(crate) enum OwnLimit {
    /// A capacity signal must be fresh and positive for the worker to count.
    Signal(SignalColumn),
    /// Maximum concurrent requests. Without a [`running_window`] the worker still counts
    /// with no ceiling under this limit.
    RunningWindow,
}

/// A fresh nonzero `load.max_running` takes precedence over ageless registration labels.
/// `Worker::max_running_requests` can retain a window from a stale report.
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

/// Whole sends and remaining tokens use separate counts. For text the latter uses bytes
/// divided by four less held tokens, subject to the floor and prompt size. The profile
/// counts the full text. Untold picks have no stage estimate of held tokens and count whole
/// even for `sent.uncached_tokens`. Changing the floor leaves whole counts intact.
#[derive(Debug)]
pub(crate) struct LoadLimitRule {
    /// Labels use the spec role and the index within that role.
    pub(crate) role: &'static str,
    pub(crate) index: usize,
    /// Encoders only gate on reports. They take no send credit or bookings (see [`POOLS`]).
    pub(crate) pool: usize,
    /// Store metric weights in the same form as `has-room`.
    pub(crate) terms: Coefficients,
    /// Report terms require a fresh report.
    pub(crate) loads: bool,
    /// Numeric ceiling after headroom.
    pub(crate) bound: f64,
    /// Percentage remaining after headroom.
    pub(crate) rest: u8,
    /// The percent of a ceiling at which a crossed load limit clears.
    pub(crate) reopen: u8,
    pub(crate) sent: Option<Arc<DispatchCredit>>,
    /// Picks hidden from the profile by `rule_placed: untold`. Keep the same time limit and
    /// report delay as the side's count wherever sends are read, regardless of bindings.
    pub(crate) untold: Option<Arc<DispatchCredit>>,
    /// Weight of `sent.uncached_tokens`, zero if absent.
    pub(crate) uncached: f64,
    /// Remainder count for `sent.uncached_tokens`, separate from profile counts.
    pub(crate) left: Option<Arc<DispatchCredit>>,
    /// Every signal must be fresh. Sum in name order as in `has-room`.
    pub(crate) signals: Box<[SignalTerm]>,
    /// Apply [`Self::rest`] to the worker's own capacity at each read.
    pub(crate) capacity: Option<OwnLimit>,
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
    /// worker's rank range and signal row. Only a running-window limit consults `worker`.
    /// `None` means a required fresh field or signal is missing or signal capacity is nonpositive.
    /// See [`OwnLimit::RunningWindow`] for the window exception.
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
        // Each send and its end go to the side's counts if the stages heard the pick,
        // otherwise to the untold count. Both sources contribute to the sum.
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

    /// The running window alone needs no report because registration can supply it.
    fn reads_report(&self) -> bool {
        let by_signal = matches!(self.capacity, Some(OwnLimit::Signal(_)));
        self.loads || !self.signals.is_empty() || by_signal
    }

    /// Restates and sends must use the same marks. Cross at the level's ceiling and test
    /// at or below the reopen percentage along with [`LoadLimits::is_back`]'s ceiling check.
    fn marks(&self, entries: &BandEntries, level: usize, cap: f64) -> (f64, f64) {
        if cap.is_infinite() {
            return (cap, cap);
        }
        let over = entries.ceiling_of(level, cap);
        (over, percent_of(over, self.reopen))
    }

    /// Only limits with `sent.` terms can change with a request on the worker.
    pub(super) fn reads_sends(&self) -> bool {
        self.terms.sent_requests != 0.0
            || self.terms.sent_tokens != 0.0
            || self.terms.in_flight != 0.0
            || self.uncached != 0.0
    }

    #[inline(always)]
    fn added(&self, (requests, tokens, left): (i64, i64, i64)) -> f64 {
        self.weighed_units([requests as f64, tokens as f64, left as f64, requests as f64])
    }

    /// Only `sent.in_flight` uses the live count in [`WorkerLoad::in_flight`].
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

    /// Eviction lookahead weighs in-flight requests separately from sent requests.
    #[inline(always)]
    pub(super) fn weighed_units(&self, [requests, tokens, left, in_flight]: [f64; 4]) -> f64 {
        requests * self.terms.sent_requests
            + tokens * self.terms.sent_tokens
            + left * self.uncached
            + in_flight * self.terms.in_flight
    }

    /// Split `near` equally among positive weights. If each weighted contribution stays below
    /// its share, their sum stays below `near`. Nonpositive weights cannot raise use because
    /// counts are nonnegative. A `near` above the count range imposes no bound for this rule.
    /// One below it requires checking every part.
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

/// Each pool represents a role in the model's plan.
#[derive(Debug, Default)]
struct PoolRoom {
    /// Workers with room per level. Signed because a mark may land before the preceding
    /// clear, briefly giving -1 instead of wrapping to a large positive count.
    free: [AtomicI32; BandEntries::LEVELS],
    /// A waiting ticket reserves room from its turn until pick or cancellation. Arrivals
    /// reserve none. Room requires more free workers at the band's level than turns out.
    turns_out: AtomicU32,
    /// Only sized ticket orders consult the members. Weak links let a pool
    /// and its workers go together when their document leaves.
    sizing: Option<Box<Sizing>>,
}

/// A pick or send can read words from different restates and mark a load neither stated.
/// The next restate replaces the worker's whole verdict.
#[derive(Debug)]
struct Stated {
    /// Excludes host additions since the restate.
    load: AtomicU64,
    /// Host sends included in `load` for share accounting.
    sends: AtomicU64,
    /// Highest mark. Infinity prevents sends crossing a mark while the worker is uncounted.
    cap: AtomicU64,
    before_end: Option<Box<put_out::Restated>>,
}

/// See [`AdmissionResult`] for the held-band outcomes.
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
    /// The ask that followed its turn took the turn up.
    Turn,
    /// Its longest wait passed.
    Waited,
    Closed,
    /// The client left or the host stopped placing the request.
    Client,
    /// Its turn came, and no ask took it up within the turn's bound.
    Abandoned,
    /// Use instead of [`Self::Turn`] if the ticket took up a turn granted after the queue's
    /// `starvation_threshold_ms`, even if no ticket was ahead.
    Aged,
}

pub(crate) const ENDS: usize = 6;

/// Inclusive upper bounds in microseconds, followed by an overflow bucket.
/// The longest configurable wait is under one hour.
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

/// Held-band counts follow the admission name across specs (see [`Admitted::succeed`]).
#[derive(Debug, Default)]
struct Counts {
    judged: [[AtomicU64; RESULTS.len()]; BANDS.len() + 1],
    ended: [[AtomicU64; ENDS]; BANDS.len() + 1],
    waits: [AtomicU64; WAIT_BOUNDS_MICROS.len() + 1],
    waited_micros: AtomicU64,
    /// Indexed by the evicted request's band, then the arrival's.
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

/// The last cell is held if the inclusive range contains any band outside [`BANDS`].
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

/// One admission's limits for a requested model outlive all its worker lists.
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
    pools: [PoolRoom; POOLS],
    /// One bit per pool. Only limits with sends can hold a queue.
    filtered_pools: u8,
    local_pools: u8,
    queue_pools: u8,
    /// Crossing and uncounted bits of the limits that count sends.
    queue_rules: u64,
    /// Crossing and uncounted bits of the limits that read a load report.
    report_rules: u64,
    /// Per-rule worker counts for logs and metrics only.
    counted: Box<[AtomicU32]>,
    /// Shared across admissions. A turn ending or room returning while a ticket waits
    /// can leave the host owing a wake (see [`Self::owe`]).
    owes: Arc<AtomicBool>,
    /// One plus all listed workers per pool, including uncounted ones. Zero before first use.
    /// [`UNLISTED`] preserves the last count and can also cover an initial zero.
    members: [AtomicU32; POOLS],
    /// Floor for sizing and for sends to holders, capped at prompt size. Zero without
    /// `sent.uncached_tokens`.
    floor: u32,
    hold: Hold,
    /// Float bits of a fixed share or, for [`Hold::FOLLOWS`], the last host count (zero until
    /// the first count). See [`Self::sides`].
    share: AtomicU64,
    /// The admission's name in its document: a ticket stays with it.
    name: Box<str>,
    model: Box<str>,
    /// Process-unique identifier for the limits a ticket booked on.
    number: u64,
    counts: Arc<Counts>,
    /// Only the controller hears reports here. See [`Self::counts_nothing`].
    hears_no_report: AtomicBool,
    /// Eviction candidates only for entries with `can_preempt`.
    outs: Option<Box<put_out::List>>,
    listing: Weak<Self>,
    /// First-pool `sent.in_flight` members with no runtime observer. `BasicWorker` contributes
    /// zero. For recovery after unwind see [`Self::needs_unobservable_recheck`].
    unobservable_in_flight: AtomicU32,
    /// Pending post-unbook refreshes block reopening on unobservable `sent.in_flight` rooms.
    unbooking: AtomicU32,
    /// If an unobservable refresh unwinds on turn release or booking rollback, keep room and
    /// latch closed until a full recheck or whole restate succeeds and clears this generation.
    unobservable_stale: AtomicU64,
}

impl LoadLimits {
    pub(crate) const ENCODERS: usize = LoadLimitRule::ENCODERS;

    /// Levels start closed until a worker is counted. Encoder limits cannot close them because
    /// they read no sends. `of` supplies the model and weak self-reference for eviction.
    fn new(
        name: &str,
        bands: (i32, i32),
        rules: &Arc<[LoadLimitRule]>,
        hold: Hold,
        (counts, owes, first): (&Arc<Counts>, &Arc<AtomicBool>, &FirstPass),
        of: (&str, &Weak<Self>),
    ) -> Self {
        let every = hold.entries.every_level();
        let banded = if hold.entries.banded() { BANDED } else { 0 };
        let waiting = if hold.follows() { BEFORE_COUNT } else { 0 };
        let mut pools: [PoolRoom; POOLS] = Default::default();
        let (mut filtered_pools, mut local_pools, mut queue_pools, mut queue_rules) = (0, 0, 0, 0);
        let mut report_rules = 0;
        for (at, rule) in rules.iter().enumerate() {
            let pool = 1 << rule.pool;
            filtered_pools |= pool;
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
            share: AtomicU64::new(hold.share.to_bits()),
            name: name.into(),
            model: of.0.into(),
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
    /// The hold keeps both latch and room closed while unobservable load may be stale.
    pub(crate) fn begin_unbook_hold(&self) -> bool {
        if !self.needs_unobservable_recheck() {
            return false;
        }
        self.unbooking.fetch_add(1, SeqCst);
        self.latched();
        true
    }

    /// Only the last concurrent release republishes the latch and checks for a wake.
    pub(crate) fn end_unbook_hold(&self) {
        if self.unbooking.fetch_sub(1, SeqCst) == 1 {
            self.latched();
            self.owe();
        }
    }

    /// On unwind, prevent reopening on stale counts or marks (see [`Self::unobservable_stale`]).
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

    /// After a successful full recheck or whole restate, clear only the generation checked.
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

    /// An unwind can require recovery even after the last unobservable member leaves.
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

    /// With `sent.uncached_tokens`, size bookings by the request's estimate and first-pool
    /// sends by what the worker holds. Other bookings leave [`Part::uncached`] zero.
    pub(crate) const fn sized(&self) -> bool {
        self.floor != 0
    }

    /// Use the same floor as the count behind `sent.uncached_tokens`.
    pub(crate) fn left(&self, tokens: u32, held: u32) -> u32 {
        left(tokens, held, self.floor)
    }

    pub(crate) const fn holds(&self, priority: i32) -> bool {
        self.bands.0 <= priority && priority <= self.bands.1
    }

    pub(crate) fn reads_encoders(&self) -> bool {
        self.filtered_pools & (1 << Self::ENCODERS) != 0
    }

    /// True when no pool can hold a ticket on host counts alone.
    pub(crate) fn needs_reports_to_hold(&self) -> bool {
        self.local_pools == 0
    }

    /// Under a controller, check only locally counted pools if any exist. If none do,
    /// queue pools stay closed here but the host holds no ticketless request.
    fn enforced_queue_pools(&self) -> u8 {
        if self.hears_no_report() && !self.needs_reports_to_hold() {
            self.local_pools
        } else {
            self.queue_pools
        }
    }

    /// See [`Admitted::hear_no_report`] for ticketless requests under a controller.
    pub(crate) fn hears_no_report(&self) -> bool {
        self.hears_no_report.load(Relaxed)
    }

    /// [`Admitted::hear_no_report`] sets this permanently.
    fn hear_no_report(&self) {
        self.hears_no_report.store(true, Relaxed);
    }

    /// Skip edges and usage series for these rules (see [`Admitted::hear_no_report`]).
    fn counts_nothing(&self, rule: &LoadLimitRule) -> bool {
        rule.reads_report() && self.hears_no_report()
    }

    pub(crate) fn count(&self, priority: i32, judged: Judged) {
        self.counts.count(priority, judged);
    }

    /// Record once when the ticket stops waiting for good.
    pub(crate) fn ended(&self, priority: i32, end: TicketEnd, waited: Duration) {
        self.counts.ended(priority, end, waited);
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Metrics and edge logs treat unasked, dropped and empty encoder lists alike.
    /// No queue consumes the encoder pool's [`UNLISTED`] bit.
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

    /// Returns the mask of pools lacking room and whether a hold or stale refresh was seen.
    /// Read `turns_out`, `unbooking_closed`, then `free` in `SeqCst` order. Pairing fewer turns
    /// with stale free space must also report the hold so [`Self::put_out_checked`] can
    /// defer eviction until refresh finishes.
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

    /// Call after taking room or starting a turn. A turn's close can follow a pass that
    /// reopened the level. Arrivals seeing that close get a count check under the ticket
    /// lock until the next pass reopens it.
    fn close(&self, pool: usize) {
        if self.closed_by(&self.pools[pool]) != 0 {
            self.latched();
        }
    }

    fn owe(&self) {
        if self.latch.load(SeqCst) & WAITS != 0 {
            self.owes.store(true, SeqCst);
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

    fn unstated(&self) -> Box<[Stated]> {
        let unstated = |rule: &LoadLimitRule| Stated {
            load: AtomicU64::new(0.0_f64.to_bits()),
            sends: AtomicU64::new(0.0_f64.to_bits()),
            cap: AtomicU64::new(f64::INFINITY.to_bits()),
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

    /// Preserve [`Self::members`] between lists. Where no list stands, set [`UNLISTED`] while
    /// the pool keeps a count, or even on zero if no pool was asked, so a ticket wakes to lend
    /// a list; a never-asked pool beside one that was asked needs no list for this model.
    /// Returns whether staffing left an unstaffed room with waiting tickets.
    fn staff(&self, pool: usize, stand: Option<usize>, unasked: bool) -> bool {
        let members = &self.members[pool];
        let Some(stand) = stand else {
            if members.load(Relaxed) & !UNLISTED != 0 || unasked {
                members.fetch_or(UNLISTED, Relaxed);
            } else {
                members.fetch_and(!UNLISTED, Relaxed);
            }
            return false;
        };
        let stand = u32::try_from(stand).unwrap_or(u32::MAX);
        members.store(stand.min(UNLISTED - 2) + 1, Relaxed);
        stand == 0 && self.unstaffed() && self.latch.load(SeqCst) & WAITS != 0
    }
}

/// A member, its sender tables and its bookings can all keep writing the same state.
/// Departure waits for none of them.
#[derive(Debug)]
pub(super) struct Since {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    worker: (WorkerId, u16, u16),
    /// Updated before publishing the senders table. Zero retires this member permanently.
    memberships: AtomicUsize,
    load: Arc<WorkerLoad>,
    /// Before admission, synchronously recheck first-pool `sent.in_flight` members with
    /// no runtime observer.
    unobservable: bool,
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
    /// Odd while the worker's restate holds its sends in neither [`Self::on`]
    /// nor what it states: a look for a request to put out says no there.
    restating: AtomicU32,
    /// First-pool `sent.in_flight` only. A booking can outlive the worker without retaining it.
    live_worker: Option<Weak<dyn Worker>>,
    /// Picks add one until the primary guard takes over, the request sends or it ends.
    unsent_in_flight: AtomicI64,
    tx_active: AtomicU32,
    tx_epoch: AtomicU64,
    /// Set by a recheck that met a restate under way and left the worker
    /// to it ([`Since::rejudged`]): the restate rechecks it at its end.
    rejudge: AtomicBool,
}

type DeferredObserverEvent = (Weak<Since>, Option<InFlightWake>, bool);

thread_local! {
    static OBSERVER_DEFER_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Skip the queue borrow when no observer fired in the scope.
    static OBSERVER_HAS_DEFERRED: Cell<bool> = const { Cell::new(false) };
    static DEFERRED_IN_FLIGHT_OBSERVERS: RefCell<Vec<DeferredObserverEvent>> = const { RefCell::new(Vec::new()) };
    static IN_FLIGHT_DECREMENT_SUPPRESSED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// `GuardHold::release_with` suppresses its decrement callback so `GuardHold::drop`
/// can handle eviction and restate once.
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
        return;
    }
    let _ = since.rejudged();
    if let Some(w) = wake {
        (w.wake)();
    }
}

/// Drop ends the transfer even on unwind.
pub(super) struct InFlightTx<'a>(&'a WorkerLoad);

impl Drop for InFlightTx<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.tx_epoch.fetch_add(1, SeqCst);
        self.0.tx_active.fetch_sub(1, SeqCst);
    }
}

impl WorkerLoad {
    /// Wrap each unsent change, alone or with one move of `worker.load()`. When moving live
    /// load, surround the transfer with [`defer_in_flight_observers`].
    #[inline(always)]
    pub(super) fn begin_in_flight_tx(&self) -> InFlightTx<'_> {
        self.tx_active.fetch_add(1, SeqCst);
        // A reader seeing the relaxed load change must also see the open transfer.
        fence(Release);
        InFlightTx(self)
    }

    #[inline(always)]
    pub(super) fn add_unsent(&self, by: i64) {
        if self.live_worker.is_none() {
            return;
        }
        let _tx = self.begin_in_flight_tx();
        self.unsent_in_flight.fetch_add(by, SeqCst);
    }

    /// With a live worker, read guards and unsent bookings as of the guard read. Retry overlapping
    /// transfers to avoid missing or double-counting requests or combining incompatible counts.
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
                // Check active transfers before the epoch. Reversing them would miss a
                // transfer that finished between checks.
                fence(Acquire);
                if self.tx_active.load(SeqCst) == 0 && self.tx_epoch.load(SeqCst) == epoch {
                    return guards + unsent;
                }
            }
            // Yield periodically in case the writer was descheduled.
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

/// Once on this thread, between the next live guard read and the unsent read.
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

/// Once after a later `ahead()` guard joins but before it raises `worker.load()`.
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

/// Once between the last guard's decrement and restoration of the unsent unit. The
/// probe detects an end or takeover racing the release.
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

/// Once before the recheck locks `kept`, passing whether the lock is already held.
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

/// Once at the next `holds` recheck in `LoadLimits::put_out_checked`.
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

/// The first [`Placed::ahead`](crate::tracking::Placed::ahead) guard moves one single
/// booking's unsent unit into `worker.load()`. Later guards share it on the same member.
/// Only the last guard can return the unit, and only while the booking remains unsent
/// and active (see [`Self::release_guard`]).
#[derive(Clone, Debug)]
pub(crate) struct AheadState(Arc<AheadInner>);

#[derive(Debug)]
struct AheadInner {
    member: Mutex<Arc<Since>>,
    state: AtomicU8,
    outstanding: AtomicU32,
}

impl AheadState {
    pub(super) fn new(member: Arc<Since>) -> Self {
        Self(Arc::new(AheadInner {
            member: Mutex::new(member),
            state: AtomicU8::new(AHEAD_ACTIVE),
            outstanding: AtomicU32::new(1),
        }))
    }

    pub(super) fn rebind(&self, new: Arc<Since>) {
        let mut guard = self.0.member.lock();
        let old = std::mem::replace(&mut *guard, Arc::clone(&new));
        if self.0.state.load(SeqCst) == AHEAD_GUARD_RELEASED {
            old.load.add_unsent(-1);
            new.load.add_unsent(1);
        }
        drop(guard);
        old.rejudged();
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

    /// Decrement before any completion sink. Restore the unit when due in the same transfer
    /// so readers cannot miss it (see [`AheadState`]).
    pub(crate) fn release_guard(&self, decrement: &mut dyn FnMut()) {
        let member;
        let ended = {
            let _defer = defer_in_flight_observers();
            let guard = self.0.member.lock();
            member = Arc::clone(&guard);
            let load = &member.load;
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
                    self.0.state.store(AHEAD_BOOKING_CANCELLED, SeqCst);
                    load.unsent_in_flight.fetch_sub(1, SeqCst);
                }
                ended
            } else {
                decrement();
                false
            }
        };
        if ended {
            member.rejudged();
        }
    }
}

/// Runtime decrements can wake tickets even for guards created before `sent.in_flight`
/// was enabled, including `Placement::alone` and classic routes.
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

/// Observe live load while this worker is staffed for `sent.in_flight`. Increments can
/// close the latch and decrements can wake waiters, subject to deferral and suppression.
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

#[derive(Debug)]
struct Member {
    load_limits: Arc<LoadLimits>,
    pool: usize,
    since: Arc<Since>,
    parts: Vec<Option<(f64, f64, f64)>>,
    /// Sized pools compare against the last restate to detect newly available room.
    last_in_flight: i64,
    /// A bit a load limit that warned of this worker's missing window, once.
    warned: u8,
    /// True while this member contributes to `load_limits.unobservable_in_flight`.
    unobservable: bool,
    /// Unregister on drop. Only first-pool `sent.in_flight` members with a runtime register.
    _observer: Option<LoadObserverGuard>,
}

impl Drop for Member {
    fn drop(&mut self) {
        if self.unobservable {
            self.load_limits.unobservable_left();
        }
    }
}

/// Key by worker ID and first rank to distinguish rank objects at one address.
type Key = (WorkerId, u16);
type Sizing = Mutex<FxHashMap<Key, Weak<WorkerLoad>>>;

/// Distinguish registrations that reuse an address.
fn object(worker: &Arc<dyn Worker>) -> *const () {
    Arc::as_ptr(worker).cast()
}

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
    /// One row if a limit names a signal, empty until a report is read.
    cells: SignalCells,
    valid_through: u64,
    of: Vec<Member>,
}

impl Held {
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

    /// Read the old marks before removing sends from the tally. Then read and publish the
    /// parts before rereading the tally and replacing the verdict. A send between removal
    /// and the part read can count twice until the next restate, but cannot slip between them.
    /// Workers unroutable before the overload veto have no room. For missing inputs see
    /// [`LoadLimitRule::part`] and the controller exception in [`LoadLimits::counts_nothing`].
    fn restate(
        &mut self,
        (id, first): Key,
        now_micros: u64,
        max_age_micros: u64,
        wake_sized: bool,
    ) -> bool {
        let worker = &self.worker;
        let ready = object_stated(&**worker).0.routable_ignoring_overload();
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
            // Read `sent.in_flight` live at judgment when required. It stays out of the part.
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
                    if rule.reads_report() && report.is_none() {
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
                // Read after publication to catch picks and sends that saw the old values.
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

    fn readiness_changed(&self) -> bool {
        let ready = object_stated(&*self.worker).0.routable_ignoring_overload();
        self.of
            .iter()
            .any(|member| (member.since.load.over.load(Relaxed) & NOT_READY == 0) != ready)
    }

    fn holds(&self, worker: &Arc<dyn Worker>) -> bool {
        Arc::ptr_eq(&self.worker, worker)
    }

    fn object(&self) -> *const () {
        object(&self.worker)
    }

    /// Keep pool memberships but discard the previous registration's report.
    fn stand_as(&mut self, worker: &Arc<dyn Worker>, key: Key, wake: Option<&InFlightWake>) {
        let old = std::mem::replace(self, Self::of(worker));
        for member in old.of {
            member.since.gone();
            self.join(&member.load_limits, member.pool, key, wake);
        }
    }

    fn join(
        &mut self,
        load_limits: &Arc<LoadLimits>,
        pool: usize,
        (id, first): Key,
        wake: Option<&InFlightWake>,
    ) -> bool {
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
            return true;
        }
        false
    }

    pub(super) fn since_in(&self, limits: &Arc<LoadLimits>, pool: usize) -> Option<&Arc<Since>> {
        self.of
            .iter()
            .find(|m| m.since.stands_in(limits, pool))
            .map(|m| &m.since)
    }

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

type Workers = Arc<[Arc<dyn Worker>]>;
type LabelCut<'a> = (u64, &'a [u32]);

/// Weak pool list with original positions, keys, request phase and label mask.
type Listed = (Weak<[Arc<dyn Worker>]>, Box<[(u32, Key)]>, Phase, u64);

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
    last_cursor: LoadCursor,
    known: Vec<Known>,
    workers: FxHashMap<Key, Held>,
    by_url: FxHashMap<Box<str>, FxHashSet<Key>>,
    expiries: BTreeSet<(u64, Key)>,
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
        keys.insert(key);
    } else {
        by_url.insert(url.into(), FxHashSet::from_iter([key]));
    }
}

fn unindex_url(by_url: &mut FxHashMap<Box<str>, FxHashSet<Key>>, url: &str, key: Key) {
    if let Some(keys) = by_url.get_mut(url) {
        keys.remove(&key);
        if keys.is_empty() {
            by_url.remove(url);
        }
    }
}

fn rebind_held(
    held: &mut Held,
    worker: &Arc<dyn Worker>,
    key: Key,
    wake: Option<&InFlightWake>,
    by_url: &mut FxHashMap<Box<str>, FxHashSet<Key>>,
    expiries: &mut BTreeSet<(u64, Key)>,
) {
    let old_valid = held.valid_through;
    let new_url = worker.url();
    if held.worker.url() != new_url {
        unindex_url(by_url, held.worker.url(), key);
        index_url(by_url, new_url, key);
    }
    held.stand_as(worker, key, wake);
    held.valid_through = 0;
    update_expiry(expiries, key, old_valid, 0);
}

enum Update<'a> {
    Join(Option<&'a LoadSnapshot>),
    Publication,
    /// A report or a named value aged out: restate those workers alone.
    Refresh,
    Sweep,
}

/// Each rank maps to all its object's pools. Writes through an old table can still reach
/// a departed member, but its tallies no longer count.
type Senders = FxHashMap<Key, Arc<[Arc<Since>]>>;

#[derive(Debug)]
struct Admission {
    name: Box<str>,
    bands: (i32, i32),
    rules: Arc<[LoadLimitRule]>,
    hold: Hold,
    /// Float bits of the host count for new automatic holds. Zero before the first count,
    /// unused for fixed shares.
    part: AtomicU64,
    counts: ArcSwap<Counts>,
}

/// Position identifies each rate limit within its admission for metrics and across specs.
/// The flags summarize the list at activation.
#[derive(Debug)]
struct Limited {
    name: Box<str>,
    limits: Box<[Limit]>,
    enforces: bool,
    /// At least one limit charges tokens and needs a true-up.
    trues: bool,
    by_kind: bool,
    estimates: bool,
}

/// Active admissions only. Load and rate admissions have separate indices.
#[derive(Debug)]
pub(crate) struct Admitted {
    admissions: Vec<Admission>,
    /// Binding to active load admission, in spec order.
    of_binding: Vec<Option<usize>>,
    limited: Vec<Limited>,
    /// Binding to active rate admission, in spec order.
    limited_of_binding: Vec<Option<usize>>,
    trues: bool,
    /// The age past which a report is stale (`view.max_report_age_ms`).
    max_age_micros: u64,
    valid_through: AtomicU64,
    senders: ArcSwap<Senders>,
    kept: Mutex<Kept>,
    generation: u64,
    active: OnceLock<Arc<booked::ActiveBookings>>,
    /// By request key until lease end, keep the booked part and the amount charged.
    bookings: booked::Bookings,
    columns: Box<[SignalColumn]>,
    untold: Vec<(usize, Arc<DispatchCredit>)>,
    sized: bool,
    /// Report-only limits need no dispatch tracking.
    reads_sends: bool,
    /// Only `sent.in_flight` needs notifications for extra guards on a single placement.
    reads_in_flight: bool,
    /// Any load limit derives its capacity from `Worker::running_window`.
    reads_window: bool,
    /// Worker IDs selected by pools after label filtering survive list drops and spec changes.
    /// See [`Self::unlisted`] for removals and [`Self::lists_one`] for first entry.
    listed: ArcSwap<FxHashSet<WorkerId>>,
    /// Publish additions before advancing this generation and both before reading send counts.
    /// A reader of the previous generation placed before entry. Removals leave it unchanged.
    listed_born: AtomicU64,
    keeps: bool,
    hears_no_report: AtomicBool,
    alone: bool,
    /// A rate limit or hold uses `share: auto` based on independently deciding hosts.
    follows: bool,
    /// Zero until the first positive count. Publish last so [`Self::awaits_hosts`] sees the
    /// turn's other writes when it observes the count.
    hosts: AtomicU32,
    first: OnceLock<FirstPass>,
    /// The clock's micros at the first turn that found no count, and how long the document
    /// has waited for one since ([`Self::waited_micros`]).
    waits: (AtomicU64, AtomicU64),
    /// The turns' own lock: one turn runs at a time ([`Self::turn`]).
    turning: Mutex<()>,
    owes: Arc<AtomicBool>,
    in_flight_wake: OnceLock<InFlightWake>,
}

impl Admitted {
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
            generation: 0,
            active: OnceLock::new(),
            bookings: booked::Bookings::default(),
            columns: Box::default(),
            untold: Vec::new(),
            sized: false,
            reads_sends: false,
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

    pub(crate) fn share_bookings(&self, bookings: Arc<booked::ActiveBookings>) {
        let _ = self.active.set(bookings);
    }

    pub(crate) fn share_in_flight_wake(&self, id: usize, wake: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.in_flight_wake.set(InFlightWake { id, wake });
    }

    /// If any load limit reads tokens left to prefill, use [`Self::sent_left`] with the decision's
    /// holding. Otherwise load limits take whole sends even if a profile credits remainders.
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

    /// When only load limits use send counts, a placement owes no send if its list contains
    /// no listed ID. At first pool entry a worker lacks those sends until a report includes them.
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
        let mut next = FxHashSet::clone(&listed);
        next.extend(new);
        self.relist(next);
    }

    fn relist(&self, next: FxHashSet<WorkerId>) {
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

    /// A budget for part of the input uses the cached-token estimate if the decision takes one.
    pub(crate) fn takes_estimates(&self) -> bool {
        self.limited.iter().any(|limited| limited.estimates)
    }

    /// Use [`Self::limited_place_of`] for `place`. Without a budget for part of the input,
    /// the list charges the whole body.
    pub(crate) fn estimates_at(&self, place: usize) -> bool {
        let limited = self.limited.get(place);
        limited.is_some_and(|limited| limited.estimates)
    }

    /// Active rate limits for binding `at`, whether any enforce and the admission name for
    /// looking up a waiting ticket. If none enforce, the judge can skip the enforcement pass.
    pub(crate) fn limited_of(&self, at: u32) -> Option<(&[Limit], bool, &str)> {
        let limited = self.limited_of_binding.get(at as usize).copied();
        let limited = limited.flatten().and_then(|at| self.limited.get(at))?;
        Some((&limited.limits, limited.enforces, &limited.name))
    }

    pub(crate) fn limits_of(&self, at: u32) -> &[Limit] {
        self.limited_of(at).map_or(&[], |(limits, ..)| limits)
    }

    /// A charge identifies its limits by this index into the rate admissions.
    pub(crate) fn limited_place_of(&self, at: u32) -> Option<usize> {
        self.limited_of_binding.get(at as usize).copied().flatten()
    }

    /// At lease end, true up by kind if the flag is set, otherwise use one total.
    /// An out-of-range charge index has no limits.
    pub(crate) fn trued_at(&self, place: usize) -> (&[Limit], bool) {
        match self.limited.get(place) {
            Some(limited) => (&limited.limits, limited.by_kind),
            None => (&[], false),
        }
    }

    /// Returns the binding's rate limits and enforcement flag as in [`Self::limited_of`].
    /// Only token limits need a charge record, so only those lists return an index too.
    pub(crate) fn kept_of(&self, at: u32) -> Option<(&[Limit], bool, Option<usize>)> {
        let place = self.limited_place_of(at)?;
        let limited = self.limited.get(place)?;
        let kept = limited.trues.then_some(place);
        Some((&limited.limits, limited.enforces, kept))
    }

    /// Token limits need lease ends and releases. Keep the charge until true-up at lease end.
    pub(crate) const fn trues_up(&self) -> bool {
        self.trues
    }

    pub(crate) fn trues_at(&self, at: u32) -> bool {
        let limited = self.limited_place_of(at);
        let limited = limited.and_then(|place| self.limited.get(place));
        limited.is_some_and(|limited| limited.trues)
    }

    /// Only load admissions with [`LoadLimits::sized`] use the estimate to size bookings.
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

    /// Only whole counts can continue under a new report delay without a time limit
    /// (`Engine::keep_from`). Remainders need matching settings. Timed counts take no ends
    /// and retain the copied sizes, possibly whole even for a remainder count.
    ///
    /// For untimed counts, `DispatchCredit::ends_from` treats prior sends as ended when load
    /// limits start or resume, or a copy gets no forwarded updates. Lifting a time limit or
    /// adding a new limit at a new delay can reuse an unused untimed whole count instead.
    /// Missed ends could otherwise block a sends-only queue until a silent worker leaves.
    /// After a reset, earlier leases enter as ended even if dispatched later. Use can read low
    /// until each ends or a report releases its credit. `enforce` may admit to its ceiling
    /// beside earlier sends. See [`LoadLimitRule::part`] for partial releases.
    pub(crate) fn reads(&self, count: &Arc<DispatchCredit>) -> bool {
        let mut rules = self.admissions.iter().flat_map(|of| &*of.rules);
        let reads = |sent: &Arc<DispatchCredit>| Arc::ptr_eq(sent, count);
        rules.any(|rule| rule.sent.as_ref().is_some_and(reads))
    }

    /// Look for the previous whole count by admission name and pool. With load limits in
    /// both specs and no time limit, changing only the delay preserves earlier sends and
    /// ends under the new delay. A profile keeping the old settings without a load limit
    /// gets a separate copy. A later load limit on that copy reads earlier sends as ended.
    /// If two limits split one count across delays, the unchanged one or otherwise the first
    /// keeps the rows. The other receives a copy with updates (`DispatchCredit::copy_told`).
    /// For untold picks see [`Self::succeed_untold`].
    ///
    /// Raising the delay can undercount sends released between the new and old cutoffs, even
    /// by a decision still using the old delay. Their ends deduct nothing. A sample later by
    /// the delay difference covers the gap. Lowering the delay opens no such gap.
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

    /// Charge before judgment and holding.
    pub(crate) fn has_limits(&self) -> bool {
        !self.limited.is_empty()
    }

    /// For a three-list request, consult the encoder list only if the model's own limits
    /// also read that pool.
    pub(crate) fn reads_encoders(&self) -> bool {
        let mut rules = self.admissions.iter().flat_map(|of| &*of.rules);
        rules.any(|rule| rule.pool == LoadLimits::ENCODERS)
    }

    pub(crate) fn limits_by_tenant(&self) -> bool {
        let mut limits = self.limited.iter().flat_map(|limited| &*limited.limits);
        limits.any(|limit| limit.by() == RateLimitBy::Tenant)
    }

    /// Share one [`LoadLimitRule::untold`] count per pool, time limit and report delay.
    /// Match the side's release rules for reports covering a send after its delay, expiry
    /// and row removal. Without a time limit, track request ends too ([`Self::untold_ended`]).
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
        self.reads_in_flight |= rules.iter().any(|rule| rule.terms.in_flight != 0.0);
        self.reads_window |= rules
            .iter()
            .any(|rule| matches!(rule.capacity, Some(OwnLimit::RunningWindow)));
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

    /// Supply the full spec list if any load limit names a signal, otherwise none. Column
    /// indices refer to the full list, so truncation could lose a later signal. A scheduler
    /// requires a limit counting sends. Signal-only rules share the reports requested by
    /// [`Self::needs`].
    pub(crate) fn name_signals(&mut self, columns: &[SignalColumn]) {
        self.columns = columns.into();
    }

    pub(crate) fn of_binding(&self, at: u32) -> Option<usize> {
        *self.of_binding.get(at as usize)?
    }

    /// Returns whether reports and request sizes are needed. Reports retire sends even
    /// when the rule reads no report field. Token pricing needs request sizes for both
    /// load and rate limits, including tokens left to prefill.
    pub(crate) fn needs(&self) -> (bool, bool) {
        let mut rules = self.admissions.iter().flat_map(|a| a.rules.iter());
        let sizes = rules.any(|rule| rule.terms.sizes_sends() || rule.left.is_some());
        let mut limits = self.limited.iter().flat_map(|limited| &*limited.limits);
        (
            self.has_load_limits(),
            sizes || limits.any(Limit::counts_tokens),
        )
    }

    /// In `enforce`, use the held band's `timeout_ms` or the hold's default without an entry.
    /// Return `None` for other bands, modes or missing admissions. This reads the spec without
    /// locking or creating load limits.
    #[cfg(feature = "follower")]
    pub(crate) fn held_wait(&self, admission: usize, priority: i32) -> Option<Duration> {
        let of = self.admissions.get(admission)?;
        let holds = of.hold.enforce && of.bands.0 <= priority && priority <= of.bands.1;
        let own = of.hold.entries.of_band(priority);
        let wait = own.map_or(of.hold.queue_timeout_ms, |entry| entry.queue_timeout_ms);
        holds.then(|| Duration::from_millis(wait.into()))
    }

    /// The ticket queue gets the admission name and hold with the same access guarantees
    /// as [`Self::held_wait`]. Missing admissions return `None`.
    #[cfg(feature = "follower")]
    pub(crate) fn hold_of(&self, admission: usize) -> Option<(&str, Hold)> {
        let of = self.admissions.get(admission)?;
        Some((&*of.name, of.hold))
    }

    /// Host tickets and refusals at capacity or closure share [`LoadLimits::count`]'s counters.
    /// An absent admission contributes nothing.
    #[cfg(feature = "follower")]
    pub(crate) fn judged(&self, admission: usize, priority: i32, judged: Judged) {
        if let Some(of) = self.admissions.get(admission) {
            of.counts.load().count(priority, judged);
        }
    }

    /// Only the controller hears reports. For this spec, existing and future report-dependent
    /// limits count no workers here, emit no edges or series and cannot hold ticketless
    /// requests. Repeated calls have no effect.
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
            expiries.insert((0, key));
        }
        *last_cursor = LoadCursor::default();
        self.valid_through.store(0, Release);
    }

    /// Whether `admission` holds requests of some band in a queue.
    pub(crate) fn schedules(&self, admission: usize) -> bool {
        self.admissions
            .get(admission)
            .is_some_and(|of| of.bands.0 <= of.bands.1)
    }

    /// Whether some admission holds requests in a queue.
    pub(crate) fn queues_requests(&self) -> bool {
        (0..self.admissions.len()).any(|admission| self.schedules(admission))
    }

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
        // Set before the first restate so report-dependent limits emit no edges here.
        if self.hears_no_report.load(Relaxed) {
            load_limits.hear_no_report();
        }
        // Hold the same lock as `turn` from reading the share through insertion.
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

    /// A list joins the pool's live lists on first use. When the host hears reports, use
    /// the latest publication across request, admission task and pool for each worker.
    /// Only label matches contribute reports and sends. Supply the label mask and matching
    /// positions in ascending order as `cut`, or `None` for the whole list.
    pub(crate) fn staffed(
        &self,
        load_limits: &Arc<LoadLimits>,
        (pool, phase): (usize, Phase),
        (workers, ids, cut): (&Workers, &[WorkerId], Option<LabelCut<'_>>),
        loads: Option<&LoadSnapshot>,
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let mut kept = self.kept.lock();
        let Kept {
            known,
            workers: held,
            by_url,
            expiries,
            ..
        } = &mut *kept;
        let Some(known) = known
            .iter_mut()
            .find(|known| Arc::ptr_eq(&known.load_limits, load_limits))
        else {
            return false;
        };
        let (labels, cut) = cut.map_or((0, None), |(m, p)| (m, Some(p)));
        let ranks = workers
            .iter()
            .map(|worker| stated_rank(&worker.metadata().spec));
        let of_the_cut = |place: &u32| cut.is_none_or(|cut| cut.binary_search(place).is_ok());
        let keys = (0..).zip(ids.iter().copied().zip(ranks));
        let listed = keys.zip(workers.iter());
        let members: Vec<_> = listed.filter(|((place, _), _)| of_the_cut(place)).collect();
        let keys: Box<[(u32, Key)]> = members.iter().map(|(key, _)| *key).collect();
        let wake = self.in_flight_wake.get();
        let mut joined = false;
        for ((_, key), worker) in members {
            let held = match held.entry(key) {
                Entry::Occupied(entry) => {
                    let held = entry.into_mut();
                    if !held.holds(worker) {
                        // The last list asked wins, even an older registration. While unready it
                        // does not count. After its list drops, a whole pass can restore the current
                        // object. A sweep reads no report, so a later snapshot must supply it.
                        rebind_held(held, worker, key, wake, by_url, expiries);
                    }
                    held
                }
                Entry::Vacant(entry) => {
                    index_url(by_url, worker.url(), key);
                    entry.insert(Held::of(worker))
                }
            };
            joined |= held.join(load_limits, pool, key, wake);
        }
        if joined && load_limits.hold().keeps() {
            self.active().attach(load_limits, pool, held, &self.owes);
        }
        // From the new generation on, placements whose lists include these IDs owe sends.
        self.list(keys.iter().map(|(_, (id, _))| *id));
        // An empty list is lent with a cell of its request's own, so each
        // request asks it anew: one entry of it stands, however many ask.
        let listed = Arc::downgrade(workers);
        let standing = &mut known.lists[pool];
        if !standing
            .iter()
            .any(|(w, _, p, l)| w.ptr_eq(&listed) && *p == phase && *l == labels)
        {
            standing.push((listed, keys, phase, labels));
        }
        self.restated(&mut kept, Update::Join(loads), clock, now)
    }

    /// Call when [`LoadLimits::needs_unobservable_recheck`] is true. Hold `kept` through count
    /// and latch publication to serialize with restates. Recheck first-pool `sent.in_flight`
    /// members without observers. After unwind, include observable members before clearing
    /// the stale generation so rolled-back picks in mixed pools can reopen immediately.
    /// Reports cleared marks, restored room, stale recovery or a load drop in a sized pool
    /// with waiting tickets.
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

    /// Once a second, refresh health, report age and list membership. Sweep ended eviction
    /// entries after restating, even for lists nobody visits. Outside the restate lock,
    /// drop refilled rate counters and report once why a request passed uncounted.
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

    /// Set during validation when an automatic share gets the whole amount because the
    /// host supplies no host count.
    pub(crate) fn stand_alone(&mut self) {
        self.alone = true;
    }

    /// Report the [`Self::stand_alone`] assumption once at spec startup.
    pub(crate) fn alone(&self) -> bool {
        self.alone
    }

    /// Called before the document can answer its first request, including on a reload.
    pub(crate) fn share_first(&self, first: &FirstPass) {
        if self.follows {
            self.first.get_or_init(|| first.clone());
        }
    }

    /// Shares following a host count read zero until a turn publishes a positive count.
    /// See [`Self::stand_alone`] for hosts that supply no count.
    pub(crate) fn awaits_hosts(&self) -> bool {
        self.follows && self.hosts.load(Acquire) == 0
    }

    /// A positive count divides worker room and rate budgets. Settle rate limits before
    /// locking workers. Invalidate thresholds before publishing shares. The sweep rebuilds them.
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
        }
        self.hosts.store(hosts, Release);
    }

    /// Elapsed microseconds to the first count or so far, measured by turns. Zero if never delayed.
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
        clock: &DecisionClock,
        now: Instant,
    ) -> bool {
        let now_micros = clock.micros(now);
        let Kept {
            latest,
            last_cursor,
            known,
            workers,
            by_url,
            expiries,
            share_changed,
        } = kept;
        let latest = latest.as_deref();
        let refresh = matches!(update, Update::Refresh);
        let (whole, given, published, is_sweep) = match update {
            Update::Join(loads) => (true, loads, latest, false),
            Update::Publication => (false, None, latest, false),
            Update::Refresh => (false, None, None, false),
            Update::Sweep => (true, None, None, true),
        };
        let mut reopened = false;
        if whole {
            let mut standing = FxHashSet::default();
            for (at, known) in known.iter_mut().enumerate() {
                // A ticket can survive a reload onto limits no request has used.
                let mut every = known.lists.iter().flatten();
                let listed = every.any(|(list, ..)| list.strong_count() != 0);
                let unasked = !listed && known.load_limits.never_listed();
                for (pool, lists) in known.lists.iter_mut().enumerate() {
                    lists.retain(|(list, ..)| list.strong_count() != 0);
                    let keys = lists.iter().flat_map(|(_, keys, ..)| keys.iter());
                    let before = standing.len();
                    standing.extend(keys.map(|(_, key)| (at, pool, *key)));
                    let stand = (!lists.is_empty()).then(|| standing.len() - before);
                    reopened |= known.load_limits.staff(pool, stand, unasked);
                }
            }
            let at_of = |load_limits: &Arc<LoadLimits>| {
                let mut known = known.iter();
                known.position(|known| Arc::ptr_eq(&known.load_limits, load_limits))
            };
            // Ignore objects outside the label cut. A list dropped since the membership
            // check keeps its members for this pass only, pending the next whole pass.
            let lists = known.iter().flat_map(|known| known.lists.iter().flatten());
            let alive: Vec<_> = lists
                .filter_map(|(list, keys, ..)| Some((list.upgrade()?, keys)))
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
                    // A surviving list may name another registration at this address.
                    let stands = alive.iter().find_map(|(list, keys)| {
                        let (at, _) = keys.iter().find(|(_, named)| named == key)?;
                        list.get(*at as usize)
                    });
                    if let Some(stands) = stands {
                        rebind_held(
                            held,
                            stands,
                            *key,
                            self.in_flight_wake.get(),
                            by_url,
                            expiries,
                        );
                        if published.is_none() {
                            *last_cursor = LoadCursor::default();
                        }
                    }
                }
                for member in leave {
                    member.since.gone();
                }
            }
            workers.retain(|_, held| held.in_a_pool());
            if is_sweep {
                by_url.retain(|url, keys| {
                    keys.retain(|key| workers.get(key).is_some_and(|h| h.worker.url() == &**url));
                    !keys.is_empty()
                });
                expiries
                    .retain(|&(at, key)| workers.get(&key).is_some_and(|h| h.valid_through == at));
            }
            let mut senders = Senders::default();
            for (key, held) in workers.iter() {
                senders.extend(held.senders(*key));
            }
            // Publish before reading credit. A send writes credit before reading this table.
            // Sequential consistency across all four operations ensures a send missed by the
            // first restate sees the joining member.
            self.senders.store(Arc::new(senders));
        }
        let (given, published) = if self.hears_no_report.load(Relaxed) {
            (None, None)
        } else {
            (given, published)
        };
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
        let incremental = if whole {
            None
        } else {
            published.and_then(|loads| loads.changed_since(*last_cursor))
        };
        let through = if let Some(changed_urls) = incremental {
            for url in changed_urls {
                if let Some(keys) = by_url.get(url) {
                    for &key in keys {
                        if let Some(held) = workers.get_mut(&key) {
                            let old = held.valid_through;
                            let new = held.read(None, published, clock, &self.columns);
                            let (until, woke) = held.refresh_until(
                                key,
                                now_micros,
                                self.max_age_micros,
                                &self.columns,
                                new,
                            );
                            update_expiry(expiries, key, old, until);
                            reopened |= woke;
                        }
                    }
                }
            }
            if let Some(loads) = published {
                *last_cursor = loads.cursor();
            }
            reopened |= self.restate_expired(workers, expiries, now_micros);
            next_live_expiry(workers, expiries)
        } else if !whole && !refresh && published.is_none() {
            reopened |= self.restate_expired(workers, expiries, now_micros);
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
            let mut through = u64::MAX;
            for (&key, held) in workers.iter_mut() {
                let old = held.valid_through;
                let new = held.read(given, published, clock, &self.columns);
                let changed = new || force_all || (is_sweep && held.readiness_changed());
                let (until, woke) = held.refresh_until(
                    key,
                    now_micros,
                    self.max_age_micros,
                    &self.columns,
                    changed,
                );
                if whole || published.is_some() {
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
        self.valid_through.store(through, Release);
        reopened | self.takes_owed()
    }

    fn restate_expired(
        &self,
        workers: &mut FxHashMap<Key, Held>,
        expiries: &mut BTreeSet<(u64, Key)>,
        now_micros: u64,
    ) -> bool {
        let mut reopened = false;
        let mut reinsert_zero = Vec::new();
        while let Some(&(at, key)) = expiries.first() {
            if at != 0 && now_micros <= at {
                break;
            }
            expiries.pop_first();
            if let Some(held) = workers.get_mut(&key) {
                let (until, woke) =
                    held.refresh_until(key, now_micros, self.max_age_micros, &self.columns, false);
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
    fn latched(&self, known: &mut [Known]) {
        for known in known {
            known.load_limits.latched();
            if let Some(admission) = self.admissions.get(known.admission) {
                let (load_limits, said) = (&known.load_limits, &mut known.said);
                load_limits.say(said, &admission.name, &known.model);
            }
        }
    }

    /// Restate just the target worker or pair. After eviction, the waiting ticket must see
    /// the vacancy before its turn. A listed `sent.in_flight` guard drop can reopen capacity
    /// without waiting for a report or sweep. Dropped `Placed::ahead` guards and single ends
    /// can instead rejudge live members directly ([`Self::rejudge_in_flight`]).
    /// As with reports and upkeep, release `kept` before taking the tickets lock.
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

    /// For an extra `sent.in_flight` guard on an already sent single placement, reconcile
    /// live load idempotently across reports. Added load alone warrants no sized wake.
    /// Look for cleared marks or room gained as dispatch credit drains.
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
            // The rank can belong to an object keyed by an earlier first rank of this worker.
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

    /// Add to each member for this rank. Keep the [`Senders`] table through the additions.
    /// Write dispatch credit first so a concurrent join cannot miss the send on both sides.
    /// A send without a lease counts from dispatch under the counting spec's generation,
    /// even if decided earlier. Its placement reports the end only while that spec stands
    /// (`Engine::sent_ended`).
    ///
    /// A lease issued before its worker's row was removed but dispatched after the row returns
    /// can add a part its end cannot remove until that worker's next report or membership change.
    pub(crate) fn sent(&self, worker: WorkerId, rank: u16, part: Part) {
        self.sent_as(worker, rank, part, None, None);
    }

    /// For a decision reporting `held` prompt tokens, sized first-pool limits must credit
    /// the same remainder and floor as the next restate ([`LoadLimits::left`]). A reported
    /// holding of zero leaves the send whole.
    pub(crate) fn sent_left(&self, worker: WorkerId, rank: u16, part: Part, held: u32) {
        self.sent_as(worker, rank, part, Some(held), None);
    }

    /// Skip `booked` because the part already stands there. Other members still need the send.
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

    /// Match [`SendSize`] so the next restate removes the same amount and eviction credit
    /// agrees. Without a holding value only requests and tokens move.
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

    /// For a side hidden from the profile by a sessions rule, update each of that pool's
    /// own counts once before [`Self::sent`]. The restate takes the member's sends before
    /// reading these counts, so it cannot miss both. Leases older than the count's end
    /// cutoff enter as ended (see [`DispatchCredit::ahead`]). Untold sends and their ends
    /// name no teller and are never forwarded to copies.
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

    /// Report the end at full size to the same pool's own counts as [`Self::dispatched_untold`].
    /// Each count applies its own cutoff.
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

    /// A removed row takes its sends with it. See [`Self::sent`] for dispatch after reentry.
    pub(crate) fn membership(&self, change: &crate::tracking::Membership<'_>) {
        for (_, count) in &self.untold {
            count.membership(change);
        }
        self.unlisted(change);
    }

    /// Serialize writes under `kept`. Removal, replacement and snapshot omission preserve
    /// the generation because no cached negative becomes positive. A pool can list the ID
    /// again after a lock-free miss, just as after the change. Sorting snapshot IDs avoids
    /// scanning the snapshot for every listed worker.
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

    /// Call before the first decision because load limits take counters at creation.
    /// Matching admission names share cells so decisions under either engine contribute
    /// to the same monotonic counts. A rate limit inherits settled spending only at the
    /// same position under the same name and key (see [`Self::settle`]). Transfer untold
    /// sends separately with [`Self::succeed_untold`], even after an engine without admissions.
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
        // Placements over lists containing inherited IDs owe sends from the first decision.
        // IDs added after this read enter on their pool's first request under the new engine.
        let stood = standing.listed.load_full();
        if !stood.is_empty() {
            let _kept = self.kept.lock();
            self.relist(FxHashSet::clone(&stood));
        }
    }

    /// Inherit live standing worker lists and restaff matching `(admission, model, pool)`
    /// entries before waiting tickets are woken (`Pushing::applied`), preserving newer observed
    /// per-worker reports/withdrawals ahead of `standing.latest`/`newest`.
    pub(crate) fn succeed_lists(
        &self,
        standing: &Self,
        (s_eng, s_lists): (&Engine, &ViewLists),
        (o_eng, o_lists): (&Engine, &ViewLists),
        newest: Option<Arc<LoadSnapshot>>,
        clock: &DecisionClock,
        now: Instant,
    ) {
        if !self.has_load_limits() || !standing.has_load_limits() {
            return;
        }
        let same_cols = standing.columns.len() == self.columns.len()
            && standing.columns.iter().zip(&*self.columns).all(|(a, b)| {
                (a.name(), a.unit(), a.across_ranks(), a.max_age_micros())
                    == (b.name(), b.unit(), b.across_ranks(), b.max_age_micros())
            });
        let (standing_latest, inherited, mut observed) = {
            let stood = standing.kept.lock();
            if stood.known.is_empty() {
                return;
            }
            let mut inherited = Vec::new();
            'known: for known in &stood.known {
                let Some(s) = standing.admissions.get(known.admission) else {
                    continue;
                };
                let Some(own_adm) = self.admissions.iter().position(|o| o.name == s.name) else {
                    continue;
                };
                let qpools = self.admissions[own_adm]
                    .rules
                    .iter()
                    .filter(|r| r.reads_sends())
                    .fold(0u8, |m, r| m | (1 << r.pool));
                let mut pools: [Vec<LiveList>; POOLS] = Default::default();
                for (pool, lists) in known.lists.iter().enumerate() {
                    let had = !lists.is_empty()
                        || known.load_limits.members[pool].load(Relaxed) & !UNLISTED != 0;
                    for (weak, keys, phase, _) in lists {
                        let Some(w) = weak
                            .upgrade()
                            .filter(|w| !w.is_empty() || self.schedules(own_adm))
                        else {
                            continue;
                        };
                        if let Some(((sa, _, sl), (oa, _, ol))) = s_eng
                            .admission_for(&known.model, *phase)
                            .zip(o_eng.admission_for(&known.model, *phase))
                        {
                            let sr = s_eng.pool_role(&known.model, *phase, pool, sa);
                            let or = o_eng.pool_role(&known.model, *phase, pool, oa);
                            if sa == known.admission
                                && oa == own_adm
                                && sr != 0
                                && sr == or
                                && s_lists.same_labels(sl, o_lists, ol)
                            {
                                pools[pool].push((w, keys.clone(), *phase, ol));
                            }
                        }
                    }
                    let needed = pool == 0
                        || (pool == 1
                            && (had || pools[0].iter().any(|(_, _, p, _)| *p == Phase::Prefill)));
                    if needed && qpools & (1 << pool) != 0 && pools[pool].is_empty() {
                        continue 'known;
                    }
                }
                if pools.iter().any(|l| !l.is_empty()) {
                    inherited.push((own_adm, known.model.clone(), pools));
                }
            }
            let mut observed = FxHashMap::default();
            if !self.hears_no_report.load(Relaxed) {
                for (&k, h) in &stood.workers {
                    let snap = [stood.latest.as_deref(), newest.as_deref()]
                        .into_iter()
                        .flatten()
                        .filter_map(|l| l.update_for(&h.worker).map(|u| u.publication()))
                        .max()
                        .unwrap_or(0);
                    if h.publication > snap {
                        let mut c = Held::of(&h.worker);
                        (c.publication, c.report, c.samples) =
                            (h.publication, h.report, h.samples.clone());
                        if same_cols {
                            c.cells = h.cells.clone();
                        }
                        observed.insert(k, c);
                    }
                }
            }
            (stood.latest.clone(), inherited, observed)
        };
        let entries: Vec<_> = inherited
            .into_iter()
            .filter_map(|(adm, model, pools)| Some((self.load_limits(adm, &model)?, pools)))
            .collect();
        if entries.is_empty() {
            return;
        }
        let mut kept = self.kept.lock();
        let given = match (&mut kept.latest, standing_latest, newest) {
            (Some(_), s, n) => n.or(s),
            (slot, Some(s), n) => {
                *slot = Some(s);
                n
            }
            (slot, None, n) => {
                *slot = n;
                None
            }
        };
        let wake = self.in_flight_wake.get();
        let mut ids = Vec::new();
        let Kept {
            known,
            workers,
            by_url,
            expiries,
            ..
        } = &mut *kept;
        for (limits, pools) in entries {
            if let Some(k) = known
                .iter_mut()
                .find(|k| Arc::ptr_eq(&k.load_limits, &limits))
            {
                for (pool, lists) in pools.into_iter().enumerate() {
                    let any = !lists.is_empty();
                    for (list, keys, phase, labels) in lists {
                        for &(place, key) in &keys {
                            if let Some(w) = list.get(place as usize) {
                                let h = workers.entry(key).or_insert_with(|| {
                                    index_url(by_url, w.url(), key);
                                    Held::of(w)
                                });
                                if !h.holds(w) {
                                    rebind_held(h, w, key, wake, by_url, expiries);
                                }
                                if observed
                                    .get(&key)
                                    .is_some_and(|o| o.holds(w) && o.publication > h.publication)
                                {
                                    if let Some(mut o) = observed.remove(&key) {
                                        (o.of, o.valid_through) =
                                            (std::mem::take(&mut h.of), h.valid_through);
                                        *h = o;
                                    }
                                }
                                h.join(&limits, pool, key, wake);
                            }
                            ids.push(key.0);
                        }
                        let listed = Arc::downgrade(&list);
                        if !k.lists[pool]
                            .iter()
                            .any(|(w, _, p, l)| w.ptr_eq(&listed) && *p == phase && *l == labels)
                        {
                            k.lists[pool].push((listed, keys, phase, labels));
                        }
                    }
                    if any && limits.hold().keeps() {
                        self.active().attach(&limits, pool, workers, &self.owes);
                    }
                }
            }
        }
        self.list(ids.into_iter());
        let _ = self.restated(&mut kept, Update::Join(given.as_deref()), clock, now);
    }

    /// Replace live weak list handles after a host republishes identical membership under new
    /// pool slices (`WorkerRegistry::publish_again`).
    pub(crate) fn rebind_lists(&self, pairs: &[(&Workers, &Workers)]) {
        let map: FxHashMap<_, _> = pairs
            .iter()
            .filter(|(o, n)| !Arc::ptr_eq(o, n) && o.len() == n.len())
            .map(|&(o, n)| (Arc::as_ptr(o), n))
            .collect();
        if map.is_empty() || !self.has_load_limits() {
            return;
        }
        for lists in self.kept.lock().known.iter_mut().flat_map(|k| &mut k.lists) {
            for (w, ..) in lists.iter_mut().filter(|(w, ..)| w.strong_count() != 0) {
                if let Some(n) = map.get(&w.as_ptr()) {
                    *w = Arc::downgrade(n);
                }
            }
            for i in (0..lists.len()).rev() {
                let (w, _, p, l) = &lists[i];
                if lists[..i]
                    .iter()
                    .any(|(sw, _, sp, sl)| sw.ptr_eq(w) && sp == p && sl == l)
                {
                    lists.swap_remove(i);
                }
            }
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

    /// Each active limit in policy order, with its admission and position.
    pub(crate) fn rate_limits(&self) -> impl Iterator<Item = (&str, usize, &Limit)> {
        self.limited.iter().flat_map(|list| {
            let limits = list.limits.iter().enumerate();
            limits.map(move |(at, limit)| (list.name.as_ref(), at, limit))
        })
    }

    /// Report each admission's rate limits by name and position. Include zero counts in
    /// [`limits::RESULTS`] order, both refusal counts by first exhausted amount, current
    /// counters and, for kind budgets, tokens reported by kind at request end.
    pub(crate) fn limit_counts(&self, mut each: impl FnMut(&str, usize, &limits::Counts)) {
        for (name, place, limit) in self.rate_limits() {
            each(name, place, &limit.read());
        }
    }

    /// Include zeros for held bands and outcomes applicable to the mode and queue entries.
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

    /// Include zeros for held bands and retain previously counted bands so waits and ends
    /// cover the same tickets. `count-only` issues none but can inherit counts under the
    /// same name, including tickets released by the switch.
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

    /// Include zeros for pairs of held, named bands where the arrival may evict the other
    /// band. Report other pairs only for actual evictions, including earlier specs and
    /// bands outside [`BANDS`].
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

    /// For a ticket whose limits may be gone, count by active admission name in either mode.
    /// No matching load admission means no count.
    pub(crate) fn ticket_ended(&self, name: &str, priority: i32, end: TicketEnd, waited: Duration) {
        let mut on = self.admissions.iter();
        if let Some(admission) = on.find(|admission| *admission.name == *name) {
            admission.counts.load().ended(priority, end, waited);
        }
    }

    /// Usage for requested models, excluding [`LoadLimits::counts_nothing`] rules.
    pub(crate) fn uses(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>)) {
        self.uses_told(|load_limit, _| each(load_limit));
    }

    /// Flag encoder limits with no counted workers and no list containing a worker. Their
    /// ratio is zero. Other reported limits with no counted workers have ratio one.
    pub(crate) fn uses_told(&self, mut each: impl FnMut(AdmissionLoadLimitUse<'_>, bool)) {
        let kept = self.kept.lock();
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
    }

    /// Check after each call that may end a turn or remove a part. On `true` the host must
    /// wake its ticket orders.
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

type LiveList = (Workers, Box<[(u32, Key)]>, Phase, u64);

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
    /// Scrape totals include host additions since each restate for workers contributing
    /// to [`AdmissionLoadLimitUse::used`].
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
    /// Bindings naming an active admission require the full decision. For load limits,
    /// lease picks to observe dispatches. Update tallies before limits, including for sends
    /// without a lease that may have been placed under the previous spec.
    ///
    /// Rate limits alone require neither dispatch accounting nor a host band. Token limits
    /// still need a lease for each charged request to true up at its end.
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

    /// The controller handles the wait in the host's place and checks for eviction rights
    /// when filing booked picks and reporting booked lease events.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) const fn puts_out(&self) -> bool {
        self.seat_flags & PUTS_OUT != 0
    }

    /// A controller decides a single-request frame separately for estimate matching or
    /// possible eviction.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) const fn decides_apart(&self) -> bool {
        self.seat_flags & (super::ESTIMATES | PUTS_OUT) != 0
    }

    /// `None` when the spec enables no admissions.
    #[inline]
    pub(crate) fn admitted(&self) -> Option<&Arc<Admitted>> {
        self.admitted.as_ref()
    }

    /// A named profile's engine and `whole` must agree on admissions and bindings. Share their
    /// limits so reports and sends affect the same workers and the active engine's lease
    /// events end the right bookings. An engine without active admissions takes none.
    pub(crate) fn share_admitted(&mut self, whole: &Self) {
        if self.admitted.is_some() {
            self.admitted.clone_from(&whole.admitted);
        }
    }

    /// Check whether any eligible binding requires admission before the decision, including
    /// rate limits alone. If no binding needs request facts, the first takes every request
    /// for this model and phase.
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

    /// Tenant limits require the request's tenant (see [`Self::asks_of_callers`]).
    pub(crate) fn limits_by_tenant(&self) -> bool {
        let admitted = self.admitted.as_ref();
        admitted.is_some_and(|admitted| admitted.limits_by_tenant())
    }

    /// `tenant-fair` queues file tickets by the request's tenant (see [`Self::asks_of_callers`]).
    pub(crate) fn orders_by_tenant(&self) -> bool {
        let mut admissions = self.admitted.iter().flat_map(|on| &on.admissions);
        admissions.any(|of| of.hold.entries.by_tenant())
    }

    /// Returns the active load admission, whether all eligible bindings name it and the
    /// worker label mask of those naming it (zero without labels). Validation requires those
    /// bindings to agree on admission and mask. Rate-only bindings count as unnamed here.
    /// If some omit the admission, consult the request's own binding before holding it.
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
            let at = self.binding_position(model, phase)?;
            admission = named(at as usize).map(|name| (name, self.labels_at(at)));
        }
        let (admission, labels) = admission?;
        Some((admission, every, labels))
    }

    /// Pool-role bitmask for bindings naming `adm` at `(model, phase)`.
    pub(crate) fn pool_role(&self, model: &str, phase: Phase, pool: usize, adm: usize) -> u8 {
        let role = |p: super::Plan| match pool {
            LoadLimits::ENCODERS => u8::from(matches!(p, super::Plan::Epd { .. })),
            1 => u8::from(p.pairs(phase)),
            _ => u8::from(p.pairs(phase)) + 1,
        };
        let of = |i: usize| {
            u32::try_from(i)
                .ok()
                .and_then(|i| self.admitted.as_ref()?.of_binding(i))
        };
        let bit = |i: usize| (of(i) == Some(adm)).then(|| role(self.bindings[i].binding.plan));
        if self.matches_requests() {
            self.taker_places(model, phase)
                .filter_map(bit)
                .fold(0, |a, b| a | b)
        } else {
            self.binding_position(model, phase)
                .and_then(|i| bit(i as usize))
                .unwrap_or(0)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TicketCounts<'a> {
    pub(crate) admission: &'a str,
    /// Without an aging queue, show [`TicketEnd::Aged`] only if this name counted one.
    pub(crate) ages: bool,
    /// In [`TicketEnd`] order. Outer `None` omits an unheld band with no history. Inner `None`
    /// groups bands outside [`BANDS`].
    pub(crate) ended: [Option<(Option<i32>, [u64; ENDS])>; BANDS.len() + 1],
    /// Noncumulative buckets ending at [`WAIT_BOUNDS_MICROS`], then overflow.
    pub(crate) waits: [u64; WAIT_BOUNDS_MICROS.len() + 1],
    pub(crate) waited_micros: u64,
}

/// Evictions by band pair. Each `None` groups bands outside [`BANDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PutOutCount<'a> {
    pub(crate) admission: &'a str,
    /// Band of the evicted requests.
    pub(crate) band: Option<i32>,
    /// Band of the arrivals that evicted them.
    pub(crate) by: Option<i32>,
    pub(crate) count: u64,
}

/// Outcome for a held-band request. Under `enforce`, a later pass at the ticket's
/// turn still counts only as [`Self::Held`]. Further outcomes may be added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdmissionResult {
    /// Every pool had room, or a pool had no workers. In either mode the latter passes
    /// without taking a turn and is shed for lack of an endpoint.
    Passed,
    /// Every pool had workers but some pool had no room. `count-only` still placed the request.
    WouldHold,
    /// Under `enforce`: the request took a ticket.
    Held,
    /// Under `enforce`, the scheduler cap caused an `admission` refusal even if both caps were
    /// hit. Also counts requests that would have waited on a host that holds none.
    Full,
    /// Under `enforce`, the closed step shed the request under `admission-closed`.
    Closed,
    /// Under `enforce`, the band queue reached `size` while the admission had room, causing
    /// an `admission` refusal. No count is shown without queue entries.
    BandFull,
}

/// A held-band count from [`admission_counts`](crate::engine::InProcess::admission_counts).
/// End patterns with `..` to allow more fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AdmissionCount<'a> {
    /// The admission's name in its document.
    pub admission: &'a str,
    /// The band, where it is one of the contract's four: 200, 100, 0 or
    /// -100. `None` counts every other band the admission holds.
    pub band: Option<i32>,
    pub result: AdmissionResult,
    /// The requests judged so, since the admission's name first stood.
    pub count: u64,
}

/// Per-model [load limit use](crate::engine::InProcess::admission_load_limits).
/// End patterns with `..` to allow more fields.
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
    /// Aggregate use for metrics. Requests use individual worker loads. An encoder pool
    /// without a list containing a worker reads zero of zero and closes nothing.
    pub used: f64,
    /// What they can hold together: each one's capacity less the headroom.
    pub ceiling: f64,
    /// Counted workers. Stale reports or an absent encoder pool can yield zero.
    pub workers: u32,
    /// Those of them that state no running window under a load limit that reads it: each
    /// always has capacity, and is in neither `used` nor `ceiling`.
    pub without_window: u32,
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/admission/tests.rs"]
mod tests;
