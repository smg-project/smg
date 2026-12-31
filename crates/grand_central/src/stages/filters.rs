use std::{any::Any, hash::Hasher, sync::Arc};

use crate::{
    document::spec::{Needs, LOAD_LIMIT_MAX, LOAD_LIMIT_MIN, MAX_ADMISSION_LOAD_LIMITS},
    engine::{
        framework::{retain_healthy_rows, Filter},
        id_set::IdSets,
        masks::AscendingMask,
        view::{Candidate, Constraints, Phase, RequestFacts},
    },
    load::signals::{SignalColumn, SignalSums, SignalTerm},
    stages::cost_terms::{Coefficients, CostTerm},
    tracking::{dispatch_credit::DispatchCredit, rank_credit::DispatchCounts},
};

/// Ready, breaker closed, not stalled, not draining.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct Healthy;

impl Filter for Healthy {
    fn name(&self) -> &'static str {
        "healthy"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        c.health.routable_ignoring_overload() && !cx.masks(c.position)
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        if !cx.stalled.is_empty() {
            return retain_masked(candidates, cx, kept);
        }
        OwnBits.retain(facts, candidates, cx, kept);
    }
}

/// A filter of its own so the pass under no standing veto is the trait's loop; written beside the
/// masked pass it compiled to more instructions a row.
#[derive(Debug)]
struct OwnBits;

impl Filter for OwnBits {
    fn name(&self) -> &'static str {
        "healthy"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        c.health.routable_ignoring_overload()
    }
}

/// Out of line, so the pass under no veto stays the short one.
#[inline(never)]
fn retain_masked(candidates: &[Candidate], cx: &Constraints<'_>, kept: &mut Vec<u32>) {
    let mut mask = AscendingMask::new(cx.stalled);
    let mut prev = 0u32;
    let mut ascending = true;
    kept.retain(|&i| {
        if ascending && i < prev {
            ascending = false;
        }
        prev = i;
        let masked = if ascending {
            mask.contains(i)
        } else {
            cx.masks(i)
        };
        !masked && candidates[i as usize].health.routable_ignoring_overload()
    });
}

/// Not over the overload thresholds, unless the host lifted the veto.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct NotOverloaded;

impl Filter for NotOverloaded {
    fn name(&self) -> &'static str {
        "not-overloaded"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        cx.overload_lifted || !c.health.overloaded
    }
}

/// The worker has room under its role limits and a slot in the host window, and passes
/// [`NotOverloaded`].
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct HasCapacity;

impl Filter for HasCapacity {
    fn name(&self) -> &'static str {
        "has-capacity"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        c.has_capacity && NotOverloaded.keep(facts, c, cx)
    }
}

/// The decode's running window has a room for the request: a free one, or the room the request
/// holds there already (a host-supplied bit).
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct HasRoom;

impl Filter for HasRoom {
    fn name(&self) -> &'static str {
        "has-room"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        c.has_room
    }

    fn soft(&self) -> bool {
        true
    }
}

/// Asks `$rule.$method` with the three flags of a report's sum
/// ([`Coefficients::add_report`]) settled from the names the rule reads. A
/// flag left on for a name it does not read would drop a row for a value
/// nobody named. A stage that wraps the rule asks its rule the same way.
macro_rules! by_names {
    ($rule:expr, $method:ident($($arg:expr),*)) => {
        match ($rule.resident, $rule.waiting, $rule.kv_or_running) {
            (false, false, false) => $rule.$method::<false, false, false>($($arg),*),
            (false, false, true) => $rule.$method::<false, false, true>($($arg),*),
            (false, true, false) => $rule.$method::<false, true, false>($($arg),*),
            (false, true, true) => $rule.$method::<false, true, true>($($arg),*),
            (true, false, false) => $rule.$method::<true, false, false>($($arg),*),
            (true, false, true) => $rule.$method::<true, false, true>($($arg),*),
            (true, true, false) => $rule.$method::<true, true, false>($($arg),*),
            (true, true, true) => $rule.$method::<true, true, true>($($arg),*),
        }
    };
}

/// `has-room` by a rule the document writes: a row has room where what it
/// holds is at most its capacity less the headroom. What a row holds is the
/// sum of the rule's named fields times their coefficients, in name order.
/// A row that lacks a named value has no room. Soft and row-wise, as the
/// host's bit is: where no row has room the list stands.
#[derive(Debug)]
pub(crate) struct HasRoomRule {
    terms: Coefficients,
    request_tokens: f64,
    output_tokens: f64,
    /// The capacity less the headroom.
    bound: f64,
    /// Whether a term reads the row's count in flight.
    in_flight: bool,
    /// Whether a term reads the row's report.
    loads: bool,
    // The optional values of a report, each tested where the rule names it.
    resident: bool,
    waiting: bool,
    kv_or_running: bool,
    /// The profile's count of sends, where a term reads it.
    sent: Option<Arc<DispatchCredit>>,
}

impl HasRoomRule {
    pub(crate) const NAME: &str = "has-room";
    pub(crate) const REQUEST_TOKENS: &str = "request.prompt_tokens";
    /// A request that states no output limit reads zero.
    pub(crate) const OUTPUT_TOKENS: &str = "request.max_output_tokens";

    pub(crate) fn new(
        terms: &[(CostTerm, f64)],
        request_tokens: f64,
        output_tokens: f64,
        capacity: f64,
        headroom: f64,
        sent: Option<Arc<DispatchCredit>>,
    ) -> Self {
        let coefficients = Coefficients::of(terms);
        Self {
            request_tokens,
            output_tokens,
            bound: (1.0 - headroom) * capacity,
            in_flight: coefficients.in_flight != 0.0,
            loads: terms.iter().any(|&(term, _)| term.reads_load()),
            resident: coefficients.resident_tokens != 0.0,
            waiting: coefficients.waiting_uncached_tokens != 0.0,
            kv_or_running: coefficients.names_kv_or_running(),
            terms: coefficients,
            sent,
        }
    }

    /// The request's part of what a row holds, in name order: its output
    /// limit times the rule's coefficient for it, then its size times the
    /// size's. Under a coefficient above zero the limit's product reserves
    /// room for the answer ahead of its first token. A request that states
    /// no limit reserves nothing, and under a rule that names no limit the
    /// product is zero: the sum equals the size's product, so such a rule
    /// keeps the rows it kept. Every row of a pass is handed the same, so a
    /// pass works it once.
    #[inline(always)]
    fn asked(&self, facts: &RequestFacts<'_>) -> f64 {
        f64::from(facts.max_output_tokens) * self.output_tokens
            + f64::from(facts.prompt_size()) * self.request_tokens
    }

    /// Whether a row has room, by its report and its sends as `sent`
    /// counts them: the requests and their tokens, stated or estimated
    /// ([`DispatchCreditPass::counts`]), or `None` where the rule reads
    /// no count. The sum runs in name order: the count in flight, the
    /// report's fields, the request's part as `asked` ([`Self::asked`]),
    /// the sends. `within` says whether that sum is within the row's
    /// bound: the rule's own test, or the signal form's behind its
    /// signals.
    ///
    /// [`DispatchCreditPass::counts`]: crate::tracking::dispatch_credit::DispatchCreditPass::counts
    #[inline(always)]
    fn fits_with<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        asked: f64,
        facts: &RequestFacts<'_>,
        row: &Candidate,
        sent: impl FnOnce() -> Option<DispatchCounts>,
        within: impl FnOnce(f64) -> bool,
    ) -> bool {
        let mut used = 0.0;
        if self.in_flight {
            used += f64::from(facts.in_flight(row)) * self.terms.in_flight;
        }
        if self.loads {
            let Some(sum) = row.load.as_ref().and_then(|report| {
                self.terms
                    .add_report::<RESIDENT, WAITING, KV_OR_RUNNING>(used, report, true)
            }) else {
                return false;
            };
            used = sum;
        }
        used += asked;
        if let Some(sent) = sent() {
            self.terms.add_sent(&mut used, sent);
        }
        within(used)
    }

    /// [`Self::fits_with`], where a token that both an estimate of the row's only rank and the sends
    /// hold is priced once. That only lowers the sum, so a row that fits is not asked again.
    #[inline(always)]
    fn fits<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        asked: f64,
        facts: &RequestFacts<'_>,
        row: &Candidate,
        sent: impl FnOnce() -> Option<DispatchCounts>,
        within: impl Fn(f64) -> bool,
    ) -> bool {
        let fits =
            self.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(asked, facts, row, sent, &within);
        #[cfg(feature = "in-process")]
        if let (false, true, Some(sent)) = (fits, WAITING, &self.sent) {
            if (row.load.as_ref()).is_some_and(|load| load.lone_estimate_lead_ms != 0) {
                return self.fits_once::<RESIDENT, KV_OR_RUNNING>(asked, facts, *row, sent, within);
            }
        }
        fits
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn fits_once<const RESIDENT: bool, const KV_OR_RUNNING: bool>(
        &self,
        asked: f64,
        facts: &RequestFacts<'_>,
        mut row: Candidate,
        sent: &DispatchCredit,
        within: impl FnOnce(f64) -> bool,
    ) -> bool {
        let sent = sent.pass(facts).reconciled(&mut row, &self.terms);
        self.fits_with::<RESIDENT, true, KV_OR_RUNNING>(asked, facts, &row, || Some(sent), within)
    }

    /// One row's word, by its report and sends as the count holds them now.
    /// `within` closes the sum ([`Self::fits_with`]).
    #[inline(always)]
    fn keep_row<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        row: &Candidate,
        within: impl Fn(f64) -> bool,
    ) -> bool {
        // Mapped straight into the `Option`, this closure hands the pair back through memory,
        // costing instructions for each row drawn.
        let sent = || {
            self.sent
                .as_ref()
                .map_or_else(DispatchCounts::default, |sent| sent.pass(facts).counts(row))
        };
        let asked = self.asked(facts);
        self.fits::<RESIDENT, WAITING, KV_OR_RUNNING>(
            asked,
            facts,
            row,
            || self.sent.is_some().then(sent),
            within,
        )
    }

    #[inline(always)]
    fn rows<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        within: impl Fn(&Candidate, f64) -> bool,
    ) {
        // A count that holds no row's entry adds nothing to any sum, each
        // coefficient being finite: the pass reads no count then.
        let sends = self
            .sent
            .as_ref()
            .map(|sent| sent.pass(facts))
            .filter(|sends| sends.holds_any());
        match &sends {
            Some(sends) => self.rows_by::<RESIDENT, WAITING, KV_OR_RUNNING>(
                facts,
                candidates,
                kept,
                |row| Some(sends.counts(row)),
                within,
            ),
            None => self.rows_by::<RESIDENT, WAITING, KV_OR_RUNNING>(
                facts,
                candidates,
                kept,
                |_| None,
                within,
            ),
        }
    }

    #[inline(always)]
    fn rows_by<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        sent: impl Fn(&Candidate) -> Option<DispatchCounts>,
        within: impl Fn(&Candidate, f64) -> bool,
    ) {
        let asked = self.asked(facts);
        let mut held = 0;
        for at in 0..kept.len() {
            let i = kept[at];
            let row = &candidates[i as usize];
            let fits = self.fits::<RESIDENT, WAITING, KV_OR_RUNNING>(
                asked,
                facts,
                row,
                || sent(row),
                |used| within(row, used),
            );
            kept[held] = i;
            held += usize::from(fits);
        }
        kept.truncate(held);
    }

    #[inline(always)]
    fn rows_healthy<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        bufs: (&mut Vec<u32>, &mut Vec<u32>),
        within: impl Fn(&Candidate, f64) -> bool,
    ) -> bool {
        let asked = self.asked(facts);
        retain_healthy_rows(
            bufs.0,
            Some(bufs.1),
            candidates,
            cx,
            || {
                self.sent
                    .as_ref()
                    .map(|sent| sent.pass(facts))
                    .filter(|sends| sends.holds_any())
            },
            |sends, row| {
                self.fits::<RESIDENT, WAITING, KV_OR_RUNNING>(
                    asked,
                    facts,
                    row,
                    || sends.as_ref().map(|s| s.counts(row)),
                    |used| within(row, used),
                )
            },
        )
    }
}

impl Filter for HasRoomRule {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn soft(&self) -> bool {
        true
    }

    // A report ends the sends before it, so the sends need the reports though no term may read one.
    fn needs(&self) -> Needs {
        Needs {
            loads: self.loads || self.sent.is_some(),
            prompt_size: self.request_tokens != 0.0 || self.terms.sizes_sends(),
            ..Needs::default()
        }
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        by_names!(self, keep_row(facts, c, |used| used <= self.bound))
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        by_names!(
            self,
            rows(facts, candidates, kept, |_, used| used <= self.bound)
        );
    }
}

#[derive(Debug)]
pub(crate) struct HasRoomSignals {
    rule: HasRoomRule,
    signals: Box<[SignalTerm]>,
    capacity: Option<SignalColumn>,
}

impl HasRoomSignals {
    pub(crate) fn new(
        rule: HasRoomRule,
        signals: Box<[SignalTerm]>,
        capacity: Option<SignalColumn>,
    ) -> Self {
        Self {
            rule,
            signals,
            capacity,
        }
    }

    #[inline(always)]
    fn within(&self, used: f64, capacity: impl FnOnce(&SignalColumn) -> Option<f64>) -> bool {
        match &self.capacity {
            // A capacity of zero or less holds nothing, by a test of its
            // own: a plain compare would pass a row that holds nothing.
            Some(signal) => capacity(signal)
                .is_some_and(|capacity| capacity > 0.0 && used <= self.rule.bound * capacity),
            None => used <= self.rule.bound,
        }
    }
}

impl Filter for HasRoomSignals {
    fn name(&self) -> &'static str {
        self.rule.name()
    }

    fn refuses_by_reports(&self) -> bool {
        self.rule.refuses_by_reports()
    }

    fn row_wise(&self) -> bool {
        self.rule.row_wise()
    }

    fn soft(&self) -> bool {
        self.rule.soft()
    }

    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..self.rule.needs()
        }
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        by_names!(
            self.rule,
            keep_row(facts, c, |mut used| {
                for (signal, coefficient) in &self.signals {
                    let Some(value) = signal.read(facts, c) else {
                        return false;
                    };
                    used += value * coefficient;
                }
                self.within(used, |capacity| capacity.read(facts, c))
            })
        )
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        let sums = SignalSums::new(facts, &self.signals);
        let capacity_oldest = self
            .capacity
            .as_ref()
            .map_or(0, |capacity| capacity.oldest(facts));
        by_names!(
            self.rule,
            rows(facts, candidates, kept, |row, used| {
                let cells = sums.row(row);
                let (used, whole) = sums.add(used, cells);
                whole && self.within(used, |capacity| capacity.among(cells?, capacity_oldest))
            })
        );
    }
}

pub(crate) fn retain_has_room_with_healthy(
    filter: &dyn Filter,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    bufs: (&mut Vec<u32>, &mut Vec<u32>),
) -> Option<bool> {
    let any = filter as &dyn Any;
    let (rule, sig) = if let Some(r) = any.downcast_ref::<HasRoomRule>() {
        (r, None)
    } else {
        let s = any.downcast_ref::<HasRoomSignals>()?;
        (&s.rule, Some(s))
    };
    let sums = sig.map(|s| SignalSums::new(facts, &s.signals));
    let oldest = sig
        .and_then(|s| s.capacity.as_ref())
        .map_or(0, |c| c.oldest(facts));
    let within = |row: &Candidate, used: f64| match (sig, &sums) {
        (Some(s), Some(sums)) => {
            let cells = sums.row(row);
            let (used, whole) = sums.add(used, cells);
            whole && s.within(used, |c| c.among(cells?, oldest))
        }
        _ => used <= rule.bound,
    };
    Some(by_names!(
        rule,
        rows_healthy(facts, candidates, cx, bufs, within)
    ))
}

const UNDER_SLACK: f64 = 1.0 - 4096.0 * f64::EPSILON;

pub(crate) fn percent_of(value: f64, percent: u8) -> f64 {
    match percent {
        100 => value,
        p => value * f64::from(p) / 100.0,
    }
}

#[derive(Debug)]
pub(crate) enum CapacityTarget {
    Fixed(f64),
    Signal { column: SignalColumn, rest: u8 },
    RunningWindow { rest: u8 },
}

#[derive(Debug)]
pub(crate) struct CapacityRule {
    pub(crate) terms: Coefficients,
    pub(crate) request_tokens: f64,
    pub(crate) output_tokens: f64,
    pub(crate) signals: Box<[SignalTerm]>,
    pub(crate) target: CapacityTarget,
    pub(crate) loads: bool,
}

impl CapacityRule {
    fn reads_signals(&self) -> bool {
        !self.signals.is_empty() || matches!(self.target, CapacityTarget::Signal { .. })
    }

    #[inline(always)]
    fn asked(&self, facts: &RequestFacts<'_>) -> f64 {
        f64::from(facts.max_output_tokens) * self.output_tokens
            + f64::from(facts.prompt_size()) * self.request_tokens
    }

    #[inline(always)]
    fn fits(&self, asked: f64, facts: &RequestFacts<'_>, row: &Candidate) -> Option<bool> {
        let mut used = f64::from(facts.in_flight(row)) * self.terms.in_flight + asked;
        if let Some(report) = row.load.as_ref().filter(|_| self.loads) {
            used += self.terms.report_sum(report)?;
        }
        let cells = facts.signal_cells.filter(|_| self.reads_signals());
        let cells = cells.and_then(|c| c.row(row.position));
        let has_sig = row.load.is_some() || cells.is_some_and(|c| c.iter().any(|x| !x.is_none()));
        if !self.signals.is_empty() && has_sig {
            let cells = cells?;
            for (sig, coeff) in &self.signals {
                used += sig.among(cells, sig.oldest(facts))?.max(0.0) * coeff;
            }
        }
        let bound = match &self.target {
            CapacityTarget::Fixed(b) => *b,
            CapacityTarget::Signal { .. } if !has_sig => return Some(true),
            CapacityTarget::Signal { column, rest } => {
                let c = column.among(cells?, column.oldest(facts))?;
                (c > 0.0).then(|| percent_of(c.clamp(LOAD_LIMIT_MIN, LOAD_LIMIT_MAX), *rest))?
            }
            CapacityTarget::RunningWindow { rest } => {
                let w = row.load.as_ref().map(|r| r.max_running).filter(|&w| w > 0);
                match w.unwrap_or(row.running_window) {
                    0 => return Some(true),
                    w => percent_of(f64::from(w), *rest),
                }
            }
        };
        Some(used < bound * UNDER_SLACK)
    }
}

#[derive(Debug)]
pub(crate) struct HasCapacityLimits(pub(crate) Box<[CapacityRule]>);

#[cfg(feature = "in-process")]
pub(crate) fn reads_running_window(filter: &dyn Filter) -> bool {
    let limits = (filter as &dyn Any).downcast_ref::<HasCapacityLimits>();
    let window = |r: &CapacityRule| matches!(r.target, CapacityTarget::RunningWindow { .. });
    limits.is_some_and(|limits| limits.0.iter().any(window))
}

/// Whether every filter in `filters` is a built-in stage whose request-dependent behavior is
/// represented by `hard_retry_turn_key` (excluding plugin or custom filters whose per-request
/// survivor masks cannot be captured before filtering).
pub(crate) fn filters_represented_by_retry_key(filters: &[Box<dyn Filter>]) -> bool {
    filters.iter().all(|filter| {
        let any = filter.as_ref() as &dyn Any;
        any.is::<Healthy>()
            || any.is::<OwnBits>()
            || any.is::<NotOverloaded>()
            || any.is::<HasCapacity>()
            || any.is::<HasRoom>()
            || any.is::<HasRoomRule>()
            || any.is::<HasRoomSignals>()
            || any.is::<HasCapacityLimits>()
            || any.is::<NotTried>()
    })
}

/// Hashes request-dependent capacity/room asks for unfolded profiles so hard-excluded
/// `RoundRobin` retries with different per-request survivor sets do not share one cursor.
#[cold]
#[inline(never)]
pub(crate) fn hash_request_filter_asks<H: Hasher>(
    filters: &[Box<dyn Filter>],
    facts: &RequestFacts<'_>,
    overload_lifted: bool,
    hasher: &mut H,
) {
    let write_asked = |value: f64, h: &mut H| {
        let normalized = if value == 0.0 { 0.0_f64 } else { value };
        h.write_u64(normalized.to_bits());
    };
    for (idx, filter) in filters.iter().enumerate() {
        let any = filter.as_ref() as &dyn Any;
        if let Some(limits) = any.downcast_ref::<HasCapacityLimits>() {
            if !overload_lifted {
                for (rule_idx, rule) in limits.0.iter().enumerate() {
                    if rule.output_tokens != 0.0 || rule.request_tokens != 0.0 {
                        hasher.write_usize(idx);
                        hasher.write_usize(rule_idx);
                        write_asked(rule.asked(facts), hasher);
                    }
                }
            }
        } else if let Some(rule) = any
            .downcast_ref::<HasRoomRule>()
            .or_else(|| any.downcast_ref::<HasRoomSignals>().map(|s| &s.rule))
        {
            if rule.output_tokens != 0.0 || rule.request_tokens != 0.0 {
                hasher.write_usize(idx);
                write_asked(rule.asked(facts), hasher);
            }
        }
    }
}

impl Filter for HasCapacityLimits {
    fn name(&self) -> &'static str {
        HasCapacity.name()
    }
    fn refuses_by_reports(&self) -> bool {
        self.0.iter().any(|r| r.terms.in_flight != 0.0)
    }
    fn row_wise(&self) -> bool {
        true
    }
    fn needs(&self) -> Needs {
        let mut n = Needs::default();
        for r in &self.0 {
            n.loads |= r.loads || matches!(r.target, CapacityTarget::RunningWindow { .. });
            n.prompt_size |= r.request_tokens != 0.0;
            n.signal_cells |= r.reads_signals();
        }
        n
    }
    fn keep(&self, f: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        cx.overload_lifted
            || self
                .0
                .iter()
                .all(|r| r.fits(r.asked(f), f, c) == Some(true))
    }
    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        rows: &[Candidate],
        cx: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        if cx.overload_lifted {
            return;
        }
        let mut asked = [0.0; MAX_ADMISSION_LOAD_LIMITS];
        for (slot, r) in asked.iter_mut().zip(&self.0) {
            *slot = r.asked(facts);
        }
        kept.retain(|&i| {
            self.0.iter().enumerate().all(|(k, r)| {
                let a = asked.get(k).copied().unwrap_or_else(|| r.asked(facts));
                r.fits(a, facts, &rows[i as usize]) == Some(true)
            })
        });
    }
}

/// Not tried by an earlier attempt and not excluded by the host.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct NotTried;

impl NotTried {
    #[inline(always)]
    fn names_none(facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> bool {
        facts.tried.is_empty() && cx.excluded.is_empty()
    }
}

impl Filter for NotTried {
    fn name(&self) -> &'static str {
        "not-tried"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        !facts.tried.contains(&c.id) && !cx.excluded.contains(&c.id)
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        if Self::names_none(facts, cx) {
            return;
        }
        kept.retain(|&i| self.keep(facts, &candidates[i as usize], cx));
    }

    fn soft(&self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowTests(u64);

impl RowTests {
    const HEALTHY: u64 = 0x0101_0101;
    const NOT_OVERLOADED: u64 = 1 << 32;
    const HAS_CAPACITY: u64 = 1 << 48;
    const HAS_ROOM: u64 = 1 << 56;
    /// A bit no row's word holds: this test reads the request's lists.
    const NOT_TRIED: u64 = 1 << 1;
    const KEPT_BY: u64 = 1 | Self::HAS_CAPACITY | Self::HAS_ROOM;
    const SOFT: u64 = Self::HAS_ROOM | Self::NOT_TRIED;

    pub(crate) fn of(filters: &[Box<dyn Filter>]) -> Option<Self> {
        let mut tests = 0;
        for filter in filters {
            let filter: &dyn Any = filter.as_ref();
            tests |= if filter.is::<Healthy>() {
                Self::HEALTHY
            } else if filter.is::<NotOverloaded>() {
                Self::NOT_OVERLOADED
            } else if filter.is::<HasCapacity>() {
                Self::HAS_CAPACITY | Self::NOT_OVERLOADED
            } else if filter.is::<HasRoom>() {
                Self::HAS_ROOM
            } else if filter.is::<NotTried>() {
                Self::NOT_TRIED
            } else {
                return None;
            };
        }
        Some(Self(tests))
    }

    pub(crate) const fn none() -> Self {
        Self(0)
    }

    pub(crate) const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn has_healthy(self) -> bool {
        self.0 & Self::HEALTHY != 0
    }

    pub(crate) const fn with_healthy(self) -> Self {
        Self(self.0 | Self::HEALTHY)
    }

    pub(crate) const fn hard(self) -> Self {
        Self(self.0 & !Self::SOFT)
    }

    /// The tried test is left to the pass at an encode place too, though none narrows by it there:
    /// a retry's list never names an encoder, so that test passes every row there.
    pub(crate) const fn held_by_a_pass(phase: Phase) -> Self {
        let side = match phase {
            Phase::Prefill => Self::HAS_CAPACITY,
            Phase::Decode => Self::HAS_ROOM,
            Phase::Single | Phase::Encode => 0,
        };
        Self(Self::NOT_TRIED | side)
    }

    pub(crate) const fn health_or(self, held: Self) -> bool {
        self.0 & !(Self::HEALTHY | Self::NOT_OVERLOADED | held.0) == 0
    }

    pub(crate) const fn tests_tried(self) -> bool {
        self.0 & Self::NOT_TRIED != 0
    }

    pub(crate) const fn without_tried(self) -> Self {
        Self(self.0 & !Self::NOT_TRIED)
    }

    #[inline(always)]
    pub(crate) const fn for_tried(self, tried: Option<IdSets<'_>>) -> Self {
        if tried.is_some() {
            self.without_tried()
        } else {
            self
        }
    }

    #[inline(always)]
    pub(crate) fn keeps_with(
        self,
        facts: &RequestFacts<'_>,
        c: &Candidate,
        cx: &Constraints<'_>,
        tried: Option<IdSets<'_>>,
    ) -> bool {
        self.keeps(facts, c, cx) && tried.is_none_or(|ids| !ids.contains(c.id))
    }

    pub(crate) fn health_test_left_out(self) -> Option<&'static str> {
        if self.0 & Self::HEALTHY == 0 {
            Some(Healthy.name())
        } else if self.0 & Self::NOT_OVERLOADED == 0 {
            Some(NotOverloaded.name())
        } else {
            None
        }
    }

    pub(crate) fn asked(self, facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> Self {
        let mut tests = self.0;
        if cx.overload_lifted {
            tests &= !Self::NOT_OVERLOADED;
        }
        if NotTried::names_none(facts, cx) {
            tests &= !Self::NOT_TRIED;
        }
        Self(tests)
    }

    pub(crate) fn masked(self, cx: &Constraints<'_>) -> bool {
        self.0 & Self::HEALTHY != 0 && !cx.stalled.is_empty()
    }

    /// Whether the row's own bits pass every test in this set. The caller must have
    /// folded `cx.overload_lifted` and ruled out `NotTried` via [`Self::asked`].
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn keeps_row(self, c: &Candidate) -> bool {
        debug_assert!(!self.tests_tried(), "asked set still holds NotTried");
        (row_word(c) ^ Self::KEPT_BY) & self.0 == 0
    }

    /// The health filter answers here for the row's own bits; the host's mask is the caller's to
    /// ask where [`RowTests::masked`] says a veto stands.
    #[inline(always)]
    pub(crate) fn keeps(
        self,
        facts: &RequestFacts<'_>,
        c: &Candidate,
        cx: &Constraints<'_>,
    ) -> bool {
        let lifted = if cx.overload_lifted {
            Self::NOT_OVERLOADED
        } else {
            0
        };
        (row_word(c) ^ Self::KEPT_BY) & self.0 & !lifted == 0
            && (self.0 & Self::NOT_TRIED == 0 || NotTried.keep(facts, c, cx))
    }
}

/// A byte a bit, in the row's own field order, so the eight bytes are one load.
#[inline(always)]
fn row_word(c: &Candidate) -> u64 {
    u64::from(c.health.healthy)
        | u64::from(c.health.breaker_open) << 8
        | u64::from(c.health.stalled) << 16
        | u64::from(c.health.draining) << 24
        | u64::from(c.health.overloaded) << 32
        | u64::from(c.session_hit) << 40
        | u64::from(c.has_capacity) << 48
        | u64::from(c.has_room) << 56
}

#[cfg(test)]
#[path = "../../tests/unit/stages/filters/tests.rs"]
pub(crate) mod tests;
