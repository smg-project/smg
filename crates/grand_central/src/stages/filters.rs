//! The filters written for no one policy: each keeps a candidate row or
//! refuses it. None allocates per decision.

use std::{any::Any, sync::Arc};

use crate::{
    document::spec::Needs,
    engine::{
        framework::Filter,
        view::{Candidate, Constraints, LoadReportCutoff, LoadRow, Phase, RequestFacts},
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

    // Refuses by a row's health bits and its host's mask.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
        c.health.routable_ignoring_overload() && !cx.masks(c.position)
    }

    /// The host's mask is asked about once: a pass under no standing veto
    /// pays one test for it, and is then the pass over the rows' own bits.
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

/// The health filter over a row's own bits alone. A filter of its own, so
/// that the pass under no standing veto is the loop the trait gives a
/// filter: written out beside the masked pass, the same test compiled to
/// two instructions a row more past the first refused row.
#[derive(Debug)]
struct OwnBits;

impl Filter for OwnBits {
    fn name(&self) -> &'static str {
        "healthy"
    }

    // Refuses by a row's health bits.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        c.health.routable_ignoring_overload()
    }
}

/// The health filter's pass under a standing veto: a row's own bits, then
/// the host's mask. Out of line, so the pass under no veto stays the short
/// one.
#[inline(never)]
fn retain_masked(candidates: &[Candidate], cx: &Constraints<'_>, kept: &mut Vec<u32>) {
    kept.retain(|&i| candidates[i as usize].health.routable_ignoring_overload() && !cx.masks(i));
}

/// Not over the overload thresholds, unless the host lifted the veto.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct NotOverloaded;

impl Filter for NotOverloaded {
    fn name(&self) -> &'static str {
        "not-overloaded"
    }

    // Refuses by the overload bit of a row's health, unless its host lifts it.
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

/// The worker has room under its role limits and a slot in the host window.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct HasCapacity;

impl Filter for HasCapacity {
    fn name(&self) -> &'static str {
        "has-capacity"
    }

    // Refuses by a bit its host supplies.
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

/// The decode's running window has a room for the request: a free one, or
/// the room the request holds there already (a host-supplied bit). Soft:
/// with every candidate full the list stands and the dispatch waits at its
/// pick's gate, as today.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct HasRoom;

impl Filter for HasRoom {
    fn name(&self) -> &'static str {
        "has-room"
    }

    // Refuses by a bit its host supplies.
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
    /// The coefficient of the request's size: zero where the rule does not
    /// name it.
    request_tokens: f64,
    /// The coefficient of the request's output limit: zero where the rule
    /// does not name it.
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
    /// The request's size among the rule's fields. Every request states it.
    pub(crate) const REQUEST_TOKENS: &str = "request.prompt_tokens";
    /// The request's output limit among the rule's fields: the most tokens
    /// its answer may hold. A request that states none reads zero.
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

    /// Whether a row has room, by its report as `load` hands it and its
    /// sends as `sent` counts them: the requests and their tokens, stated
    /// or estimated ([`DispatchCreditPass::counts`]), or `None` where the
    /// rule reads no count. The sum runs in name order: the count in
    /// flight, the report's fields, the request's part as `asked`
    /// ([`Self::asked`]), the sends. `within` says whether that sum is
    /// within the row's bound: the rule's own test, or the signal form's
    /// behind its signals.
    ///
    /// [`DispatchCreditPass::counts`]: crate::tracking::dispatch_credit::DispatchCreditPass::counts
    #[inline(always)]
    fn fits_with<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        asked: f64,
        facts: &RequestFacts<'_>,
        row: &Candidate,
        load: Option<&LoadRow>,
        sent: impl FnOnce() -> Option<DispatchCounts>,
        within: impl FnOnce(f64) -> bool,
    ) -> bool {
        let mut used = 0.0;
        if self.in_flight {
            used += f64::from(facts.in_flight(row)) * self.terms.in_flight;
        }
        if self.loads {
            // A row with no report, or with one that lacks a named value,
            // has no room.
            let Some(sum) = load.and_then(|report| {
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

    /// One row's word, by the report `load` hands and the row's sends as
    /// the count holds them now. `within` closes the sum
    /// ([`Self::fits_with`]).
    #[inline(always)]
    fn keep_row<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        row: &Candidate,
        load: Option<&LoadRow>,
        within: impl FnOnce(f64) -> bool,
    ) -> bool {
        // One row's word reads the count as it stands, behind the rule's
        // flag, so the two numbers come back in registers. Mapped straight
        // into the `Option`, this closure hands the pair back through
        // memory: 12 instructions more for each row drawn.
        let sent = || {
            self.sent
                .as_ref()
                .map_or_else(DispatchCounts::default, |sent| sent.pass(facts).counts(row))
        };
        let asked = self.asked(facts);
        self.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
            asked,
            facts,
            row,
            load,
            || self.sent.is_some().then(sent),
            within,
        )
    }

    /// [`Filter::keep`] of one row, by the report `load` hands.
    fn keep_with(&self, facts: &RequestFacts<'_>, row: &Candidate, load: Option<&LoadRow>) -> bool {
        by_names!(self, keep_row(facts, row, load, |used| used <= self.bound))
    }

    /// One pass over the kept rows: the profile's sends are read through
    /// one load of its tally. `within` closes each row's sum
    /// ([`Self::fits_with`]). The pass is made once for a count to read
    /// and once for none, so a row tests neither.
    #[inline(always)]
    fn rows<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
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
                load,
                |row| Some(sends.counts(row)),
                within,
            ),
            None => self.rows_by::<RESIDENT, WAITING, KV_OR_RUNNING>(
                facts,
                candidates,
                kept,
                load,
                |_| None,
                within,
            ),
        }
    }

    /// [`Self::rows`] by the sends `sent` counts of each row, in one loop
    /// with the test in it: the request's part is worked once. The rows
    /// that fit are written over the list's front, in the list's order.
    #[inline(always)]
    fn rows_by<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        sent: impl Fn(&Candidate) -> Option<DispatchCounts>,
        within: impl Fn(&Candidate, f64) -> bool,
    ) {
        let asked = self.asked(facts);
        let mut held = 0;
        for at in 0..kept.len() {
            let i = kept[at];
            let row = &candidates[i as usize];
            let fits = self.fits_with::<RESIDENT, WAITING, KV_OR_RUNNING>(
                asked,
                facts,
                row,
                load(row),
                || sent(row),
                |used| within(row, used),
            );
            kept[held] = i;
            held += usize::from(fits);
        }
        kept.truncate(held);
    }

    /// [`Filter::retain`], by the report `load` hands of each row: the
    /// flags are settled once a pass.
    fn retain_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) {
        by_names!(
            self,
            rows(facts, candidates, kept, load, |_, used| used <= self.bound)
        );
    }
}

impl Filter for HasRoomRule {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    // Soft: it turns no request away, so a late report can only place a
    // request elsewhere.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn soft(&self) -> bool {
        true
    }

    // A report ends the sends before it, so the sends need the reports
    // though no term may read one. A rule that names the request's size
    // needs it counted, and so does one that prices the sends by their
    // tokens: a send of text alone is counted by its text's bytes. The
    // output limit asks nothing of a host: a request states it, or zero
    // for none.
    fn needs(&self) -> Needs {
        Needs {
            loads: self.loads || self.sent.is_some(),
            prompt_size: self.request_tokens != 0.0 || self.terms.sizes_sends(),
            ..Needs::default()
        }
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        self.keep_with(facts, c, c.load.as_ref())
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        self.retain_with(facts, candidates, kept, |row| row.load.as_ref());
    }
}

/// [`HasRoomRule`] under the view's report age limit: a report past the
/// limit reads as none, by the cutoff the scorers read under.
#[derive(Debug)]
struct HasRoomWithin {
    rule: HasRoomRule,
    max_age_ms: u64,
}

impl Filter for HasRoomWithin {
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
        self.rule.needs()
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        let cutoff = LoadReportCutoff::new(facts.now_micros, self.max_age_ms);
        self.rule.keep_with(facts, c, cutoff.load(c))
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        let cutoff = LoadReportCutoff::new(facts.now_micros, self.max_age_ms);
        self.rule
            .retain_with(facts, candidates, kept, |row| cutoff.load(row));
    }
}

/// The rule as a profile's filter: under the view's report age limit where
/// the document sets one and a term reads a report, and as it stands
/// otherwise. So a document with no limit runs no test of an age.
pub(crate) fn has_room_rule(rule: HasRoomRule, max_age_ms: Option<u64>) -> Box<dyn Filter> {
    match max_age_ms.filter(|_| rule.loads) {
        Some(max_age_ms) => Box::new(HasRoomWithin { rule, max_age_ms }),
        None => Box::new(rule),
    }
}

/// [`HasRoomRule`] where the document names a signal: in the rule's sum, as
/// its capacity, or both. A type of its own, chosen where the stage is
/// built, so a rule that names no signal runs the pass that reads none.
///
/// The signals close the sum, in name order. A row with no fresh value for
/// one of them has no room. Under a signal's capacity the bound is worked
/// a row: one less the headroom, times the row's capacity. A row whose
/// capacity has no fresh value has no room, and neither has one whose
/// capacity reads zero or less.
///
/// The view's report age limit reaches the report's fields, as it does in
/// [`HasRoomWithin`]. A signal's maximum age reaches that signal alone.
#[derive(Debug)]
pub(crate) struct HasRoomSignals {
    /// The rule's other terms. Under a signal's capacity its bound is one
    /// less the headroom: the bound of a capacity of one.
    rule: HasRoomRule,
    /// The signals the rule sums, in name order.
    signals: Box<[SignalTerm]>,
    /// The capacity's signal, where the rule names one.
    capacity: Option<SignalColumn>,
    /// The view's report age limit, where the document sets one and a term
    /// reads a report.
    max_age_ms: Option<u64>,
}

impl HasRoomSignals {
    pub(crate) fn new(
        rule: HasRoomRule,
        signals: Box<[SignalTerm]>,
        capacity: Option<SignalColumn>,
        max_age_ms: Option<u64>,
    ) -> Self {
        Self {
            max_age_ms: max_age_ms.filter(|_| rule.loads),
            rule,
            signals,
            capacity,
        }
    }

    /// Whether `used` is within the row's bound. `capacity` reads the
    /// row's capacity under the signal that holds it.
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

    /// [`Filter::keep`] of one row, by the report `load` hands: the rule's
    /// word on the row ([`HasRoomRule::keep_row`]), its sum closed by the
    /// signals. A drawn row reads each signal through
    /// [`SignalColumn::read`].
    fn keep_with(&self, facts: &RequestFacts<'_>, row: &Candidate, load: Option<&LoadRow>) -> bool {
        by_names!(
            self.rule,
            keep_row(facts, row, load, |mut used| {
                for (signal, coefficient) in &self.signals {
                    let Some(value) = signal.read(facts, row) else {
                        return false;
                    };
                    used += value * coefficient;
                }
                self.within(used, |capacity| capacity.read(facts, row))
            })
        )
    }

    /// [`Filter::retain`], by the report `load` hands of each row: the
    /// rule's pass over the kept rows ([`HasRoomRule::rows`]), each row's
    /// sum closed by the signals. The facts' cells and each signal's oldest
    /// instant still read are taken once a pass, and a row's cells once a
    /// row.
    fn retain_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &mut Vec<u32>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) {
        let sums = SignalSums::new(facts, &self.signals);
        let capacity_oldest = self
            .capacity
            .as_ref()
            .map_or(0, |capacity| capacity.oldest(facts));
        by_names!(
            self.rule,
            rows(facts, candidates, kept, load, |row, used| {
                let cells = sums.row(row);
                let (used, whole) = sums.add(used, cells);
                whole && self.within(used, |capacity| capacity.among(cells?, capacity_oldest))
            })
        );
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

    // The cells stand beside the rows of a profile whose stage says it
    // reads a signal. A signal alone asks for no load report.
    fn needs(&self) -> Needs {
        Needs {
            signal_cells: true,
            ..self.rule.needs()
        }
    }

    fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
        match self.max_age_ms {
            Some(max_age_ms) => {
                let cutoff = LoadReportCutoff::new(facts.now_micros, max_age_ms);
                self.keep_with(facts, c, cutoff.load(c))
            }
            None => self.keep_with(facts, c, c.load.as_ref()),
        }
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        match self.max_age_ms {
            Some(max_age_ms) => {
                let cutoff = LoadReportCutoff::new(facts.now_micros, max_age_ms);
                self.retain_with(facts, candidates, kept, |row| cutoff.load(row));
            }
            None => self.retain_with(facts, candidates, kept, |row| row.load.as_ref()),
        }
    }
}

/// Not tried by an earlier attempt and not excluded by the host. Soft: the
/// engines a retry already tried step aside while another remains.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct NotTried;

impl NotTried {
    /// Whether the request names no row tried and its host none excluded:
    /// the filter then keeps every row. The one test behind both
    /// shortcuts that read it: the filter's own pass and the fold's set
    /// ([`RowTests::asked`]).
    #[inline(always)]
    fn names_none(facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> bool {
        facts.tried.is_empty() && cx.excluded.is_empty()
    }
}

impl Filter for NotTried {
    fn name(&self) -> &'static str {
        "not-tried"
    }

    // Refuses by the request's own tried list and its host's exclusions.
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

/// The filters of this file as one test of a row: the set of them a
/// profile holds. The engine folds a profile made of these filters alone
/// into one at its build ([`RowTests::of`]), and a decision that draws first
/// asks it about each row drawn: one call a row, where the filters' own
/// `keep`s are a call a filter. A whole pass asks it about every row of
/// the single plan's pool, in one loop where the filters are a loop each,
/// and a pair's side about every row of its classes.
///
/// The set is the word a row is tested by. Each filter that reads a row's
/// own bits names the bytes of the row's word ([`row_word`]) it refuses a
/// row by, so the set asks all of them of a row in one compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowTests(u64);

impl RowTests {
    /// Not healthy, the breaker open, stalled or draining: a byte each.
    const HEALTHY: u64 = 0x0101_0101;
    const NOT_OVERLOADED: u64 = 1 << 32;
    const HAS_CAPACITY: u64 = 1 << 48;
    const HAS_ROOM: u64 = 1 << 56;
    /// A bit no row's word holds: this test reads the request's lists.
    const NOT_TRIED: u64 = 1 << 1;
    /// The bits of a row's word a row is kept by: a filter's other bits
    /// refuse.
    const KEPT_BY: u64 = 1 | Self::HAS_CAPACITY | Self::HAS_ROOM;
    /// The tests of the soft filters ([`Filter::soft`]): the room test and
    /// the test of the request's lists, the workers a retry tried and
    /// those its host excludes.
    const SOFT: u64 = Self::HAS_ROOM | Self::NOT_TRIED;

    /// `filters` as one set, where each is a filter of this file, known by
    /// its type. A host's own filter is no test the engine holds, one that
    /// wraps a filter of this file too: a profile with one folds into
    /// nothing, and is asked through each filter's `keep`.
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

    /// Like [`Self::of`], but ignores non-stock filters so session-hit selection still sees
    /// every stock filter (`healthy`, `not-overloaded`, `has-capacity`, `has-room`, `not-tried`)
    /// a profile combines with host or plugin filters.
    pub(crate) fn stock_of(filters: &[Box<dyn Filter>]) -> Self {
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
                0
            };
        }
        Self(tests)
    }

    /// The health filter alone, used when no binding resolves for a synthetic phase lookup.
    pub(crate) const fn healthy() -> Self {
        Self(Self::HEALTHY)
    }

    /// The empty set.
    pub(crate) const fn none() -> Self {
        Self(0)
    }

    /// The set with `other`'s tests added.
    pub(crate) const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The set less the tests of its soft filters: what a pass holds a
    /// row to where every soft filter of the set steps aside.
    pub(crate) const fn hard(self) -> Self {
        Self(self.0 & !Self::SOFT)
    }

    /// The set with the overload test removed (matches the all-vetoed overload lift).
    pub(crate) const fn without_overload(self) -> Self {
        Self(self.0 & !Self::NOT_OVERLOADED)
    }

    /// Whether the set holds the soft room filter (`has-room`).
    pub(crate) const fn tests_has_room(self) -> bool {
        self.0 & Self::HAS_ROOM != 0
    }

    /// The tests a placement pass that asks for one pick holds itself at a
    /// place of `phase`, so that the pick leaves them to the pass: the
    /// test of the workers a retry tried at every place, the prefill
    /// window's at a prefill place and the decode rooms' at a decode
    /// place. The two windows are bits a host supplies, and such a pass
    /// is the host: it narrows a side's candidates by them before it asks.
    /// At an encode place no pass narrows by the workers a retry tried,
    /// and none has to: a retry's list names the prefill and the decode it
    /// tried and never an encoder, so that test passes every candidate
    /// there.
    pub(crate) const fn held_by_a_pass(phase: Phase) -> Self {
        let side = match phase {
            Phase::Prefill => Self::HAS_CAPACITY,
            Phase::Decode => Self::HAS_ROOM,
            Phase::Single | Phase::Encode => 0,
        };
        Self(Self::NOT_TRIED | side)
    }

    /// Whether every test of the set is a test of a row's health bits or
    /// one of `held`.
    pub(crate) const fn health_or(self, held: Self) -> bool {
        self.0 & !(Self::HEALTHY | Self::NOT_OVERLOADED | held.0) == 0
    }

    /// Whether the set holds the test of the workers a retry tried. A
    /// profile that does not list that filter keeps those workers, so a
    /// pass that leaves them itself does not stand for its decision.
    pub(crate) const fn tests_tried(self) -> bool {
        self.0 & Self::NOT_TRIED != 0
    }

    /// The test of a row's health bits the set leaves out, by its filter's
    /// name. A caller that tests a worker as the worker tests itself for
    /// routing asks both, so it would add the one left out.
    pub(crate) fn health_test_left_out(self) -> Option<&'static str> {
        if self.0 & Self::HEALTHY == 0 {
            Some(Healthy.name())
        } else if self.0 & Self::NOT_OVERLOADED == 0 {
            Some(NotOverloaded.name())
        } else {
            None
        }
    }

    /// The set as one decision asks it: without the overload test where
    /// the host lifted that veto, and without the tried test where the
    /// request names no row tried and the host none excluded. A test left
    /// out keeps every row under these facts, so the set that is left
    /// keeps the rows the whole set keeps, at fewer tests a row.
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

    /// Whether a decision under `cx` asks the host's mask about a row
    /// beside [`RowTests::keeps`]: the health filter is in the set and a
    /// veto stands.
    pub(crate) fn masked(self, cx: &Constraints<'_>) -> bool {
        self.0 & Self::HEALTHY != 0 && !cx.stalled.is_empty()
    }

    /// Whether every filter of the set keeps the row, as each one's own
    /// `keep` answers. The four that read a row's own bits are asked in
    /// one compare of the row's word with the set, whatever the set holds.
    /// The health filter answers here for the row's own bits: the
    /// host's mask, its other half, is the caller's to ask where
    /// [`RowTests::masked`] says a veto stands.
    #[inline(always)]
    pub(crate) fn keeps(
        self,
        facts: &RequestFacts<'_>,
        c: &Candidate,
        cx: &Constraints<'_>,
    ) -> bool {
        // The overload test asks nothing where the host lifted that veto.
        let lifted = if cx.overload_lifted {
            Self::NOT_OVERLOADED
        } else {
            0
        };
        (row_word(c) ^ Self::KEPT_BY) & self.0 & !lifted == 0
            && (self.0 & Self::NOT_TRIED == 0 || NotTried.keep(facts, c, cx))
    }
}

/// The active profile's stock filters, used to predict which pinned row survives filtering
/// before the pass opens its candidate set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SessionHitFilters {
    tests: RowTests,
    room_before_tried: bool,
}

impl SessionHitFilters {
    /// Highest possible rank: passes every hard and soft stock filter, guaranteeing survival.
    pub(crate) const BEST_RANK: u8 = (2 << 2) | 3;

    /// Fallback matching only `healthy`, for synthetic lookups without a matching binding.
    pub(crate) const fn healthy_only() -> Self {
        Self {
            tests: RowTests::healthy(),
            room_before_tried: false,
        }
    }

    /// Extracts stock filter bits and soft-filter order from a profile's filter list.
    pub(crate) fn of_profile(filters: &[Box<dyn Filter>], folded: Option<RowTests>) -> Self {
        let tests = folded.unwrap_or_else(|| RowTests::stock_of(filters));
        let room_before_tried = if tests.tests_has_room() && tests.tests_tried() {
            let mut seen_room = false;
            for filter in filters {
                let any: &dyn Any = filter.as_ref();
                if any.is::<HasRoom>() {
                    seen_room = true;
                    break;
                }
                if any.is::<NotTried>() {
                    break;
                }
            }
            seen_room
        } else {
            false
        };
        Self {
            tests,
            room_before_tried,
        }
    }

    /// Ranks how strongly `row` at `place` survives the profile's stock filters (higher wins).
    /// Hard tiers distinguish full pass (2), overload-lifted pass (1), and liveness fallback (0).
    /// Soft tiers follow the profile's soft filter order so a soft filter that keeps an earlier
    /// pin drops pins that fail it, while falling back softly when no pin passes.
    pub(crate) fn rank(
        self,
        facts: &RequestFacts<'_>,
        row: &Candidate,
        place: u32,
        cx: &Constraints<'_>,
    ) -> u8 {
        let hard = self.tests.hard();
        let masked = hard.masked(cx) && cx.masks(place);
        let hard_tier = if !masked && hard.keeps(facts, row, cx) {
            2
        } else if !masked && hard.without_overload().keeps(facts, row, cx) {
            1
        } else {
            0
        };
        let room = !self.tests.tests_has_room() || row.has_room;
        let tried = !self.tests.tests_tried()
            || (!facts.tried.contains(&row.id) && !cx.excluded.contains(&row.id));
        let (first_soft, second_soft) = if self.room_before_tried {
            (room, tried)
        } else {
            (tried, room)
        };
        let soft_tier = (u8::from(first_soft) << 1) | u8::from(second_soft);
        (hard_tier << 2) | soft_tier
    }
}

/// The bits of a row that four filters of this file read, as one word: a
/// byte a bit, in the row's own order. The byte between them that none of
/// the four reads is read with them: the eight are one load.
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
