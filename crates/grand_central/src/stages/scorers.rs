use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc,
    },
};

use arc_swap::ArcSwap;
use rustc_hash::FxHashMap;

use crate::{
    document::spec::{CostMargin, Needs, Unreported},
    engine::{
        decision::Target,
        framework::{active_session_pins, ScoreFront, Scorer, TieBand},
        sticky_sessions::SessionPins,
        view::{Candidate, LoadRow, RequestFacts, WorkerId},
    },
    load::signals::{SignalSums, SignalTerm},
    stages::{
        cost_terms::{Coefficients, CostTerm},
        lifecycle::Lifecycle,
    },
    tracking::{
        dispatch_credit::DispatchCredit,
        lease::{EventKind, EventSet, Lease, Membership, Outcome, Side, TransportClass},
        rank_credit::{Credits, DispatchCounts, HeldCredit, RankCredit, RankRows, SendSize},
    },
};

/// Waits within this many seconds of the least tie. A wait is an `f32`, so past about 16 s it holds
/// no microsecond of its own: waits that round together tie whatever the band.
pub(crate) const TIE_EPSILON_SECS: f32 = 1e-6;

pub(crate) trait ReadsLoad: Scorer {
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand;

    fn score_front_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        (
            self.score_with(facts, candidates, asked, out, load),
            ScoreFront::Unsaid,
        )
    }
}

const FEW_COSTS: usize = 16;

pub(crate) fn normalize_costs(out: &mut [f32]) -> f32 {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    if out.len() <= FEW_COSTS {
        // A few rows, compared one by one: a NaN cost moves neither end, as in the fold below.
        for &c in out.iter() {
            if c < lo {
                lo = c;
            }
            if c > hi {
                hi = c;
            }
        }
    } else {
        for &c in out.iter() {
            lo = lo.min(c);
            hi = hi.max(c);
        }
    }
    let span = hi - lo;
    let spread = span > 0.0 && span.is_finite();
    for o in out.iter_mut() {
        *o = if spread { 1.0 - (*o - lo) / span } else { 1.0 };
    }
    if spread {
        span
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn band_of(span: f32) -> TieBand {
    if span > 0.0 {
        TieBand((TIE_EPSILON_SECS / span).min(1.0))
    } else {
        TieBand::NORMALIZED
    }
}

/// Fewest requests in flight on the host.
#[derive(Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct LeastRequests;

impl Lifecycle for LeastRequests {}

impl Scorer for LeastRequests {
    fn name(&self) -> &'static str {
        "least-requests"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        false
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (slot, &i) in out.iter_mut().zip(kept) {
            *slot = facts.in_flight(&candidates[i as usize]) as f32;
        }
        normalize_costs(out);
        TieBand::NORMALIZED
    }
}

fn score_session_affinity(
    pins: SessionPins,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
) -> TieBand {
    let [preferred, failover] = pins;
    if preferred == WorkerId(0) && failover == WorkerId(0) {
        for (o, &i) in out.iter_mut().zip(kept) {
            *o = f32::from(u8::from(candidates[i as usize].session_hit));
        }
        return TieBand::NORMALIZED;
    }
    let (mut hit_preferred, mut failover_at, mut failover_multi) = (false, usize::MAX, false);
    for (at, (o, &i)) in out.iter_mut().zip(kept).enumerate() {
        let row = &candidates[i as usize];
        let is_preferred = preferred != WorkerId(0) && row.id == preferred;
        if row.session_hit || is_preferred {
            *o = 1.0;
            hit_preferred |= is_preferred;
        } else if failover != WorkerId(0) && row.id == failover {
            *o = 1.0;
            failover_multi |= failover_at != usize::MAX;
            failover_at = failover_at.min(at);
        } else {
            *o = 0.0;
        }
    }
    if hit_preferred && failover_at != usize::MAX {
        if failover_multi {
            for (o, &i) in out.iter_mut().zip(kept) {
                let row = &candidates[i as usize];
                if !row.session_hit && row.id == failover && row.id != preferred {
                    *o = 0.0;
                }
            }
        } else {
            out[failover_at] = 0.0;
        }
    }
    TieBand::NORMALIZED
}

/// Scores the session table's preferred pin `1.0`, or the failover pin `1.0` when the preferred one
/// is not among the rows, and every other worker `0.0`.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct SessionAffinity;

impl Lifecycle for SessionAffinity {}

impl Scorer for SessionAffinity {
    fn name(&self) -> &'static str {
        "session-affinity"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    /// Yes: the failover pin scores where the preferred one is not among the rows handed,
    /// so which of two rows leads can turn on a third.
    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn reads_session_pins(&self) -> bool {
        true
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        score_session_affinity(active_session_pins(facts), candidates, kept, out)
    }

    fn needs(&self) -> Needs {
        Needs {
            headers: true,
            ..Needs::default()
        }
    }
}

/// Fewest session keys with a request in flight on the worker (the host's count): the `min_group`
/// assignment of a sticky session.
#[derive(Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct FewestSessions;

impl Lifecycle for FewestSessions {}

impl Scorer for FewestSessions {
    fn name(&self) -> &'static str {
        "fewest-sessions"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (slot, &i) in out.iter_mut().zip(kept) {
            *slot = f32::from(candidates[i as usize].active_sessions);
        }
        normalize_costs(out);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs {
            active_sessions: true,
            ..Needs::default()
        }
    }
}

/// The mean prefill a load scorer prices a request of unknown size at when its profile names none.
pub const DEFAULT_MEAN_PREFILL_TOKENS: u32 = 1024;

/// The weight of the KV-pressure barrier in a load scorer's expected wait when its profile names
/// none.
pub const DEFAULT_KV_PRESSURE_WEIGHT: f32 = 0.15;

/// The drain rate, in tokens per second, a load scorer assumes when no candidate reports a live one
/// and its profile names none.
pub const DEFAULT_THROUGHPUT: f32 = 2000.0;

/// A cost slot not written yet; costs are never negative.
pub(crate) const PENDING: f32 = f32::NEG_INFINITY;

/// The resident work, in context tokens, lower better.
#[derive(Debug)]
pub struct ResidentWork {
    pub request_tokens: u32,
    pub mean_prefill_tokens: u32,
    credits: Credits,
}

impl ResidentWork {
    pub fn new(request_tokens: u32) -> Self {
        Self {
            request_tokens,
            mean_prefill_tokens: DEFAULT_MEAN_PREFILL_TOKENS,
            credits: Credits::default(),
        }
    }

    /// The count of dispatches to one rank of `worker` that no report reflects yet.
    pub fn held_at(&self, worker: WorkerId, dp_rank: u16) -> usize {
        self.credits.held_at(worker, dp_rank)
    }

    fn reported_cost(
        &self,
        in_flight: u32,
        r: &LoadRow,
        credit_tokens: u64,
        credit_requests: u64,
    ) -> f32 {
        let reported = u64::from(r.running) + u64::from(r.queued);
        let unaccounted = u64::from(in_flight).saturating_sub(reported + credit_requests);
        let resident = r.resident_tokens as f32;
        let unaccounted_work = if unaccounted > 0 {
            let mean_context = if reported > 0 {
                resident / reported as f32
            } else {
                self.mean_prefill_tokens as f32
            };
            unaccounted as f32 * mean_context
        } else {
            0.0
        };
        let requests = reported + credit_requests + unaccounted;
        resident
            + credit_tokens as f32
            + unaccounted_work
            + self.request_tokens as f32 * requests as f32
    }
}

impl ResidentWork {
    #[cold]
    #[inline(never)]
    fn cost_pending(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        fleet_reports: bool,
    ) {
        let peer_baseline = if fleet_reports {
            out.iter()
                .copied()
                .filter(|cost| *cost != PENDING)
                .fold(f32::INFINITY, f32::min)
        } else {
            0.0
        };
        let in_flight_work = self.mean_prefill_tokens as f32 + self.request_tokens as f32;
        for (slot, &i) in out.iter_mut().zip(kept) {
            if *slot == PENDING {
                let in_flight = facts.in_flight(&candidates[i as usize]) as f32;
                *slot = if fleet_reports {
                    peer_baseline + in_flight * in_flight_work
                } else {
                    in_flight
                };
            }
        }
    }
}

impl ResidentWork {
    /// A report releases the dispatches it reflects whatever the score reads: a rank whose report
    /// counts no resident tokens would hold its credit for good.
    #[inline(always)]
    fn cost_reported(
        &self,
        ranks: RankRows<'_>,
        row: &Candidate,
        report: Option<&LoadRow>,
        in_flight: impl FnOnce() -> u32,
        reporting: &mut usize,
    ) -> f32 {
        let Some(r) = report else {
            return PENDING;
        };
        let credit = ranks.get(&(row.id, row.dp_rank));
        let HeldCredit { tokens, requests } = credit.map_or(HeldCredit::NONE, |since| {
            if since.reaches(row.load_sampled_at_micros) {
                return Self::release(since, row);
            }
            since.held_credit()
        });
        if r.resident_counted {
            *reporting += 1;
            self.reported_cost(in_flight(), r, tokens, requests)
        } else {
            PENDING
        }
    }

    #[cold]
    #[inline(never)]
    fn release(since: &RankCredit, row: &Candidate) -> HeldCredit {
        RankCredit::credit_of(since.release_through(row.load_sampled_at_micros))
    }
}

impl ResidentWork {
    #[inline(never)]
    fn cost_own(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> usize {
        let mut reporting = 0usize;
        let tally = self.credits.tally.load();
        let ranks = tally.rows();
        for (slot, &i) in out.iter_mut().zip(kept) {
            let c = &candidates[i as usize];
            *slot = self.cost_reported(ranks, c, load(c), || c.in_flight, &mut reporting);
        }
        reporting
    }
}

impl Lifecycle for ResidentWork {
    fn on_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        self.credits.dispatched(
            lease,
            target,
            side,
            since_decision_micros,
            || true,
            |since, at_micros, size| {
                let tokens = match size.tokens() {
                    0 => self.mean_prefill_tokens,
                    stated => stated,
                };
                since.record(at_micros, SendSize::stated(tokens));
            },
        );
    }

    fn on_membership(&self, change: &Membership<'_>) {
        self.credits.membership(change);
    }

    fn hears(&self) -> EventSet {
        EventSet::NONE.with(EventKind::Dispatched)
    }
}

impl Scorer for ResidentWork {
    fn name(&self) -> &'static str {
        "resident-work"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with(facts, candidates, kept, out, |c| c.load.as_ref())
    }

    fn needs(&self) -> Needs {
        Needs {
            loads: true,
            ..Needs::default()
        }
    }
}

impl ReadsLoad for ResidentWork {
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        let reporting = self.cost_own(candidates, kept, out, load);
        if reporting < kept.len() {
            self.cost_pending(facts, candidates, kept, out, reporting > 0);
        }
        band_of(normalize_costs(out))
    }
}

/// Scores rows by cost, the sum of a row's named fields times their coefficients: lower cost
/// scores higher.
#[derive(Debug)]
pub struct LeastCost {
    terms: Coefficients,
    margin: CostMargin,
    request_cost: Option<f64>,
    loads: bool,
}

impl LeastCost {
    pub(crate) const NAME: &str = "least-cost";

    pub(crate) fn new(
        terms: Box<[(CostTerm, f64)]>,
        margin: CostMargin,
        unreported: Option<Unreported>,
    ) -> Self {
        let loads = terms.iter().any(|&(term, _)| term.reads_load());
        let request_cost = match unreported {
            Some(Unreported::OverLeast { request_cost }) => Some(request_cost),
            Some(Unreported::MissingAsZero) | None => None,
        };
        Self {
            terms: Coefficients::of(&terms),
            margin,
            request_cost,
            loads,
        }
    }

    fn sizes_sends(&self) -> bool {
        self.terms.sizes_sends()
    }

    #[inline(always)]
    fn add_sent(&self, sum: &mut f64, sent: DispatchCounts) {
        self.terms.add_sent(sum, sent);
    }

    #[inline(always)]
    fn incomplete(&self, sum: f64, in_flight: impl FnOnce() -> u32) -> RowCost {
        self.request_cost.map_or(RowCost::Sum(sum), |price| {
            RowCost::OverLeast(f64::from(in_flight()) * price)
        })
    }

    #[inline(always)]
    fn price_and_score(
        &self,
        out: &mut [f32],
        costs: &mut [RowCost],
        mut bounds: CostBounds,
        pending: bool,
    ) -> TieBand {
        if pending {
            let baseline = if bounds.least.is_finite() {
                bounds.least
            } else {
                0.0
            };
            for cost in costs.iter_mut() {
                if let RowCost::OverLeast(price) = *cost {
                    let sum = baseline + price;
                    bounds.include(sum);
                    *cost = RowCost::Sum(sum);
                }
            }
        }
        write_cost_scores(out, self.margin, costs, bounds)
    }

    #[inline(always)]
    fn cost_of<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        load: Option<&LoadRow>,
        in_flight: u32,
    ) -> RowCost {
        let sum = 0.0 + f64::from(in_flight) * self.terms.in_flight;
        let missing = || self.incomplete(sum, || in_flight);
        match load {
            Some(report) => self
                .terms
                .add_report::<RESIDENT, WAITING, KV_OR_RUNNING>(
                    sum,
                    report,
                    self.request_cost.is_some(),
                )
                .map_or_else(missing, RowCost::Sum),
            None if self.loads => missing(),
            None => RowCost::Sum(sum),
        }
    }

    #[inline(always)]
    fn sum_rows<const RESIDENT: bool, const WAITING: bool, const KV_OR_RUNNING: bool>(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        costs: &mut Vec<RowCost>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        counts: impl Fn(&Candidate) -> u32,
    ) -> (CostBounds, bool) {
        let mut bounds = CostBounds::EMPTY;
        let mut pending = false;
        costs.extend(kept.iter().map(|&i| {
            let row = &candidates[i as usize];
            let cost = self.cost_of::<RESIDENT, WAITING, KV_OR_RUNNING>(load(row), counts(row));
            match cost {
                RowCost::Sum(sum) => bounds.include(sum),
                RowCost::OverLeast(_) => pending = true,
            }
            cost
        }));
        (bounds, pending)
    }

    #[inline(always)]
    fn walk<const KV_OR_RUNNING: bool>(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        costs: &mut Vec<RowCost>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        counts: impl Fn(&Candidate) -> u32,
    ) -> (CostBounds, bool) {
        let resident = self.terms.resident_tokens != 0.0;
        let waiting = self.terms.waiting_uncached_tokens != 0.0;
        match (resident, waiting) {
            (false, false) => {
                self.sum_rows::<false, false, KV_OR_RUNNING>(candidates, kept, costs, load, counts)
            }
            (false, true) => {
                self.sum_rows::<false, true, KV_OR_RUNNING>(candidates, kept, costs, load, counts)
            }
            (true, false) => {
                self.sum_rows::<true, false, KV_OR_RUNNING>(candidates, kept, costs, load, counts)
            }
            (true, true) => {
                self.sum_rows::<true, true, KV_OR_RUNNING>(candidates, kept, costs, load, counts)
            }
        }
    }

    fn collect_costs(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        costs: &mut Vec<RowCost>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> (CostBounds, bool) {
        let counts = |row: &Candidate| facts.in_flight(row);
        if self.terms.names_kv_or_running() {
            self.walk::<true>(candidates, kept, costs, load, counts)
        } else {
            self.walk::<false>(candidates, kept, costs, load, counts)
        }
    }
}

impl Lifecycle for LeastCost {}

impl Scorer for LeastCost {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn orders_by_its_rows(&self) -> bool {
        self.request_cost.is_some() || self.margin.absolute > 0.0 || self.margin.relative > 0.0
    }

    fn needs(&self) -> Needs {
        Needs {
            loads: self.loads,
            ..Needs::default()
        }
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with(facts, candidates, kept, out, |c| c.load.as_ref())
    }
}

impl ReadsLoad for LeastCost {
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        with_costs(|costs| {
            let (bounds, pending) = self.collect_costs(facts, candidates, kept, costs, load);
            self.price_and_score(out, costs, bounds, pending)
        })
    }
}

#[derive(Debug)]
pub(crate) struct LeastCostWithDispatches {
    cost: LeastCost,
    sent: Arc<DispatchCredit>,
}

impl LeastCostWithDispatches {
    pub(crate) fn new(cost: LeastCost, sent: Arc<DispatchCredit>) -> Self {
        Self { cost, sent }
    }
}

impl Lifecycle for LeastCostWithDispatches {}

impl Scorer for LeastCostWithDispatches {
    fn name(&self) -> &'static str {
        self.cost.name()
    }

    fn refuses_by_reports(&self) -> bool {
        self.cost.refuses_by_reports()
    }

    fn row_wise(&self) -> bool {
        self.cost.row_wise()
    }

    fn orders_by_its_rows(&self) -> bool {
        self.cost.orders_by_its_rows()
    }

    // A report ends the sends before it, so the sends need the reports though no term may read one.
    fn needs(&self) -> Needs {
        Needs {
            loads: true,
            prompt_size: self.cost.sizes_sends(),
            ..Needs::default()
        }
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with(facts, candidates, kept, out, |c| c.load.as_ref())
    }
}

impl ReadsLoad for LeastCostWithDispatches {
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        with_costs(|costs| {
            let (_, pending) = self
                .cost
                .collect_costs(facts, candidates, kept, costs, load);
            // The sends move the ends of the sums, so the ends are taken here and the walk's are
            // dropped.
            let sends = self.sent.pass(facts);
            let mut bounds = CostBounds::EMPTY;
            for (&row, cost) in kept.iter().zip(costs.iter_mut()) {
                if let RowCost::Sum(sum) = cost {
                    let sent = sends.counts(&candidates[row as usize]);
                    self.cost.add_sent(sum, sent);
                    bounds.include(*sum);
                }
            }
            self.cost.price_and_score(out, costs, bounds, pending)
        })
    }
}

#[derive(Debug)]
pub(crate) struct LeastCostSignals {
    cost: LeastCost,
    sent: Option<Arc<DispatchCredit>>,
    signals: Box<[SignalTerm]>,
}

impl LeastCostSignals {
    pub(crate) fn new(
        cost: LeastCost,
        sent: Option<Arc<DispatchCredit>>,
        signals: Box<[SignalTerm]>,
    ) -> Self {
        Self {
            cost,
            sent,
            signals,
        }
    }
}

impl Lifecycle for LeastCostSignals {}

impl Scorer for LeastCostSignals {
    fn name(&self) -> &'static str {
        self.cost.name()
    }

    fn refuses_by_reports(&self) -> bool {
        self.cost.refuses_by_reports()
    }

    fn row_wise(&self) -> bool {
        self.cost.row_wise()
    }

    fn orders_by_its_rows(&self) -> bool {
        self.cost.orders_by_its_rows()
    }

    fn needs(&self) -> Needs {
        Needs {
            loads: self.cost.needs().loads || self.sent.is_some(),
            prompt_size: self.cost.sizes_sends(),
            signal_cells: true,
            ..Needs::default()
        }
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with(facts, candidates, kept, out, |c| c.load.as_ref())
    }
}

impl ReadsLoad for LeastCostSignals {
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        with_costs(|costs| {
            let (_, mut pending) = self
                .cost
                .collect_costs(facts, candidates, kept, costs, load);
            // The sends close the fields' sum and the signals close the sends': `signal.` sorts
            // behind every other name.
            let sends = self.sent.as_ref().map(|sent| sent.pass(facts));
            let signals = SignalSums::new(facts, &self.signals);
            let mut bounds = CostBounds::EMPTY;
            for (&i, cost) in kept.iter().zip(costs.iter_mut()) {
                let RowCost::Sum(sum) = cost else {
                    continue;
                };
                let row = &candidates[i as usize];
                if let Some(sends) = &sends {
                    let sent = sends.counts(row);
                    self.cost.add_sent(sum, sent);
                }
                let (priced, whole) = signals.add(*sum, signals.row(row));
                *sum = priced;
                if whole {
                    bounds.include(priced);
                    continue;
                }
                *cost = self.cost.incomplete(priced, || facts.in_flight(row));
                match *cost {
                    RowCost::Sum(sum) => bounds.include(sum),
                    RowCost::OverLeast(_) => pending = true,
                }
            }
            self.cost.price_and_score(out, costs, bounds, pending)
        })
    }
}

#[derive(Clone, Copy)]
enum RowCost {
    Sum(f64),
    /// The price for the row's requests in flight, before adding the least reported cost.
    OverLeast(f64),
}

impl RowCost {
    fn value(self) -> f64 {
        match self {
            Self::Sum(value) | Self::OverLeast(value) => value,
        }
    }
}

struct CostBounds {
    least: f64,
    greatest: f64,
}

impl CostBounds {
    const EMPTY: Self = Self {
        least: f64::INFINITY,
        greatest: f64::NEG_INFINITY,
    };

    fn include(&mut self, cost: f64) {
        if cost < self.least {
            self.least = cost;
        }
        if cost > self.greatest {
            self.greatest = cost;
        }
    }
}

thread_local! {
    static COSTS: Cell<Vec<RowCost>> = const { Cell::new(Vec::new()) };
}

fn with_costs(work: impl FnOnce(&mut Vec<RowCost>) -> TieBand) -> TieBand {
    // Move the buffer out so a cost callback can score another set of rows.
    let mut costs = COSTS.take();
    let band = work(&mut costs);
    costs.clear();
    COSTS.set(costs);
    band
}

/// Lower cost scores higher. Costs must be finite (a debug assertion checks), and those within
/// `margin` of the least score `1.0`. Calls `cost` once for each position of `out`, in order.
pub fn score_costs(
    out: &mut [f32],
    margin: CostMargin,
    mut cost: impl FnMut(usize) -> f64,
) -> TieBand {
    with_costs(|costs| {
        costs.extend((0..out.len()).map(|i| {
            let cost = cost(i);
            debug_assert!(cost.is_finite(), "a cost to score is finite: {cost} at {i}");
            RowCost::Sum(cost)
        }));
        let mut bounds = CostBounds::EMPTY;
        for &cost in costs.iter() {
            bounds.include(cost.value());
        }
        write_cost_scores(out, margin, costs, bounds)
    })
}

fn write_cost_scores(
    out: &mut [f32],
    margin: CostMargin,
    costs: &[RowCost],
    CostBounds { least, greatest }: CostBounds,
) -> TieBand {
    let span = greatest - least;
    if span == 0.0 {
        out.fill(1.0);
    } else {
        let limit = least + margin.absolute + margin.relative * least.abs();
        for (slot, &cost) in out.iter_mut().zip(costs) {
            let cost = cost.value();
            *slot = if cost <= limit {
                1.0
            } else {
                // Keep rounding to f32 from adding a row to the tie.
                ((1.0 - (cost - least) / span) as f32).min(1.0_f32.next_down())
            };
        }
    }
    TieBand(0.0)
}

const FEEDBACK_MAX_WORKERS: usize = 4_096;
const RELAXED: Ordering = Ordering::Relaxed;
type FeedbackMap = FxHashMap<WorkerId, Arc<FeedbackSlot>>;
type FeedbackScratch = (Vec<(f64, f64, f64, f64)>, Vec<f64>, Vec<f64>);

#[derive(Debug, Default)]
struct FeedbackSlot {
    prefill: AtomicU64,
    tpot: AtomicU64,
    failures: AtomicU32,
    sample_at: AtomicU64,
    fail_at: AtomicU64,
}

#[inline]
fn update_ewma(cell: &AtomicU64, sample: f64, alpha: f64) -> bool {
    let s = sample.max(0.1);
    let _ = cell.try_update(RELAXED, RELAXED, |b| {
        let p = f64::from_bits(b);
        let n = if p > 0.0 && p.is_finite() {
            (1.0 - alpha) * p + alpha * s
        } else {
            s
        };
        Some(n.to_bits())
    });
    true
}

impl FeedbackSlot {
    fn record(&self, lease: &Lease, o: &Outcome, at: u64, alpha: f64, failed: bool) {
        if failed {
            let _ = self
                .failures
                .try_update(RELAXED, RELAXED, |n| Some(n.saturating_add(1)));
            self.fail_at.fetch_max(at, RELAXED);
            return;
        }
        self.failures.store(0, RELAXED);
        let tin = match o.tokens_in {
            0 => lease.prompt_size(),
            n => n,
        };
        let uncached = f64::from(tin.saturating_sub(o.tokens_cached).max(1));
        let p_side = matches!(o.side, Side::Single | Side::Prefill);
        let d_side = matches!(o.side, Side::Single | Side::Decode);
        let (ttft, dur, out) = (o.ttft_micros, o.duration_micros, o.tokens_out);
        let p_us = match (ttft > 0 && p_side, ttft == 0 && !(out > 0 && d_side)) {
            (true, _) => ttft,
            (false, true) => dur,
            _ => 0,
        };
        let mut hit = p_us > 0 && update_ewma(&self.prefill, f64::from(p_us) / uncached, alpha);
        if out > 0 && d_side && dur > 0 {
            let tpot = if ttft > 0 && dur > ttft {
                Some(f64::from(dur - ttft) / f64::from(out.saturating_sub(1).max(1)))
            } else {
                (ttft == 0 || o.side == Side::Decode).then(|| f64::from(dur) / f64::from(out))
            };
            hit |= tpot.is_some_and(|s| update_ewma(&self.tpot, s, alpha));
        }
        if hit {
            self.sample_at.fetch_max(at, RELAXED);
        }
    }
}

thread_local! {
    static FEEDBACK_SCRATCH: Cell<FeedbackScratch> = const { Cell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// Scores workers by per-worker EWMA latency against the fleet baseline and recent failure decay.
#[derive(Debug)]
pub struct LatencyFeedback {
    alpha: f64,
    fail_us: u64,
    decay_us: u64,
    table: ArcSwap<FeedbackMap>,
}

impl Default for LatencyFeedback {
    fn default() -> Self {
        Self::new(0.25, 3_000, 30_000)
    }
}

impl LatencyFeedback {
    pub const NAME: &'static str = "latency-feedback";
    pub const DEFAULT_ALPHA: f32 = 0.25;
    pub const DEFAULT_FAILURE_PENALTY_MS: u32 = 3_000;
    pub const MAX_FAILURE_PENALTY_MS: u32 = 300_000;
    pub const DEFAULT_DECAY_MS: u32 = 30_000;
    pub const MAX_DECAY_MS: u32 = 3_600_000;

    pub fn new(alpha: f32, failure_penalty_ms: u32, decay_ms: u32) -> Self {
        let alpha = if alpha.is_finite() && alpha > 0.0 {
            f64::from(alpha).min(1.0)
        } else {
            f64::from(Self::DEFAULT_ALPHA)
        };
        Self {
            alpha,
            fail_us: u64::from(failure_penalty_ms.min(Self::MAX_FAILURE_PENALTY_MS)) * 1_000,
            decay_us: u64::from(decay_ms.min(Self::MAX_DECAY_MS)) * 1_000,
            table: ArcSwap::from_pointee(FeedbackMap::default()),
        }
    }

    pub fn tracked_workers(&self) -> usize {
        self.table.load().len()
    }

    fn slot_for(&self, id: WorkerId) -> Arc<FeedbackSlot> {
        if let Some(slot) = self.table.load().get(&id) {
            return Arc::clone(slot);
        }
        let fresh = Arc::new(FeedbackSlot::default());
        self.table.rcu(|cur| {
            if cur.contains_key(&id) {
                return Arc::clone(cur);
            }
            let mut next: FeedbackMap = if cur.len() < FEEDBACK_MAX_WORKERS {
                FeedbackMap::clone(cur)
            } else {
                let last =
                    |e: &FeedbackSlot| e.sample_at.load(RELAXED).max(e.fail_at.load(RELAXED));
                let cut = (cur.values().map(|e| u128::from(last(e))).sum::<u128>()
                    / cur.len() as u128) as u64;
                cur.iter()
                    .filter(|(_, e)| last(e) >= cut)
                    .take(FEEDBACK_MAX_WORKERS / 2)
                    .map(|(&k, v)| (k, Arc::clone(v)))
                    .collect()
            };
            next.insert(id, Arc::clone(&fresh));
            Arc::new(next)
        });
        self.table.load().get(&id).map_or(fresh, Arc::clone)
    }
}

impl Lifecycle for LatencyFeedback {
    fn on_completed(&self, lease: &Lease, o: &Outcome) {
        let failed = o.status >= 500
            || matches!(
                o.class,
                TransportClass::ConnectFailed
                    | TransportClass::ServerError
                    | TransportClass::Timeout
            );
        if o.served == WorkerId(0) || (!failed && o.class != TransportClass::Ok) {
            return;
        }
        let at = lease
            .issued_micros
            .saturating_add(u64::from(o.duration_micros));
        self.slot_for(o.served)
            .record(lease, o, at, self.alpha, failed);
    }

    fn on_membership(&self, change: &Membership<'_>) {
        if self.table.load().is_empty() {
            return;
        }
        let mut sorted = Vec::new();
        let gone: Option<WorkerId> = match change {
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Added(id) => Some(*id),
            Membership::Snapshot(ids) => {
                sorted.extend(ids.iter().map(|w| w.0));
                sorted.sort_unstable();
                None
            }
            _ => return,
        };
        let keep =
            |id: WorkerId| gone.map_or_else(|| sorted.binary_search(&id.0).is_ok(), |g| id != g);
        self.table.rcu(|cur| {
            if cur.keys().all(|&id| keep(id)) {
                return Arc::clone(cur);
            }
            Arc::new(
                cur.iter()
                    .filter(|(&id, _)| keep(id))
                    .map(|(&k, v)| (k, Arc::clone(v)))
                    .collect(),
            )
        });
    }

    fn hears(&self) -> EventSet {
        EventSet::NONE.with(EventKind::Completed)
    }
}

impl Scorer for LatencyFeedback {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn refuses_by_reports(&self) -> bool {
        false
    }
    fn row_wise(&self) -> bool {
        true
    }
    fn orders_by_its_rows(&self) -> bool {
        true
    }
    fn reads_request(&self) -> bool {
        false
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let table = self.table.load();
        if table.is_empty() || kept.is_empty() {
            out.fill(1.0);
            return TieBand(0.0);
        }
        let (now, (mut rows, mut prefill, mut tpot)) = (facts.now_micros, FEEDBACK_SCRATCH.take());
        for &idx in kept {
            let Some(s) = table.get(&candidates[idx as usize].id) else {
                rows.push((0.0, 0.0, 0.0, 1.0));
                continue;
            };
            let dt = now.saturating_sub(s.sample_at.load(RELAXED)) as f64;
            let keep = if self.decay_us > 0 {
                (1.0 - dt / self.decay_us as f64).max(0.0)
            } else {
                1.0
            };
            let fails = s.failures.load(RELAXED);
            let fdt = now.saturating_sub(s.fail_at.load(RELAXED));
            let fail = if fails > 0 && fdt < self.fail_us {
                (fdt as f64 / self.fail_us as f64).powi(fails.min(4) as i32)
            } else {
                1.0
            };
            let (p, t) = (
                f64::from_bits(s.prefill.load(RELAXED)),
                f64::from_bits(s.tpot.load(RELAXED)),
            );
            rows.push((p, t, keep, fail));
            if keep > 0.0 && fail >= 1.0 {
                prefill.extend((p > 0.0).then_some(p));
                tpot.extend((t > 0.0).then_some(t));
            }
        }
        let med = |v: &mut Vec<f64>| {
            let Some(k) = v.len().checked_sub(1) else {
                return 0.0;
            };
            *v.select_nth_unstable_by(k / 2, f64::total_cmp).1
        };
        let (bp, bt) = (med(&mut prefill), med(&mut tpot));
        let ratio = |v: f64, b: f64| if v > 0.0 && b > 0.0 { v / b } else { 1.0 };
        for (slot, &(p, t, keep, fail)) in out.iter_mut().zip(&rows) {
            let r = 1.0 + (ratio(p, bp).max(ratio(t, bt)).max(1.0) - 1.0) * keep;
            *slot = ((1.35 / r).clamp(0.05, 1.0) * fail).clamp(0.0, 1.0) as f32;
        }
        rows.clear();
        prefill.clear();
        tpot.clear();
        FEEDBACK_SCRATCH.set((rows, prefill, tpot));
        TieBand(0.0)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/scorers/tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "../../tests/unit/stages/scorers/latency_feedback.rs"]
mod latency_feedback;
