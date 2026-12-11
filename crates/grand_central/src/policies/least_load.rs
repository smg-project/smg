//! The `least_load` policy: how it is composed, and its scorer, the expected
//! wait.
//!
//! `power_of_two` and `cache_aware` name the scorer too, by its stage name
//! `least-load`.
//!
//! Most of the scorer's mechanism is the credit of the sends since a worker's
//! last report. That credit is shared code in `tracking`: `RankCredit` and
//! the sent record.

use std::sync::Arc;

use crate::{
    document::spec::{Needs, ProfileSpec},
    engine::{
        decision::Target,
        framework::{ScoreFront, Scorer, TieBand},
        view::{Candidate, LoadRow, RequestFacts, Role, WorkerId},
    },
    policies::standard_filters,
    stages::{
        lifecycle::Lifecycle,
        scorers::{normalize_costs, ReadsLoad, PENDING, TIE_EPSILON_SECS},
    },
    tracking::{
        dispatch_credit::{DispatchCredit, ReportedSends, SentSettings},
        lease::{EventKind, EventSet, Lease, Membership, Side},
    },
};

/// How the `least_load` policy is composed: its filters, its scorers and its
/// picker.
pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec!["least-load".into()],
        pick: "best".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// The expected wait: token-work over drain rate plus a convex KV-pressure
/// barrier, the since-report dispatch credit water-filling arrivals between
/// reports. The host's in-flight count floors the report.
#[derive(Debug)]
pub struct LeastLoad {
    pub kv_pressure_weight: f32,
    pub mean_prefill_tokens: u32,
    pub default_throughput: f32,
    /// The count of sends the stage reads: its profile's where a document
    /// built the stage, one of its own elsewhere.
    sent: Arc<DispatchCredit>,
    /// Whether the count is the stage's own. The stage's hooks feed its
    /// own count. The engine feeds a profile's.
    feeds: bool,
}

/// The rows that wait which a walk lists by their places ([`Walked`]): the
/// stage costs those with no scan of the rows between them.
const LISTED: usize = 32;

/// What the stage's walk says of the rows it was handed. The walk writes
/// it in place: handed back by value, the list was copied out of the walk
/// of each of the count's two passes.
#[derive(Default)]
struct Walked {
    /// The rows that hold no report.
    pending: usize,
    /// The reporting rows that state no rate. Each waits for the mean
    /// rate, with the work it owes in its slot.
    waits: usize,
    /// The places of the first [`LISTED`] rows that wait among the rows
    /// handed, in the rows' order. None where no row waits: a fleet whose
    /// every report states a rate writes no list.
    places: Option<[u32; LISTED]>,
    /// The sum and the count of the rates the rows state, taken in the
    /// rows' order. The plain entry's walk keeps them, and the front
    /// entry's leaves both at zero.
    sum: f32,
    stated: u32,
    /// Whether the walk scored any reporting decode row using its active KV
    /// token count, and whether any reporting decode row lacked one. When
    /// both hold, a mixed pool falls back to `running * mean_prefill_tokens`
    /// so ratio-only decode peers are not underpriced.
    decode_active_kv: bool,
    decode_missing_kv: bool,
}

impl Walked {
    /// The mean of the rates summed, and `fallback` where none is stated:
    /// the sum and the order of [`LeastLoad::mean_rate`]'s fold, so the
    /// two are one number.
    #[inline(always)]
    fn mean(&self, fallback: f32) -> f32 {
        if self.stated > 0 && self.sum.is_finite() {
            self.sum / self.stated as f32
        } else {
            fallback
        }
    }
}

impl LeastLoad {
    /// The stage over a count of its own, which its hooks feed. A stage
    /// hears a send at its dispatch, so this count takes a pair's decode at
    /// the decode's dispatch. A profile's count takes it earlier, where the
    /// side's issue is told ([`DispatchCredit`]).
    pub fn new(kv_pressure_weight: f32, mean_prefill_tokens: u32, default_throughput: f32) -> Self {
        Self {
            feeds: true,
            ..Self::of_profile(
                kv_pressure_weight,
                mean_prefill_tokens,
                default_throughput,
                Arc::new(DispatchCredit::new(SentSettings::default())),
            )
        }
    }

    /// The stage over its profile's count of sends, as a document builds
    /// it: the profile's other readers read the same sends, and the
    /// profile's time limit and report delay hold here too.
    pub(crate) fn of_profile(
        kv_pressure_weight: f32,
        mean_prefill_tokens: u32,
        default_throughput: f32,
        sent: Arc<DispatchCredit>,
    ) -> Self {
        Self {
            kv_pressure_weight,
            mean_prefill_tokens: mean_prefill_tokens.max(1),
            default_throughput: if default_throughput > 0.0 {
                default_throughput
            } else {
                1.0
            },
            sent,
            feeds: false,
        }
    }

    /// Dispatches no report reflects yet on `worker`, over every rank of it,
    /// for tests and dumps.
    pub fn held(&self, worker: WorkerId) -> usize {
        self.sent.credits().held(worker)
    }

    /// Dispatches no report reflects yet on one rank of `worker`.
    pub fn held_at(&self, worker: WorkerId, dp_rank: u16) -> usize {
        self.sent.credits().held_at(worker, dp_rank)
    }

    /// A reporting candidate's dispatch credit as token-work: the since-report
    /// tokens plus the host's in-flight requests no report or credit accounts
    /// for, at the mean prefill. No division here.
    fn credit_work(
        &self,
        report: &LoadRow,
        in_flight: u32,
        credit_tokens: u64,
        credit_requests: u64,
    ) -> f32 {
        let reported = u64::from(report.running) + u64::from(report.queued);
        let unaccounted = u64::from(in_flight).saturating_sub(reported + credit_requests);
        unaccounted as f32 * self.mean_prefill_tokens as f32 + credit_tokens as f32
    }

    /// The token-work a reporting candidate owes once its credit work is
    /// known: what waits, what runs and the credit work.
    #[inline(always)]
    fn owed_work(&self, r: &LoadRow, credit_work: f32) -> f32 {
        let mean = self.mean_prefill_tokens as f32;
        let queued = if r.waiting_uncached_tokens > 0 {
            r.waiting_uncached_tokens as f32
        } else {
            r.queued as f32 * mean
        };
        let running = r.running as f32 * mean;
        queued + running + credit_work
    }

    /// Token-work for a reporting decode candidate carrying active KV token
    /// counts: the waiting queue, the active KV tokens (floored at
    /// `running * mean_prefill_tokens`), the since-report credit tokens, and
    /// unaccounted in-transit requests priced at the worker's mean active
    /// context per running request (keeping the score monotone as queued
    /// waiters arrive).
    #[inline(always)]
    fn decode_owed_work(
        &self,
        r: &LoadRow,
        in_flight: u32,
        credit_tokens: u64,
        credit_requests: u64,
    ) -> f32 {
        let mean = self.mean_prefill_tokens as f32;
        let queued = if r.waiting_uncached_tokens > 0 {
            r.waiting_uncached_tokens as f32
        } else {
            r.queued as f32 * mean
        };
        let active_kv = r.active_kv_tokens as f32;
        let running = active_kv.max(r.running as f32 * mean);
        let reported = u64::from(r.running) + u64::from(r.queued);
        let unaccounted = u64::from(in_flight).saturating_sub(reported + credit_requests);
        let unaccounted_unit = if r.running > 0 {
            (active_kv / r.running as f32).max(mean)
        } else {
            mean
        };
        queued + running + unaccounted as f32 * unaccounted_unit + credit_tokens as f32
    }

    /// Whether any reporting decode candidate in `kept` with a valid pressure
    /// reading lacks absolute active KV token counts. Out of line and not
    /// cold: `score_front` asks this on every decode front whose asked rows
    /// carry active KV counts, while non-decode fronts never call it.
    #[inline(never)]
    fn any_decode_lacks_active_kv(
        candidates: &[Candidate],
        kept: &[u32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> bool {
        kept.iter().any(|&i| {
            let c = &candidates[i as usize];
            c.role == Role::Decode
                && load(c).is_some_and(|r| !r.active_kv_invalid && !r.active_kv_tokens_counted)
        })
    }

    /// Re-scores reporting decode rows that used active KV tokens onto the
    /// legacy `running * mean_prefill_tokens` formula when a mixed decode pool
    /// also contains ratio-only peers without active KV token counts.
    #[cold]
    #[inline(never)]
    fn rescore_decode_without_active_kv(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        sends: &impl ReportedSends,
    ) {
        let mean = u64::from(self.mean_prefill_tokens);
        for (slot, &i) in out.iter_mut().zip(rows) {
            let c = &candidates[i as usize];
            if c.role != Role::Decode {
                continue;
            }
            if let Some(report) = load(c) {
                if !report.active_kv_invalid && report.active_kv_tokens_counted {
                    let sent = sends.reported(c);
                    let tokens = sent.tokens + u64::from(sent.unsized_requests) * mean;
                    let work = self.credit_work(
                        report,
                        facts.in_flight(c),
                        tokens,
                        u64::from(sent.requests),
                    );
                    let owed = self.owed_work(report, work);
                    *slot = self.wait_of(report, owed, self.default_throughput);
                }
            }
        }
    }

    /// The expected wait of a reporting candidate that owes `owed`
    /// token-work ([`Self::owed_work`]): that work over the drain rate, plus
    /// the convex KV-pressure barrier over the running requests' share of
    /// the cache (a full but reclaimable prefix cache is no pressure).
    #[inline(always)]
    fn wait_of(&self, r: &LoadRow, owed: f32, drain: f32) -> f32 {
        // The active share, at the legacy formula's clamp: a saturated row
        // prices its barrier at 999 times the weight, not a million.
        let k = r.active_kv().clamp(0.0, 0.999);
        owed / drain + self.kv_pressure_weight * k / (1.0 - k)
    }

    /// Costs the rows the first pass left pending, those with no report:
    /// each from the reporting peers' baseline among the rows handed
    /// ([`Self::unreported_cost`]). Out of line: a pool whose every row
    /// reports pays for no second pass.
    #[cold]
    #[inline(never)]
    fn cost_pending(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        nominal: f32,
        fleet_has_loads: bool,
    ) {
        let mut peer_baseline = 0.0;
        if fleet_has_loads {
            peer_baseline = out
                .iter()
                .copied()
                .filter(|cost| *cost != PENDING)
                .fold(f32::INFINITY, f32::min);
            if !peer_baseline.is_finite() {
                peer_baseline = 0.0;
            }
        }
        for (slot, &i) in out.iter_mut().zip(kept) {
            if *slot == PENDING {
                let c = &candidates[i as usize];
                let rate = if c.role == Role::Decode {
                    self.default_throughput
                } else {
                    nominal
                };
                *slot =
                    self.unreported_cost(facts.in_flight(c), rate, fleet_has_loads, peer_baseline);
            }
        }
    }

    /// The cost of a candidate without a report: the reporting peers' baseline
    /// plus its in-flight work, or the in-flight count alone when no peer
    /// reports.
    fn unreported_cost(
        &self,
        in_flight: u32,
        nominal: f32,
        fleet_has_loads: bool,
        peer_baseline: f32,
    ) -> f32 {
        if fleet_has_loads {
            peer_baseline + in_flight as f32 * self.mean_prefill_tokens as f32 / nominal
        } else {
            in_flight as f32
        }
    }

    /// The rate a reporting candidate contributes to the pool's mean rate:
    /// `0` for decode workers (live `gen_throughput` scales with
    /// `num_running_reqs` and is not a fixed drain rate), and `report.live_rate`
    /// for all other roles.
    #[inline(always)]
    fn stated_rate(candidate: &Candidate, report: &LoadRow) -> u32 {
        match candidate.role {
            Role::Decode => 0,
            Role::Single | Role::Prefill | Role::Encode => report.live_rate,
        }
    }

    /// The mean rate of the kept rows that report one, which a report
    /// without a rate drains at: the default where none reports one.
    ///
    /// The plain entry's walk sums these rates itself ([`Walked`]) and
    /// does not ask this. The front entry asks it, whose rows are fewer
    /// than the kept.
    ///
    /// A scan first asks whether any row states a rate, and only then
    /// does the sum run. Out of line and not cold: the pass that never
    /// asks it holds none of it, and the pass that asks it at every
    /// decision gets it built for speed.
    #[inline(never)]
    fn mean_rate(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> f32 {
        let rate_of = |i: u32| {
            let c = &candidates[i as usize];
            load(c)
                .filter(|r| !r.active_kv_invalid)
                .map_or(0, |r| Self::stated_rate(c, r))
        };
        if !kept.iter().any(|&i| rate_of(i) > 0) {
            return self.default_throughput;
        }
        let (sum, n) = kept
            .iter()
            .map(|&i| rate_of(i))
            .filter(|&rate| rate > 0)
            .fold((0.0f32, 0u32), |(s, n), rate| (s + rate as f32, n + 1));
        if sum.is_finite() {
            sum / n as f32
        } else {
            self.default_throughput
        }
    }

    /// Costs each reporting row that states a rate where it has the row
    /// in hand, marks each row without a report, and writes what it met
    /// into `walked`. A reporting row that states no rate drains at the
    /// kept rows' mean rate, so it waits: its slot keeps the work it owes
    /// ([`Self::owed_work`]), and the walk lists its place.
    ///
    /// `SUMS` is the plain entry's word that the rows handed are the kept
    /// rows. The walk then sums the rates the rows state, in their order,
    /// and the mean is its own: no scan of the rows reads it.
    ///
    /// Built once for each of the count's two passes
    /// ([`DispatchCredit::limited`]): the pass of a count with no time
    /// limit and no report delay reads each row by its sample alone.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the walk writes what it met in place, and its answer is the one word more"
    )]
    fn walk<const SUMS: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        sends: &impl ReportedSends,
        walked: &mut Walked,
    ) {
        let mean = u64::from(self.mean_prefill_tokens);
        for (at, (slot, &i)) in out.iter_mut().zip(rows).enumerate() {
            let c = &candidates[i as usize];
            *slot = match load(c) {
                Some(report) => {
                    let sent = sends.reported(c);
                    if report.active_kv_invalid {
                        // A report with a NaN pressure reading still releases
                        // the dispatches at or before its sample, then scores
                        // as missing so it neither poisons scores nor disables
                        // active KV pricing on healthy decode peers.
                        walked.pending += 1;
                        PENDING
                    } else {
                        let tokens = sent.tokens + u64::from(sent.unsized_requests) * mean;
                        // Decode workers run requests concurrently in a batch, so
                        // their live generation throughput scales with
                        // `num_running_reqs`. Draining them at `default_throughput`
                        // preserves `LoadRow.live_rate` for plugins while avoiding
                        // positive-feedback routing onto the busiest decode worker.
                        // Pricing running work by active KV tokens keeps long-context
                        // requests visible across poll releases.
                        if c.role == Role::Decode {
                            let owed = if report.active_kv_tokens_counted {
                                walked.decode_active_kv = true;
                                self.decode_owed_work(
                                    report,
                                    facts.in_flight(c),
                                    tokens,
                                    u64::from(sent.requests),
                                )
                            } else {
                                walked.decode_missing_kv = true;
                                let work = self.credit_work(
                                    report,
                                    facts.in_flight(c),
                                    tokens,
                                    u64::from(sent.requests),
                                );
                                self.owed_work(report, work)
                            };
                            self.wait_of(report, owed, self.default_throughput)
                        } else {
                            let work = self.credit_work(
                                report,
                                facts.in_flight(c),
                                tokens,
                                u64::from(sent.requests),
                            );
                            let owed = self.owed_work(report, work);
                            if report.live_rate > 0 {
                                let rate = report.live_rate as f32;
                                if SUMS {
                                    walked.sum += rate;
                                    walked.stated += 1;
                                }
                                self.wait_of(report, owed, rate)
                            } else {
                                let places = walked.places.get_or_insert([0; LISTED]);
                                if let Some(place) = places.get_mut(walked.waits) {
                                    *place = at as u32;
                                }
                                walked.waits += 1;
                                owed
                            }
                        }
                    }
                }
                None => {
                    walked.pending += 1;
                    PENDING
                }
            };
        }
    }

    /// Runs [`Self::walk`] over `rows` and, if a mixed decode pool contains
    /// both active-KV and ratio-only peers, reconciles the decode rows onto
    /// the legacy `running * mean_prefill_tokens` formula.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "shares walk and mixed-decode reconciliation across both credit passes"
    )]
    fn walk_and_reconcile<const WHOLE: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        sends: &impl ReportedSends,
        walked: &mut Walked,
    ) {
        self.walk::<WHOLE>(facts, candidates, rows, out, load, sends, walked);
        if walked.decode_active_kv
            && (walked.decode_missing_kv
                || (!WHOLE && Self::any_decode_lacks_active_kv(candidates, kept, load)))
        {
            self.rescore_decode_without_active_kv(facts, candidates, rows, out, load, sends);
        }
    }

    /// The costs of `rows`, spread over their span, and their band: the one
    /// body behind the stage's two entries. A row that needs a fallback
    /// drains at the mean of the kept rows' rates. `WHOLE` is the plain
    /// entry's word that `rows` are the kept rows: its walk sums that mean
    /// ([`Self::walk`]), and the front entry folds it over the kept rows
    /// ([`Self::mean_rate`]).
    #[inline(always)]
    fn costs<const WHOLE: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        // One load of the tally: each reporting row's held work is read
        // (released first when its report's sample or the time limit
        // reaches a dispatch), and a row that states a rate is costed where
        // the walk has it in hand, under that load: the load is a reference
        // to the tally as it stood, and no writer waits on it. The pass
        // makes its reads once ahead of the walk, so no row loads the
        // tally's own words. A send of no stated size is priced here, at
        // the stage's mean. A row that states no rate is costed behind the
        // walk, when the mean rate is known, and a row without a report
        // after the peer baseline is. No allocation.
        let mut walked = Walked::default();
        if self.sent.limited() {
            let pass = self.sent.pass(facts);
            let sends = pass.rows();
            self.walk_and_reconcile::<WHOLE>(
                facts,
                candidates,
                rows,
                kept,
                out,
                load,
                &sends,
                &mut walked,
            );
        } else {
            let pass = self.sent.reads_unlimited();
            let sends = pass.rows();
            self.walk_and_reconcile::<WHOLE>(
                facts,
                candidates,
                rows,
                kept,
                out,
                load,
                &sends,
                &mut walked,
            );
        }
        // The mean rate a row drains at that states none or holds no
        // report: the walk's own sum over the kept rows, in their order, or
        // the fold over the kept rows where fewer rows were handed.
        let mean_of = || {
            if WHOLE {
                walked.mean(self.default_throughput)
            } else {
                self.mean_rate(candidates, kept, load)
            }
        };
        let mut mean = None;
        if let Some(places) = &walked.places {
            let drain = mean_of();
            mean = Some(drain);
            // The rows listed, each of which states no rate, then the
            // rows behind the last one listed where more rows wait than
            // the list holds: each row that waits is costed once.
            for &at in &places[..walked.waits.min(LISTED)] {
                let (slot, i) = (&mut out[at as usize], rows[at as usize]);
                if let Some(r) = load(&candidates[i as usize]) {
                    *slot = self.wait_of(r, *slot, drain);
                }
            }
            if walked.waits > LISTED {
                let behind = places[LISTED - 1] as usize + 1;
                for (slot, &i) in out[behind..].iter_mut().zip(&rows[behind..]) {
                    let c = &candidates[i as usize];
                    if c.role != Role::Decode {
                        if let Some(r) = load(c) {
                            if !r.active_kv_invalid && r.live_rate == 0 {
                                *slot = self.wait_of(r, *slot, drain);
                            }
                        }
                    }
                }
            }
        }
        if walked.pending > 0 {
            let fleet_has_loads = walked.pending < out.len().min(rows.len());
            let rate = if fleet_has_loads {
                mean.unwrap_or_else(mean_of)
            } else {
                self.default_throughput
            };
            self.cost_pending(facts, candidates, rows, out, rate, fleet_has_loads);
        }
        // The band of a microsecond of expected wait on the normalized scale:
        // exact for one scorer, additive under several.
        let span = normalize_costs(out);
        if span > 0.0 {
            TieBand((TIE_EPSILON_SECS / span).min(1.0))
        } else {
            TieBand::NORMALIZED
        }
    }
}

impl LeastLoad {
    /// Counts one send in the stage's own count. Out of line: the hook of
    /// a stage over its profile's count returns at once.
    #[inline(never)]
    fn feed(&self, lease: &Lease, target: &Target, side: Side, since_decision_micros: u32) {
        self.sent
            .dispatched(lease, target, side, since_decision_micros, || true);
    }
}

impl Lifecycle for LeastLoad {
    fn on_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        if self.feeds {
            self.feed(lease, target, side, since_decision_micros);
        }
    }

    fn on_membership(&self, change: &Membership<'_>) {
        if self.feeds {
            self.sent.membership(change);
        }
    }

    /// The dispatch, where the stage feeds its own count of sends.
    fn hears(&self) -> EventSet {
        if self.feeds {
            EventSet::NONE.with(EventKind::Dispatched)
        } else {
            EventSet::NONE
        }
    }
}

impl Scorer for LeastLoad {
    fn name(&self) -> &'static str {
        "least-load"
    }

    // Costs by the count in flight and its credits: late ones move the pick.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    /// The rows a rank put in front are costed alone where each holds a
    /// report, and the stage says where one does not
    /// ([`Self::score_front`]).
    fn front_wise(&self) -> bool {
        true
    }

    /// Yes: a row with no report costs the least cost among the rows that
    /// report, and a report with no rate drains at their mean rate.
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

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        self.score_front_with(facts, candidates, kept, asked, out, |c| c.load.as_ref())
    }

    // It costs the rows it is handed by their reports and their counts:
    // no fact of the request ([`RequestFacts::in_flight`] reads a row).
    fn reads_request(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        Needs {
            loads: true,
            ..Needs::default()
        }
    }
}

impl ReadsLoad for LeastLoad {
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        self.costs::<true>(facts, candidates, kept, kept, out, load)
    }

    /// As [`Self::score`], with one word more, of the rows asked. A row
    /// without a report is costed from its reporting peers' baseline, the
    /// least cost among them, which is a pass over every kept row: where
    /// one is asked the stage says that it must be asked whole
    /// ([`ScoreFront::Whole`]), before it costs any. A report without a rate
    /// drains at the kept rows' mean rate: where one is asked that mean is
    /// folded over the kept rows as the plain entry folds it, and where
    /// each row asked reports a rate no other row is read (decode fronts that
    /// price by active KV tokens check kept decode rows for ratio-only peers so
    /// mixed pools match the whole pass). Either way a
    /// row asked costs what it costs among every kept row. Their costs
    /// are spread over their own span and not the pool's, so the front can
    /// tell two of its rows apart where the whole pass cannot, whatever
    /// the rows behind them cost: a difference past the tie's microsecond
    /// stands wherever it is a large enough share of the front's own span
    /// for a profile's sum to hold. A long queue on a row in front widens that
    /// span, as one behind the front widens the pool's. Among every row, a
    /// difference that is a small enough share of the pool's span falls
    /// under the last bit of a profile's sum, and the rows are drawn among.
    fn score_front_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        for &i in asked {
            if load(&candidates[i as usize]).is_none_or(|r| r.active_kv_invalid) {
                return (TieBand::NORMALIZED, ScoreFront::Whole);
            }
        }
        (
            self.costs::<false>(facts, candidates, asked, kept, out, load),
            ScoreFront::Unsaid,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/least_load/tests.rs"]
mod tests;
