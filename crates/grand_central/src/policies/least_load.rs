use std::{cell::Cell, sync::Arc};

use crate::{
    document::spec::{Needs, ProfileSpec},
    engine::{
        decision::Target,
        framework::{ScoreFront, Scorer, TieBand},
        view::{Candidate, DecodeKv, LoadRow, RequestFacts, Role, WorkerId, DECODE_PAGE},
    },
    policies::standard_filters,
    stages::{
        lifecycle::Lifecycle,
        scorers::{band_of, normalize_costs, ReadsLoad, PENDING},
    },
    tracking::{
        dispatch_credit::{DispatchCredit, ReportedSends, SentSettings},
        lease::{EventKind, EventSet, Lease, Membership, Side},
        rank_credit::SentCredit,
    },
};

pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec!["least-load".into()],
        pick: "best".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// Scores a worker by its expected wait: owed token work over its drain rate plus a KV-pressure
/// term, counting the dispatches made since its last report.
#[derive(Debug)]
pub struct LeastLoad {
    pub kv_pressure_weight: f32,
    pub mean_prefill_tokens: u32,
    pub default_throughput: f32,
    sent: Arc<DispatchCredit>,
    /// Whether the count is the stage's own. The stage's hooks feed its
    /// own count. The engine feeds a profile's.
    feeds: bool,
}

#[derive(Clone, Copy)]
struct DeferredDecode {
    at: u32,
    base: f64,
    unaccounted: u64,
    kv_term: f32,
}

thread_local! {
    static COUNT_WAITS: Cell<Vec<(u32, f32)>> = const { Cell::new(Vec::new()) };
    static DECODE_UNACCOUNTED: Cell<Vec<DeferredDecode>> = const { Cell::new(Vec::new()) };
}

/// Size the decode scratch buffers for the original decode pool before a draw or filter narrows it.
#[cfg(feature = "in-process")]
pub(crate) fn reserve_decode_waits(rows: usize) {
    let mut waits = COUNT_WAITS.take();
    waits.reserve(rows);
    COUNT_WAITS.set(waits);
    let mut deferred = DECODE_UNACCOUNTED.take();
    deferred.reserve(rows);
    DECODE_UNACCOUNTED.set(deferred);
}

const LISTED: usize = 32;

/// Share of mean_prefill_tokens charged on Role::Single per reported running request and, where a
/// peer reports, per unreported request in flight: aggregated workers mostly decode while running,
/// whereas newly credited sends are full prefills.
const SINGLE_RUNNING_SHARE: f32 = 0.25;

/// Flat cap on active KV share (~32.3x weight, 4.85 s at default 0.15) so owed
/// work orders saturated workers instead of the pole near 1.0.
const KV_PRESSURE_CLAMP: f32 = 0.97;

#[derive(Default)]
struct Walked {
    pending: usize,
    waits: usize,
    places: Option<[u32; LISTED]>,
    sum: f32,
    stated: u32,
}

impl Walked {
    /// Same sum and fold order as [`LeastLoad::mean_rate`], so the two give one number.
    #[inline(always)]
    fn mean(&self, fallback: f32) -> f32 {
        if self.stated > 0 && self.sum.is_finite() {
            self.sum / self.stated as f32
        } else {
            fallback
        }
    }

    #[cold]
    fn note_pending(&mut self) {
        self.pending += 1;
    }
}

impl LeastLoad {
    /// A stage hears a send at its dispatch, so this count takes a pair's decode at the decode's
    /// dispatch; a profile's count takes it earlier ([`DispatchCredit`]).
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

    /// The dispatches to `worker`, over all its ranks, that no report reflects yet.
    pub fn held(&self, worker: WorkerId) -> usize {
        self.sent.credits().held(worker)
    }

    /// The dispatches to rank `dp_rank` of `worker` that no report reflects yet.
    pub fn held_at(&self, worker: WorkerId, dp_rank: u16) -> usize {
        self.sent.credits().held_at(worker, dp_rank)
    }

    /// Decode stays at 1.0 so reported running decodes and unsized decode bookings stay symmetric.
    #[inline(always)]
    fn running_work_share(role: Role) -> f32 {
        if role == Role::Single {
            SINGLE_RUNNING_SHARE
        } else {
            1.0
        }
    }

    /// Reported decode token work floored by measured active KV.
    #[inline(always)]
    fn decode_reported_work(&self, r: &LoadRow, active: u32) -> f64 {
        let mean = f64::from(self.mean_prefill_tokens);
        let queued = if r.waiting_uncached_tokens > 0 {
            f64::from(r.waiting_uncached_tokens)
        } else {
            f64::from(r.queued) * mean
        };
        (queued + f64::from(r.running) * mean).max(f64::from(active))
    }

    /// Pool-wide decode token work per reported request, floored at `mean_prefill_tokens`.
    #[inline(always)]
    fn decode_unaccounted_mean(&self, work_sum: f64, req_sum: u64) -> f64 {
        let mean = f64::from(self.mean_prefill_tokens);
        if req_sum > 0 && work_sum.is_finite() {
            (work_sum / req_sum as f64).max(mean)
        } else {
            mean
        }
    }

    /// Reported decode token work plus since-poll credit, before unaccounted requests.
    #[inline(always)]
    fn decode_base_work(&self, reported_work: f64, sent: SentCredit) -> f64 {
        reported_work
            + sent.tokens as f64
            + u64::from(sent.unsized_requests) as f64 * f64::from(self.mean_prefill_tokens)
    }

    /// Computes `decode_unaccounted_mean` across `kept` when scoring a smaller front.
    #[inline(never)]
    fn decode_unaccounted_mean_over(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        kv: Option<&DecodeKv<'_>>,
    ) -> f64 {
        let mut work_sum = 0.0f64;
        let mut req_sum = 0u64;
        for &i in kept {
            let c = &candidates[i as usize];
            if let (Some(active), Some(report)) = (Self::decode_tokens(c, kv), load(c)) {
                let reported = u64::from(report.running) + u64::from(report.queued);
                if reported > 0 {
                    work_sum += self.decode_reported_work(report, active);
                    req_sum = req_sum.saturating_add(reported);
                }
            }
        }
        self.decode_unaccounted_mean(work_sum, req_sum)
    }

    #[inline(always)]
    fn owed_row(
        &self,
        r: &LoadRow,
        in_flight: u32,
        sent: SentCredit,
        running_mean: f32,
        active: Option<(u32, f64)>,
    ) -> f32 {
        let reported = u64::from(r.running) + u64::from(r.queued);
        let unaccounted = u64::from(in_flight).saturating_sub(reported + u64::from(sent.requests));
        // A waiting transfer can already occupy KV. Round only after adding
        // credit so a large estimate cannot reverse the order of small queues.
        if let Some((active, unaccounted_mean)) = active {
            let reported_work = self.decode_reported_work(r, active);
            let base = self.decode_base_work(reported_work, sent);
            return (base + unaccounted as f64 * unaccounted_mean) as f32;
        }
        let mean_reqs = unaccounted + u64::from(sent.unsized_requests);
        let (mean_reqs, exact_tokens) = if r.waiting_uncached_tokens > 0 {
            (
                mean_reqs,
                sent.tokens + u64::from(r.waiting_uncached_tokens),
            )
        } else {
            (mean_reqs + u64::from(r.queued), sent.tokens)
        };
        exact_tokens as f32
            + mean_reqs as f32 * self.mean_prefill_tokens as f32
            + r.running as f32 * running_mean
    }

    /// Active KV pressure penalty in seconds, clamped at `KV_PRESSURE_CLAMP`.
    #[inline(always)]
    fn kv_term(&self, r: &LoadRow) -> f32 {
        let k = r.active_kv().clamp(0.0, KV_PRESSURE_CLAMP);
        self.kv_pressure_weight * k / (1.0 - k)
    }

    #[inline(always)]
    fn wait_of(&self, r: &LoadRow, owed: f32, drain: f32) -> f32 {
        owed / drain + self.kv_term(r)
    }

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
                let rate = if Self::uses_default_rate(c.role) {
                    self.default_throughput
                } else {
                    nominal
                };
                *slot = self.unreported_cost(
                    c.role,
                    facts.in_flight(c),
                    rate,
                    fleet_has_loads,
                    peer_baseline,
                );
            }
        }
    }

    fn unreported_cost(
        &self,
        role: Role,
        in_flight: u32,
        nominal: f32,
        fleet_has_loads: bool,
        peer_baseline: f32,
    ) -> f32 {
        if fleet_has_loads {
            peer_baseline
                + in_flight as f32
                    * (self.mean_prefill_tokens as f32 * Self::running_work_share(role))
                    / nominal
        } else {
            in_flight as f32
        }
    }

    /// Decode and Single workers' gen_throughput scales with num_running_reqs, so dividing owed
    /// work by it cancels the running count and pulls traffic onto the busiest worker.
    #[inline(always)]
    fn uses_default_rate(role: Role) -> bool {
        matches!(role, Role::Decode | Role::Single)
    }

    #[inline(always)]
    fn stated_rate(candidate: &Candidate, report: &LoadRow) -> u32 {
        if Self::uses_default_rate(candidate.role) {
            0
        } else {
            report.live_rate
        }
    }

    #[inline(never)]
    fn mean_rate(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> f32 {
        let rate_of = |i: u32| {
            let c = &candidates[i as usize];
            load(c).map_or(0, |r| Self::stated_rate(c, r))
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

    /// The token-work a reporting row owes: its report's queued and running
    /// work plus the credit of the sends since that report.
    #[inline(always)]
    fn owed_of(
        &self,
        facts: &RequestFacts<'_>,
        c: &Candidate,
        r: &LoadRow,
        sends: &impl ReportedSends,
        active: Option<(u32, f64)>,
    ) -> f32 {
        let running_mean = self.mean_prefill_tokens as f32 * Self::running_work_share(c.role);
        self.owed_row(
            r,
            facts.in_flight(c),
            sends.reported(c),
            running_mean,
            active,
        )
    }

    #[inline(always)]
    fn decode_tokens(c: &Candidate, kv: Option<&DecodeKv<'_>>) -> Option<u32> {
        let view = kv?;
        if c.role != Role::Decode {
            return None;
        }
        let i = (c.decode_slot?.get() - 1) as usize;
        Some(view.pages.get(i / DECODE_PAGE)?[i % DECODE_PAGE])
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the walk writes what it met in place, and its answer is the one word more"
    )]
    fn walk<const SUMS: bool, const KV: bool>(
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
        let prefill_mean = self.mean_prefill_tokens as f32;
        let single_mean = prefill_mean * SINGLE_RUNNING_SHARE;
        let mut kv = if KV { facts.decode_kv } else { None };
        // A reporting pair took the shortcut. A smaller whole comparison
        // here has at most one report, so it needs no alternative price.
        let mixed =
            (!SUMS || rows.len() > 2) && kv.is_some_and(|v| !v.covered && !v.pages.is_empty());
        let mut fallback = None;
        let mut deferred = None;
        let (mut decode_work_sum, mut decode_req_sum) = (0.0f64, 0u64);
        for (at, (slot, &i)) in out.iter_mut().zip(rows).enumerate() {
            let c = &candidates[i as usize];
            *slot = match load(c) {
                Some(report) => {
                    let running_mean = if c.role == Role::Single {
                        single_mean
                    } else {
                        prefill_mean
                    };
                    let in_flight = facts.in_flight(c);
                    let sent = sends.reported(c);
                    if let Some(active) = if KV { Self::decode_tokens(c, kv) } else { None } {
                        let reported = u64::from(report.running) + u64::from(report.queued);
                        let unaccounted = u64::from(in_flight)
                            .saturating_sub(reported + u64::from(sent.requests));
                        let reported_work = self.decode_reported_work(report, active);
                        if reported > 0 {
                            decode_work_sum += reported_work;
                            decode_req_sum = decode_req_sum.saturating_add(reported);
                        }
                        let base = self.decode_base_work(reported_work, sent);
                        let wait = if unaccounted > 0 {
                            let pending = deferred.get_or_insert_with(|| DECODE_UNACCOUNTED.take());
                            pending.push(DeferredDecode {
                                at: at as u32,
                                base,
                                unaccounted,
                                kv_term: self.kv_term(report),
                            });
                            0.0
                        } else {
                            self.wait_of(report, base as f32, self.default_throughput)
                        };
                        if mixed {
                            let waits = fallback.get_or_insert_with(|| COUNT_WAITS.take());
                            let count_owed =
                                self.owed_row(report, in_flight, sent, running_mean, None);
                            if unaccounted > 0 || count_owed != base as f32 {
                                let count_wait =
                                    self.wait_of(report, count_owed, self.default_throughput);
                                waits.push((at as u32, count_wait));
                            }
                        }
                        wait
                    } else {
                        if mixed
                            && kv.is_some()
                            && c.role == Role::Decode
                            && c.decode_slot.is_none()
                        {
                            let _ = fallback.get_or_insert_with(|| COUNT_WAITS.take());
                            kv = None;
                        }
                        let owed = self.owed_row(report, in_flight, sent, running_mean, None);
                        if Self::uses_default_rate(c.role) {
                            self.wait_of(report, owed, self.default_throughput)
                        } else if report.live_rate > 0 {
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
                None => {
                    walked.note_pending();
                    PENDING
                }
            };
        }
        if KV {
            if let Some(mut pending) = deferred {
                if kv.is_some() {
                    let unaccounted_mean = if SUMS || rows.len() == kept.len() {
                        self.decode_unaccounted_mean(decode_work_sum, decode_req_sum)
                    } else {
                        self.decode_unaccounted_mean_over(candidates, kept, load, kv)
                    };
                    for row in &pending {
                        let owed = (row.base + row.unaccounted as f64 * unaccounted_mean) as f32;
                        out[row.at as usize] = owed / self.default_throughput + row.kv_term;
                    }
                }
                pending.clear();
                DECODE_UNACCOUNTED.set(pending);
            }
            if let Some(mut waits) = fallback {
                if kv.is_none() {
                    for &(at, wait) in &waits {
                        out[at as usize] = wait;
                    }
                }
                waits.clear();
                COUNT_WAITS.set(waits);
            }
        }
    }

    /// Matches [`normalize_costs`] and [`band_of`] over two costs to the bit.
    #[inline(always)]
    fn normalize_pair(a: f32, b: f32, o0: &mut f32, o1: &mut f32) -> TieBand {
        let (hi, lo, first_wins) = if a < b {
            (b, a, true)
        } else if b < a {
            (a, b, false)
        } else {
            (*o0, *o1) = (1.0, 1.0);
            return TieBand::NORMALIZED;
        };
        let span = hi - lo;
        if span > 0.0 && span.is_finite() {
            (*o0, *o1) = if first_wins { (1.0, 0.0) } else { (0.0, 1.0) };
            band_of(span)
        } else {
            (*o0, *o1) = (1.0, 1.0);
            TieBand::NORMALIZED
        }
    }

    /// Must match [`Self::walk`], its mean-rate fallback ([`Walked::mean`]), [`normalize_costs`]
    /// and [`band_of`] to the bit.
    #[inline(always)]
    fn reported_pair(
        &self,
        facts: &RequestFacts<'_>,
        (c0, c1): (&Candidate, &Candidate),
        (r0, r1): (&LoadRow, &LoadRow),
        sends: &impl ReportedSends,
        (o0, o1): (&mut f32, &mut f32),
    ) -> TieBand {
        let (s0, s1) = (Self::stated_rate(c0, r0), Self::stated_rate(c1, r1));
        let drain = |c: &Candidate, stated: u32, peer: u32| {
            if Self::uses_default_rate(c.role) {
                self.default_throughput
            } else if stated > 0 {
                stated as f32
            } else if peer > 0 {
                peer as f32
            } else {
                self.default_throughput
            }
        };
        let kv = facts
            .decode_kv
            .filter(|_| c0.decode_comparable() && c1.decode_comparable());
        let active0 = Self::decode_tokens(c0, kv);
        let active1 = Self::decode_tokens(c1, kv);
        let (owed0, owed1) = if active0.is_some() || active1.is_some() {
            let mut work_sum = 0.0f64;
            let mut req_sum = 0u64;
            let mut prepare = |c: &Candidate, r: &LoadRow, active: Option<u32>| {
                let sent = sends.reported(c);
                let in_flight = facts.in_flight(c);
                if let Some(active) = active {
                    let reported = u64::from(r.running) + u64::from(r.queued);
                    let reported_work = self.decode_reported_work(r, active);
                    if reported > 0 {
                        work_sum += reported_work;
                        req_sum = req_sum.saturating_add(reported);
                    }
                    let unaccounted =
                        u64::from(in_flight).saturating_sub(reported + u64::from(sent.requests));
                    Ok((self.decode_base_work(reported_work, sent), unaccounted))
                } else {
                    let running_mean =
                        self.mean_prefill_tokens as f32 * Self::running_work_share(c.role);
                    Err(self.owed_row(r, in_flight, sent, running_mean, None))
                }
            };
            let p0 = prepare(c0, r0, active0);
            let p1 = prepare(c1, r1, active1);
            let needs_mean = matches!(p0, Ok((_, u)) if u > 0) || matches!(p1, Ok((_, u)) if u > 0);
            let unaccounted_mean = if needs_mean {
                self.decode_unaccounted_mean(work_sum, req_sum)
            } else {
                0.0
            };
            let finish = |p: Result<(f64, u64), f32>| match p {
                Ok((base, 0)) => base as f32,
                Ok((base, unaccounted)) => (base + unaccounted as f64 * unaccounted_mean) as f32,
                Err(owed) => owed,
            };
            (finish(p0), finish(p1))
        } else {
            (
                self.owed_of(facts, c0, r0, sends, None),
                self.owed_of(facts, c1, r1, sends, None),
            )
        };
        Self::normalize_pair(
            self.wait_of(r0, owed0, drain(c0, s0, s1)),
            self.wait_of(r1, owed1, drain(c1, s1, s0)),
            o0,
            o1,
        )
    }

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
        let mut walked = Walked::default();
        if self.sent.limited() {
            let pass = self.sent.pass(facts);
            let sends = pass.rows();
            if facts.decode_kv.is_some() {
                self.walk::<WHOLE, true>(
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
                self.walk::<WHOLE, false>(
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
        } else {
            let pass = self.sent.reads_unlimited();
            let sends = pass.rows();
            if facts.decode_kv.is_some() {
                self.walk::<WHOLE, true>(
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
                self.walk::<WHOLE, false>(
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
        }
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
                    if !Self::uses_default_rate(c.role) {
                        if let Some(r) = load(c) {
                            if r.live_rate == 0 {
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
        band_of(normalize_costs(out))
    }
}

impl LeastLoad {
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

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn front_wise(&self) -> bool {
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
        if let (&[i0, i1], [o0, o1]) = (kept, &mut *out) {
            let pair = (&candidates[i0 as usize], &candidates[i1 as usize]);
            match (load(pair.0), load(pair.1)) {
                (None, None) => {
                    return Self::normalize_pair(
                        facts.in_flight(pair.0) as f32,
                        facts.in_flight(pair.1) as f32,
                        o0,
                        o1,
                    );
                }
                (Some(r0), Some(r1)) => {
                    return if self.sent.limited() {
                        let pass = self.sent.pass(facts);
                        let sends = pass.rows();
                        self.reported_pair(facts, pair, (r0, r1), &sends, (o0, o1))
                    } else {
                        let pass = self.sent.reads_unlimited();
                        let sends = pass.rows();
                        self.reported_pair(facts, pair, (r0, r1), &sends, (o0, o1))
                    };
                }
                _ => {}
            }
        }
        self.costs::<true>(facts, candidates, kept, kept, out, load)
    }

    fn score_front_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        // The front must preserve the whole ordering. A mixed snapshot
        // cannot certify the reports behind a measured decoder in front.
        let mixed = asked.len() < kept.len() && facts.decode_kv.is_some_and(|v| !v.covered);
        for &i in asked {
            let row = &candidates[i as usize];
            if load(row).is_none()
                || (mixed && row.role == Role::Decode && row.decode_slot.is_some())
            {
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
