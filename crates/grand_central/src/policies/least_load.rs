use std::{cell::Cell, sync::Arc};

#[cfg(feature = "in-process")]
use smg_worker::load::state::{DecodeActiveKvMean, DecodeSlot};

#[cfg(feature = "in-process")]
use crate::engine::view::Phase;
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
        scorers::{band_of, normalize_costs, PENDING},
    },
    tracking::{
        dispatch_credit::{DispatchCredit, ReportedSends, SentSettings},
        lease::{EventKind, EventSet, Lease, Membership, Side},
        rank_credit::{RankCredit, SentCredit},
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

/// Costs at the prefill floor and their slopes as the price per booking rises.
/// The net bookings exclude dispatches already charged at their own size.
struct DecodeWork {
    floor: f64,
    queue: f64,
    bookings: f64,
    net: u32,
    unaccounted: u32,
}

impl DecodeWork {
    /// The queue and booking estimates overlap. Charge the larger, bounded by the cost
    /// with every unaccounted transfer already in KV and the cost with none in KV.
    #[inline(always)]
    fn owed(&self, extra: u32) -> f32 {
        if self.unaccounted == 0 || extra == 0 {
            return self.floor as f32;
        }
        let added = f64::from(self.unaccounted) * f64::from(extra);
        let booked = self.bookings + f64::from(self.net) * f64::from(extra);
        (self.queue + added)
            .max(booked)
            .max(self.floor)
            .min(self.floor + added) as f32
    }
}

enum DeferredWait {
    Count(u32, f32),
    #[cfg(feature = "in-process")]
    Scoped {
        at: u32,
        work: DecodeWork,
        pressure: f32,
    },
}

thread_local! {
    static DECODE_WAITS: Cell<Vec<DeferredWait>> = const { Cell::new(Vec::new()) };
}

/// A row defers at most one price, even with partial coverage and a narrowed pool.
#[cfg(feature = "in-process")]
pub(crate) fn reserve_decode_waits(rows: usize) {
    let mut waits = DECODE_WAITS.take();
    waits.reserve(rows);
    DECODE_WAITS.set(waits);
}

const LISTED: usize = 32;

/// Share of mean_prefill_tokens charged on Role::Single per reported running request and, where a
/// peer reports, per unreported request in flight: aggregated workers mostly decode while running,
/// whereas newly credited sends are full prefills.
const SINGLE_RUNNING_SHARE: f32 = 0.25;

/// Flat cap on active KV share (~32.3x weight, 4.85 s at default 0.15) so owed
/// work orders saturated workers instead of the pole near 1.0.
const KV_PRESSURE_CLAMP: f32 = 0.97;
/// Floor on a drain rate in tokens a second: owed work under ~3.4e26 tokens over it stays finite.
const MIN_EFFECTIVE_THROUGHPUT: f32 = 1e-12;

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
        #[cfg(feature = "in-process")]
        sent.count_ended();
        Self {
            kv_pressure_weight: if kv_pressure_weight.is_finite() && kv_pressure_weight > 0.0 {
                kv_pressure_weight
            } else {
                0.0
            },
            mean_prefill_tokens: mean_prefill_tokens.max(1),
            default_throughput: if default_throughput.is_finite() && default_throughput > 0.0 {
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

    #[inline(always)]
    fn decode_base_reported(&self, r: &LoadRow) -> f64 {
        let mean = f64::from(self.mean_prefill_tokens);
        let queued = if r.waiting_uncached_tokens > 0 {
            f64::from(r.waiting_uncached_tokens)
        } else {
            f64::from(r.queued) * mean
        };
        queued + f64::from(r.running) * mean
    }

    /// Compute all three prices from one dispatch observation. The pool mean can arrive later.
    #[inline(always)]
    fn decode_work(
        &self,
        r: &LoadRow,
        in_flight: u32,
        sent: SentCredit,
        active: u32,
    ) -> DecodeWork {
        let net = in_flight.saturating_sub(sent.requests);
        let unaccounted = net.saturating_sub(r.running).saturating_sub(r.queued);
        let mean = f64::from(self.mean_prefill_tokens);
        let base = self.decode_base_reported(r);
        let credited =
            |work: f64| work + sent.tokens as f64 + f64::from(sent.unsized_requests) * mean;
        let minimum = f64::from(unaccounted) * mean;
        DecodeWork {
            floor: credited(base.max(f64::from(active))) + minimum,
            queue: credited(base) + minimum,
            bookings: credited(0.0) + f64::from(net) * mean,
            net,
            unaccounted,
        }
    }

    #[inline(always)]
    fn kv_term(&self, r: &LoadRow) -> f32 {
        let k = r.active_kv().clamp(0.0, KV_PRESSURE_CLAMP);
        self.kv_pressure_weight * k / (1.0 - k)
    }

    #[inline(always)]
    fn owed_row(
        &self,
        r: &LoadRow,
        in_flight: u32,
        sent: SentCredit,
        running_mean: f32,
        active: Option<(u32, u32)>,
    ) -> f32 {
        if let Some((active, pool_mean)) = active {
            let work = self.decode_work(r, in_flight, sent, active);
            return work.owed(pool_mean.saturating_sub(self.mean_prefill_tokens));
        }
        let reported = u64::from(r.running) + u64::from(r.queued);
        let unaccounted = u64::from(in_flight).saturating_sub(reported + u64::from(sent.requests));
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

    #[inline(always)]
    fn safe_drain(rate: f32) -> f32 {
        rate.max(MIN_EFFECTIVE_THROUGHPUT)
    }

    #[inline(always)]
    fn wait_of(&self, r: &LoadRow, owed: f32, drain: f32) -> f32 {
        owed / Self::safe_drain(drain) + self.kv_term(r)
    }

    #[inline(never)]
    fn unread_owed(
        &self,
        (c, r): (&Candidate, &LoadRow),
        in_flight: u32,
        entry: Option<(&RankCredit, u64)>,
        (stated, lead_us): (u32, u32),
        mean: f32,
    ) -> f32 {
        let (s, prev_t, prev_u) = match entry {
            None => (SentCredit::default(), 0, 0),
            Some((since, at)) => {
                let (sampled, delay) = (c.load_sampled_at_micros, self.sent.report_delay_micros);
                let hi = sampled.saturating_add(u64::from(lead_us));
                let hi = u64::from(sampled != 0) * hi.saturating_sub(delay).max(at);
                since.partition_unread(at, hi, delay > 0)
            }
        };
        let m = u64::from(self.mean_prefill_tokens);
        let q = u64::from(r.waiting_uncached_tokens);
        let q = q.max(u64::from(q == 0) * u64::from(r.queued) * m);
        let tok = |t: u64, u: u32| t.saturating_add(u64::from(u).saturating_mul(m));
        let work = u64::from(stated)
            .max(q)
            .max(tok(prev_t, prev_u))
            .saturating_add(tok(s.tokens - prev_t, s.unsized_requests - prev_u));
        let seen = u64::from(r.running) + u64::from(r.queued) + u64::from(s.requests);
        let extra = u64::from(in_flight).saturating_sub(seen)
            + u64::from(c.role == Role::Single) * u64::from(r.running);
        work as f32 + extra as f32 * mean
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
                    / Self::safe_drain(nominal)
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
    fn mean_rate(&self, candidates: &[Candidate], kept: &[u32]) -> f32 {
        let rate_of = |i: u32| {
            let c = &candidates[i as usize];
            c.load.as_ref().map_or(0, |r| Self::stated_rate(c, r))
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

    /// A measured decoder keeps its KV price. Only count-based prices can deduct ended requests.
    #[inline(always)]
    fn owed_for<const ESTIMATES: bool>(
        &self,
        facts: &RequestFacts<'_>,
        (c, r): (&Candidate, &LoadRow),
        entry: Option<(&RankCredit, u64)>,
        mean: f32,
        active: Option<(u32, u32)>,
        unread: Option<(u32, u32)>,
    ) -> Result<f32, f32> {
        if let Some(u) = unread.filter(|_| ESTIMATES) {
            if let Some((since, at)) = entry.filter(|(s, at)| s.reaches(*at)) {
                if let Some(owed) = self.reached(facts, (c, r), since, at, Some(u)) {
                    return Err(owed);
                }
            }
            return Ok(self.unread_owed((c, r), facts.in_flight(c), entry, u, mean));
        }
        let sent = if active.is_some() {
            entry.map_or_else(SentCredit::default, |(since, at)| since.sent_through(at))
        } else if let Some((since, at)) = entry {
            if since.reaches(at) {
                if let Some(owed) = self.reached(facts, (c, r), since, at, None) {
                    return Err(owed);
                }
            }
            if ESTIMATES && r.lone_estimate_lead_ms != 0 {
                self.sent_beside(c, r, since, at)
            } else {
                since.sent_now()
            }
        } else {
            SentCredit::default()
        };
        Ok(self.owed_row(r, facts.in_flight(c), sent, mean, active))
    }

    #[cold]
    #[inline(never)]
    fn reached(
        &self,
        facts: &RequestFacts<'_>,
        (c, r): (&Candidate, &LoadRow),
        since: &RankCredit,
        at: u64,
        unread: Option<(u32, u32)>,
    ) -> Option<f32> {
        let ended = since.release_counting(at, c.load_publication, self.sent.report_delay_micros);
        if ended == 0 || !Self::uses_default_rate(c.role) {
            return None;
        }
        let (in_flight, sent) = (facts.in_flight(c), self.sent_beside(c, r, since, at));
        // Deducting past the report's and sends' excess over `in_flight` would move a running
        // request (priced at its share) into `owed_row`'s unaccounted floor (priced whole).
        let cap = (u64::from(r.running) + u64::from(r.queued) + u64::from(sent.requests))
            .saturating_sub(u64::from(in_flight));
        let (drop_run, drop_q) = if c.role == Role::Decode && r.waiting_uncached_tokens == 0 {
            let e = u64::from(ended).min(cap) as u32;
            (e.saturating_sub(r.queued), e.min(r.queued))
        } else {
            (u64::from(ended.saturating_sub(r.queued)).min(cap) as u32, 0)
        };
        let less = LoadRow {
            running: r.running.saturating_sub(drop_run),
            queued: r.queued - drop_q,
            ..*r
        };
        let mean = self.mean_prefill_tokens as f32 * Self::running_work_share(c.role);
        if let Some(u) = unread {
            return Some(self.unread_owed((c, &less), in_flight, Some((since, at)), u, mean));
        }
        Some(self.owed_row(&less, in_flight, sent, mean, None))
    }

    /// The sends that a row's report does not hold. A token that an estimate of the row's only rank
    /// holds too is owed by the estimate alone.
    ///
    /// A send of no stated size is shared by its text and priced by the mean, so a row with one
    /// keeps its whole sum.
    #[cold]
    #[inline(never)]
    fn sent_beside(&self, c: &Candidate, r: &LoadRow, since: &RankCredit, at: u64) -> SentCredit {
        let sampled_at = c.load_sampled_at_micros;
        // A report older than the clock reads 0, which is no date to count from.
        if r.lone_estimate_lead_ms != 0 && sampled_at != 0 {
            let delay = self.sent.report_delay_micros;
            let arrived_at = sampled_at + u64::from(r.lone_estimate_lead_ms) * 1_000;
            let (counts, shared, unsized_sends) = since.counts_reconciling_single(
                at,
                arrived_at.saturating_sub(delay).max(at),
                r.waiting_uncached_tokens.into(),
                delay > 0,
            );
            if shared != 0 && unsized_sends == 0 {
                return SentCredit {
                    requests: counts.requests,
                    tokens: counts.tokens - shared,
                    unsized_requests: 0,
                };
            }
        }
        since.sent_now()
    }

    /// `ESTIMATES`: a row may hold an estimate. Without it no row is asked, since one more test a
    /// row costs this loop more than 1 %.
    #[inline(never)]
    fn walk<const SUMS: bool, const KV: bool, const ESTIMATES: bool, const FAST_U: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        out: &mut [f32],
        sends: &impl ReportedSends,
        walked: &mut Walked,
    ) {
        let prefill_mean = self.mean_prefill_tokens as f32;
        let single_mean = prefill_mean * SINGLE_RUNNING_SHARE;
        let mut kv = (KV && !FAST_U).then(|| facts.decode_kv()).flatten();
        #[cfg(feature = "in-process")]
        let scoped_mean = SUMS && kv.is_some_and(|v| v.pool_rows as usize != rows.len());
        #[cfg(feature = "in-process")]
        let mut accum = DecodeActiveKvMean::default();
        // A reporting pair took the shortcut. A smaller whole comparison
        // here has at most one report, so it needs no alternative price.
        let mixed = (!SUMS || rows.len() > 2) && kv.is_some_and(|v| !v.covered);
        let mut deferred = None;
        #[cfg(feature = "in-process")]
        let mut unread_on = (KV && matches!(facts.phase, Phase::Single | Phase::Prefill))
            .then(|| facts.decode_kv?.unread)
            .flatten();
        #[cfg(feature = "in-process")]
        let mut used_u = false;
        for (at, (slot, &i)) in out.iter_mut().zip(rows).enumerate() {
            let c = &candidates[i as usize];
            *slot = match c.load.as_ref() {
                Some(report) => 'row: {
                    #[cfg(feature = "in-process")]
                    let unread = if let Some((t, cov)) =
                        unread_on.filter(|_| matches!(c.role, Role::Single | Role::Prefill))
                    {
                        let u = c.decode_slot.and_then(|s| t.get_slot(s));
                        if !FAST_U && u.is_none() && !cov && used_u && (!SUMS || rows.len() > 2) {
                            *walked = Walked::default();
                            return self.walk::<SUMS, false, ESTIMATES, false>(
                                facts, candidates, rows, out, sends, walked,
                            );
                        }
                        unread_on = unread_on.filter(|_| FAST_U || u.is_some());
                        used_u |= !FAST_U && u.is_some();
                        u
                    } else {
                        None
                    };
                    #[cfg(not(feature = "in-process"))]
                    let unread = None;
                    let running_mean = if c.role == Role::Single {
                        single_mean
                    } else {
                        prefill_mean
                    };
                    let entry = sends.entry(c);
                    let row = (c, report);
                    let price = |active| {
                        self.owed_for::<ESTIMATES>(facts, row, entry, running_mean, active, unread)
                    };
                    let active = kv.filter(|_| c.role == Role::Decode).and_then(|view| {
                        let slot = c.decode_slot?;
                        #[cfg(feature = "in-process")]
                        if scoped_mean {
                            let cell = view.slot(slot)?;
                            accum.record_slot(cell);
                            return Some((cell.active_tokens(), 0));
                        }
                        Some((view.slot_tokens(slot)?, view.mean_active_tokens))
                    });
                    let owed = match active {
                        #[cfg(feature = "in-process")]
                        Some((tokens, _)) if scoped_mean => {
                            let sent = entry.map_or_else(SentCredit::default, |(since, at)| {
                                since.sent_through(at)
                            });
                            let work = self.decode_work(report, facts.in_flight(c), sent, tokens);
                            if work.unaccounted > 0 {
                                let waits = deferred.get_or_insert_with(|| DECODE_WAITS.take());
                                waits.push(DeferredWait::Scoped {
                                    at: at as u32,
                                    work,
                                    pressure: self.kv_term(report),
                                });
                                // If a later report rules out KV, the count price already stands.
                                if mixed {
                                    let base = price(None).unwrap_or_else(|owed| owed);
                                    break 'row self.wait_of(report, base, self.default_throughput);
                                }
                                break 'row 0.0;
                            }
                            work.floor as f32
                        }
                        _ => match price(active) {
                            Ok(owed) => owed,
                            Err(owed) => {
                                if mixed && c.role == Role::Decode && c.decode_slot.is_none() {
                                    kv = None;
                                }
                                break 'row self.wait_of(report, owed, self.default_throughput);
                            }
                        },
                    };
                    if mixed && kv.is_some() && c.role == Role::Decode {
                        let waits = deferred.get_or_insert_with(|| DECODE_WAITS.take());
                        if c.decode_slot.is_none() {
                            kv = None;
                        } else {
                            let base = price(None).unwrap_or_else(|owed| owed);
                            if base != owed {
                                let wait = self.wait_of(report, base, self.default_throughput);
                                waits.push(DeferredWait::Count(at as u32, wait));
                            }
                        }
                    }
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
                None => {
                    walked.note_pending();
                    PENDING
                }
            };
        }
        if let Some(mut waits) = deferred {
            #[cfg(feature = "in-process")]
            let extra = accum
                .mean_active_tokens()
                .saturating_sub(self.mean_prefill_tokens);
            for wait in waits.drain(..) {
                match wait {
                    DeferredWait::Count(at, wait) if kv.is_none() => out[at as usize] = wait,
                    #[cfg(feature = "in-process")]
                    DeferredWait::Scoped { at, work, pressure } if kv.is_some() => {
                        out[at as usize] =
                            work.owed(extra) / Self::safe_drain(self.default_throughput) + pressure;
                    }
                    _ => {}
                }
            }
            DECODE_WAITS.set(waits);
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
        let estimated = r0.lone_estimate_lead_ms | r1.lone_estimate_lead_ms != 0;
        if facts.decode_kv.is_some() || estimated {
            return self.reported_pair_rare(facts, (c0, c1), (r0, r1), sends, (o0, o1));
        }
        let kv = (None, None, 0);
        self.reported_pair_with::<false>(facts, (c0, c1), (r0, r1), sends, kv, (o0, o1))
    }

    /// [`Self::reported_pair`] beside a decode KV measure, an estimate, or unread prompts.
    #[inline(never)]
    fn reported_pair_rare(
        &self,
        facts: &RequestFacts<'_>,
        (c0, c1): (&Candidate, &Candidate),
        (r0, r1): (&LoadRow, &LoadRow),
        sends: &impl ReportedSends,
        (o0, o1): (&mut f32, &mut f32),
    ) -> TieBand {
        let decode_slot = |c: &Candidate| c.decode_slot.filter(|_| c.role == Role::Decode);
        let comparable = c0.decode_comparable() && c1.decode_comparable();
        let kv = match facts.decode_kv().filter(|_| comparable) {
            #[cfg(feature = "in-process")]
            Some(view) if view.pool_rows != 2 => {
                let s0 = decode_slot(c0).and_then(|slot| view.slot(slot));
                let s1 = decode_slot(c1).and_then(|slot| view.slot(slot));
                let mut accum = DecodeActiveKvMean::default();
                if let Some(cell) = s0 {
                    accum.record_slot(cell);
                }
                if let Some(cell) = s1 {
                    accum.record_slot(cell);
                }
                (
                    s0.map(DecodeSlot::active_tokens),
                    s1.map(DecodeSlot::active_tokens),
                    accum.mean_active_tokens(),
                )
            }
            Some(view) => (
                decode_slot(c0).and_then(|slot| view.slot_tokens(slot)),
                decode_slot(c1).and_then(|slot| view.slot_tokens(slot)),
                view.mean_active_tokens,
            ),
            None => (None, None, 0),
        };
        self.reported_pair_with::<true>(facts, (c0, c1), (r0, r1), sends, kv, (o0, o1))
    }

    #[inline(always)]
    fn reported_pair_with<const ESTIMATES: bool>(
        &self,
        facts: &RequestFacts<'_>,
        (c0, c1): (&Candidate, &Candidate),
        (r0, r1): (&LoadRow, &LoadRow),
        sends: &impl ReportedSends,
        (a0, a1, pool_mean): (Option<u32>, Option<u32>, u32),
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
        let (u0, u1) = ESTIMATES
            .then(|| facts.unread_at(c0).zip(facts.unread_at(c1)))
            .flatten()
            .unzip();
        let owed = |c: &Candidate, r, active_tokens: Option<u32>, u: Option<(u32, u32)>| {
            let running_mean = self.mean_prefill_tokens as f32 * Self::running_work_share(c.role);
            self.owed_for::<ESTIMATES>(
                facts,
                (c, r),
                sends.entry(c),
                running_mean,
                active_tokens.map(|tokens| (tokens, pool_mean)),
                u,
            )
            .unwrap_or_else(|owed| owed)
        };
        Self::normalize_pair(
            self.wait_of(r0, owed(c0, r0, a0, u0), drain(c0, s0, s1)),
            self.wait_of(r1, owed(c1, r1, a1, u1), drain(c1, s1, s0)),
            o0,
            o1,
        )
    }

    #[inline(never)]
    fn walk_kv<const W: bool>(
        &self,
        (f, c, r): (&RequestFacts<'_>, &[Candidate], &[u32]),
        (o, s, w): (&mut [f32], &impl ReportedSends, &mut Walked),
    ) {
        #[cfg(feature = "in-process")]
        if matches!(f.phase, Phase::Single | Phase::Prefill)
            && f.decode_kv
                .is_some_and(|v| v.pages.is_empty() && v.unread.is_some_and(|(_, c)| c))
        {
            return self.walk::<W, true, true, true>(f, c, r, o, s, w);
        }
        self.walk::<W, true, true, false>(f, c, r, o, s, w);
    }

    #[inline(always)]
    fn costs<const WHOLE: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let mut walked = Walked::default();
        let (c, r, o, w) = (candidates, rows, &mut *out, &mut walked);
        if self.sent.limited() {
            let pass = self.sent.pass(facts);
            let sends = pass.rows();
            if facts.decode_kv.is_some() {
                self.walk_kv::<WHOLE>((facts, c, r), (o, &sends, w));
            } else if facts.estimates {
                self.walk::<WHOLE, false, true, false>(facts, c, r, o, &sends, w);
            } else {
                self.walk::<WHOLE, false, false, false>(facts, c, r, o, &sends, w);
            }
        } else {
            let pass = self.sent.reads_unlimited();
            let sends = pass.rows();
            if facts.decode_kv.is_some() {
                self.walk_kv::<WHOLE>((facts, c, r), (o, &sends, w));
            } else if facts.estimates {
                self.walk::<WHOLE, false, true, false>(facts, c, r, o, &sends, w);
            } else {
                self.walk::<WHOLE, false, false, false>(facts, c, r, o, &sends, w);
            }
        }
        let mean_of = || {
            if WHOLE {
                walked.mean(self.default_throughput)
            } else {
                self.mean_rate(candidates, kept)
            }
        };
        let mut mean = None;
        if let Some(places) = &walked.places {
            let drain = mean_of();
            mean = Some(drain);
            for &at in &places[..walked.waits.min(LISTED)] {
                let (slot, i) = (&mut out[at as usize], rows[at as usize]);
                if let Some(r) = candidates[i as usize].load.as_ref() {
                    *slot = self.wait_of(r, *slot, drain);
                }
            }
            if walked.waits > LISTED {
                let behind = places[LISTED - 1] as usize + 1;
                for (slot, &i) in out[behind..].iter_mut().zip(&rows[behind..]) {
                    let c = &candidates[i as usize];
                    if !Self::uses_default_rate(c.role) {
                        if let Some(r) = c.load.as_ref() {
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

    fn reads_request(&self) -> bool {
        false
    }

    fn needs(&self) -> Needs {
        Needs {
            loads: true,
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
        if let (&[i0, i1], [o0, o1]) = (kept, &mut *out) {
            let pair = (&candidates[i0 as usize], &candidates[i1 as usize]);
            match (pair.0.load.as_ref(), pair.1.load.as_ref()) {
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
        self.costs::<true>(facts, candidates, kept, kept, out)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        // The front must preserve the whole ordering. A mixed snapshot
        // cannot certify the reports behind a measured decoder in front.
        let mixed = asked.len() < kept.len() && facts.decode_kv().is_some_and(|v| !v.covered);
        #[cfg(feature = "in-process")]
        let u = facts.decode_kv.and_then(|v| v.unread);
        #[cfg(feature = "in-process")]
        let mixed_u = asked.len() < kept.len() && u.is_some_and(|(_, c)| !c);
        #[cfg(feature = "in-process")]
        let scoped = facts
            .decode_kv()
            .is_some_and(|v| v.pool_rows as usize != kept.len());
        #[cfg(not(feature = "in-process"))]
        let scoped = false;
        for &i in asked {
            let row = &candidates[i as usize];
            let Some(report) = row.load.as_ref() else {
                return (TieBand::NORMALIZED, ScoreFront::Whole);
            };
            #[cfg(feature = "in-process")]
            if mixed_u && facts.unread_at(row).is_some() {
                return (TieBand::NORMALIZED, ScoreFront::Whole);
            }
            if row.role == Role::Decode && row.decode_slot.is_some() {
                if mixed {
                    return (TieBand::NORMALIZED, ScoreFront::Whole);
                }
                if scoped
                    && asked.len() < kept.len()
                    && u64::from(facts.in_flight(row))
                        > u64::from(report.running) + u64::from(report.queued)
                {
                    return (TieBand::NORMALIZED, ScoreFront::Whole);
                }
            }
        }
        #[cfg(feature = "in-process")]
        if scoped && asked.len() == kept.len() {
            return (
                self.score(facts, candidates, asked, out),
                ScoreFront::Unsaid,
            );
        }
        (
            self.costs::<false>(facts, candidates, asked, kept, out),
            ScoreFront::Unsaid,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/least_load/tests.rs"]
mod tests;
