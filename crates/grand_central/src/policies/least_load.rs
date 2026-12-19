//! The `least_load` policy: how it is composed, and its scorer, the expected
//! wait.
//!
//! `power_of_two` and `cache_aware` name the scorer too, by its stage name
//! `least-load`.
//!
//! Most of the scorer's mechanism is the credit of the sends since a worker's
//! last report. That credit is shared code in `tracking`: `RankCredit` and
//! the sent record.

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

thread_local! {
    /// Positions and count-based waits only. Reuse the deciding thread's
    /// scratch when a later report could turn off the floor.
    static COUNT_WAITS: Cell<Vec<(u32, f32)>> = const { Cell::new(Vec::new()) };
    /// The rows a walk met that count ended requests ([`Walked::note_ended`]): scratch too.
    static ENDED: Cell<Vec<(u32, u32, SentCredit)>> = const { Cell::new(Vec::new()) };
}

/// Size the fallback for the original decode pool before a draw or filter
/// narrows it. The same pool can have mixed coverage on the next report.
#[cfg(feature = "in-process")]
pub(crate) fn reserve_decode_waits(rows: usize) {
    let mut waits = COUNT_WAITS.take();
    waits.reserve(rows);
    COUNT_WAITS.set(waits);
}

/// The rows that wait which a walk lists by their places ([`Walked`]): the
/// stage costs those with no scan of the rows between them.
const LISTED: usize = 32;

/// Share of `mean_prefill_tokens` charged on `Role::Single` for each reported
/// running request and, when a peer reports, each unreported in-flight request.
///
/// Aggregated workers mostly decode while running, whereas newly credited sends
/// are full prefills. Trade-off: after a newer report releases a long prompt's
/// credit, a request still mid-chunked-prefill also gets this share because
/// `LoadRow` carries no in-progress prefill tokens.
const SINGLE_RUNNING_SHARE: f32 = 0.25;

/// Flat cap on active KV share (~32.3x weight, 4.85 s at default 0.15) so owed
/// work orders saturated workers instead of the pole near 1.0.
const KV_PRESSURE_CLAMP: f32 = 0.97;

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
    /// handed, in the rows' order. `None` where no row waits.
    places: Option<[u32; LISTED]>,
    /// The sum and count of the rates the rows state, in the rows' order: the
    /// plain entry's walk keeps them, the front entry's leaves both at zero.
    sum: f32,
    stated: u32,
    /// Whether a row counts ended requests: the walk prices each such row again behind its loop.
    ended: bool,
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

    /// Counts a row that holds no report. Cold, so the walk's loop is laid
    /// out for the rows that report: part of what keeps that loop free of
    /// spills ([`LeastLoad::walk`]).
    #[cold]
    fn note_pending(&mut self) {
        self.pending += 1;
    }

    /// Notes the row at `at`, which counts `ended` requests as ended, and the sends read of it.
    #[cold]
    fn note_ended(&mut self, at: usize, ended: u32, sent: &SentCredit) {
        let mut noted = ENDED.take();
        // A walk's first note starts the list: one that unwound ahead of its pricing left some.
        if !std::mem::replace(&mut self.ended, true) {
            noted.clear();
        }
        noted.push((at as u32, ended, *sent));
        ENDED.set(noted);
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
        sent.track_completions();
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

    /// Share of `mean_prefill_tokens` charged for running and unreported in-flight work.
    ///
    /// Scoped to `Role::Single`; `Role::Decode` stays at `1.0` so reported
    /// running decodes and unsized decode bookings remain symmetric.
    #[inline(always)]
    fn running_work_share(role: Role) -> f32 {
        if role == Role::Single {
            SINGLE_RUNNING_SHARE
        } else {
            1.0
        }
    }

    /// The token-work a reporting candidate owes from its report, host
    /// in-flight count and since-report sends.
    #[inline(always)]
    fn owed_row(
        &self,
        r: &LoadRow,
        in_flight: u32,
        sent: SentCredit,
        running_mean: f32,
        active: Option<u32>,
    ) -> f32 {
        let reported = u64::from(r.running) + u64::from(r.queued);
        let unaccounted = u64::from(in_flight).saturating_sub(reported + u64::from(sent.requests));
        let mean_reqs = unaccounted + u64::from(sent.unsized_requests);
        // A waiting transfer can already occupy KV. Round only after adding
        // credit so a large estimate cannot reverse the order of small queues.
        if let Some(active) = active {
            let mean = f64::from(self.mean_prefill_tokens);
            let queued = if r.waiting_uncached_tokens > 0 {
                f64::from(r.waiting_uncached_tokens)
            } else {
                f64::from(r.queued) * mean
            };
            let work = (queued + f64::from(r.running) * mean).max(f64::from(active));
            return (work + sent.tokens as f64 + mean_reqs as f64 * mean) as f32;
        }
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

    /// `r` less the `ended` requests its host sent that finished since its sample: they leave the
    /// running count behind the queued ones, which may have taken their places, and the active
    /// KV share in proportion. A row that waits for the mean rate keeps the share it reports.
    #[cold]
    fn less_ended(r: &LoadRow, ended: u32, role: Role) -> LoadRow {
        let gone = ended.saturating_sub(r.queued).min(r.running);
        let mut row = *r;
        row.running -= gone;
        if gone != 0 && (Self::uses_default_rate(role) || r.live_rate > 0) {
            let kept = u64::from(r.active_kv_permille) * u64::from(row.running);
            row.active_kv_permille = (kept / u64::from(r.running)) as u16;
        }
        row
    }

    /// Prices again each row the walk noted ([`Walked::note_ended`]), by its report less the
    /// requests that ended since: at the walk's rate, or as owed work where it waits for the mean.
    #[cold]
    #[inline(never)]
    fn price_ended(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        rows: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        kv: Option<&DecodeKv<'_>>,
    ) {
        let mut noted = ENDED.take();
        for &(at, ended, sent) in &noted {
            let c = &candidates[rows[at as usize] as usize];
            let Some(report) = load(c) else { continue };
            let report = Self::less_ended(report, ended, c.role);
            let running_mean = self.mean_prefill_tokens as f32 * Self::running_work_share(c.role);
            let active = Self::decode_tokens(c, kv);
            let owed = self.owed_row(&report, facts.in_flight(c), sent, running_mean, active);
            out[at as usize] = if Self::uses_default_rate(c.role) {
                self.wait_of(&report, owed, self.default_throughput)
            } else if report.live_rate > 0 {
                self.wait_of(&report, owed, report.live_rate as f32)
            } else {
                owed
            };
        }
        noted.clear();
        ENDED.set(noted);
    }

    /// The expected wait of a reporting candidate that owes `owed`
    /// token-work ([`Self::owed_row`]): that work over the drain rate, plus
    /// the convex KV-pressure barrier over the running requests' share of
    /// the cache (a full but reclaimable prefix cache is no pressure).
    #[inline(always)]
    fn wait_of(&self, r: &LoadRow, owed: f32, drain: f32) -> f32 {
        let k = r.active_kv().clamp(0.0, KV_PRESSURE_CLAMP);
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

    /// The cost of a candidate without a report: the reporting peers' baseline
    /// plus its in-flight work, or the in-flight count alone when no peer
    /// reports.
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

    /// Whether `role` drains at `default_throughput` rather than `LoadRow.live_rate`.
    ///
    /// Both decode and aggregated (`Single`) workers run requests concurrently in a
    /// batch, so their reported `gen_throughput` scales roughly linearly with
    /// `num_running_reqs` (and drops during prefill-heavy intervals on aggregated
    /// workers). Dividing owed work by `gen_throughput` cancels the running count
    /// and pulls traffic onto the busiest worker. Done here so `LoadRow.live_rate`
    /// stays as reported for plugins.
    #[inline(always)]
    fn uses_default_rate(role: Role) -> bool {
        matches!(role, Role::Decode | Role::Single)
    }

    /// The rate a reporting candidate contributes to the pool's mean rate:
    /// `0` for decode and single (aggregated) workers (live `gen_throughput`
    /// scales with `num_running_reqs` and is not a fixed drain rate), and
    /// `report.live_rate` for prefill and encode roles.
    #[inline(always)]
    fn stated_rate(candidate: &Candidate, report: &LoadRow) -> u32 {
        if Self::uses_default_rate(candidate.role) {
            0
        } else {
            report.live_rate
        }
    }

    /// The mean rate of the kept rows that report one, which a report
    /// without a rate drains at: the default where none reports one. Only
    /// the front entry asks it; the plain entry's walk sums these rates
    /// itself ([`Walked`]). Out of line and not cold: the pass that never
    /// asks it holds none of it, and one that asks it is built for speed.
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

    /// The expected wait of a reporting row that drains at `drain`: by its report less the
    /// requests that ended since ([`Self::less_ended`]), plus the credit of the sends since it.
    #[inline(always)]
    fn wait_at(
        &self,
        facts: &RequestFacts<'_>,
        c: &Candidate,
        r: &LoadRow,
        sends: &impl ReportedSends,
        kv: Option<&DecodeKv<'_>>,
        drain: f32,
    ) -> f32 {
        let mut ended = 0;
        let sent = sends.reported(c, |count, _| ended = count);
        let less = (ended != 0).then(|| Self::less_ended(r, ended, c.role));
        let r = less.as_ref().unwrap_or(r);
        let running_mean = self.mean_prefill_tokens as f32 * Self::running_work_share(c.role);
        let active = Self::decode_tokens(c, kv);
        self.wait_of(
            r,
            self.owed_row(r, facts.in_flight(c), sent, running_mean, active),
            drain,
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

    /// Costs each reporting row: a decode row at `default_throughput`, any
    /// other at the rate it states; one stating none waits for the kept rows'
    /// mean rate, its slot holding its owed work ([`Self::owed_row`]) and its
    /// place listed. Marks each row without a report; writes what it met into
    /// `walked`. `SUMS`: the rows are the kept rows; the walk sums their rates.
    /// Out of line so each pass's loop keeps its own register allocation away
    /// from the two-row shortcut and the `ArcSwap` guard's drop glue.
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
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        sends: &impl ReportedSends,
        walked: &mut Walked,
    ) {
        let prefill_mean = self.mean_prefill_tokens as f32;
        let single_mean = prefill_mean * SINGLE_RUNNING_SHARE;
        // Keep the ordinary loop free of per-row KV and fallback checks.
        let mut kv = if KV { facts.decode_kv } else { None };
        // A reporting pair took the shortcut. A smaller whole comparison
        // here has at most one report, so it needs no alternative price.
        let mixed =
            (!SUMS || rows.len() > 2) && kv.is_some_and(|v| !v.covered && !v.pages.is_empty());
        let mut fallback = None;
        for (at, (slot, &i)) in out.iter_mut().zip(rows).enumerate() {
            let c = &candidates[i as usize];
            *slot = match load(c) {
                Some(report) => {
                    let running_mean = if c.role == Role::Single {
                        single_mean
                    } else {
                        prefill_mean
                    };
                    let sent = sends.reported(c, |ended, sent| walked.note_ended(at, ended, sent));
                    let price = |active| {
                        self.owed_row(report, facts.in_flight(c), sent, running_mean, active)
                    };
                    let owed = price(Self::decode_tokens(c, kv));
                    if mixed && kv.is_some() && c.role == Role::Decode {
                        let waits = fallback.get_or_insert_with(|| COUNT_WAITS.take());
                        if c.decode_slot.is_none() {
                            kv = None;
                        } else {
                            let base = price(None);
                            if base != owed {
                                let wait = self.wait_of(report, base, self.default_throughput);
                                waits.push((at as u32, wait));
                            }
                        }
                    }
                    // Decode and aggregated (`Single`) `gen_throughput` grows with
                    // the batch (and dips during prefill stalls on aggregated
                    // servers), so draining at it cancels `running` and routes
                    // more onto the busiest worker. Done here so `LoadRow.live_rate`
                    // stays as reported for plugins.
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
        if walked.ended {
            walked.ended = false;
            self.price_ended(facts, candidates, rows, out, load, kv);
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

    /// [`normalize_costs`] and [`band_of`] over two costs, to the bit: the
    /// lower cost scores `1.0` and the higher `0.0`; equal costs, or a span
    /// that is not finite, score `1.0` each with [`TieBand::NORMALIZED`].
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

    /// Scores two reporting whole-set rows directly, matching [`Self::walk`],
    /// its mean-rate fallback ([`Walked::mean`]), [`normalize_costs`] and
    /// [`band_of`] to the bit.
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
        let wait = |c, r, drain| self.wait_at(facts, c, r, sends, kv, drain);
        Self::normalize_pair(
            wait(c0, r0, drain(c0, s0, s1)),
            wait(c1, r1, drain(c1, s1, s0)),
            o0,
            o1,
        )
    }

    /// The costs of `rows`, spread over their span, and their band: the body
    /// behind the stage's two entries. A row that needs a fallback drains at
    /// the mean of the kept rows' rates. `WHOLE` means `rows` are the kept
    /// rows and the walk sums that mean ([`Self::walk`]); else it is folded
    /// over the kept rows ([`Self::mean_rate`]).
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
        // One load of the tally, read once ahead of the walk; no writer
        // waits on it. Rows that wait for the mean rate or the
        // peer baseline are costed after the walk, once that is known.
        let mut walked = Walked::default();
        if self.sent.limited() {
            let pass = self.sent.pass(facts);
            let sends = pass.rows();
            if facts.decode_kv.is_some() {
                self.walk::<WHOLE, true>(facts, candidates, rows, out, load, &sends, &mut walked);
            } else {
                self.walk::<WHOLE, false>(facts, candidates, rows, out, load, &sends, &mut walked);
            }
        } else {
            let pass = self.sent.reads_unlimited();
            let sends = pass.rows();
            if facts.decode_kv.is_some() {
                self.walk::<WHOLE, true>(facts, candidates, rows, out, load, &sends, &mut walked);
            } else {
                self.walk::<WHOLE, false>(facts, candidates, rows, out, load, &sends, &mut walked);
            }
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
        // The band of a microsecond of expected wait on the normalized scale:
        // exact for one scorer, additive under several.
        band_of(normalize_costs(out))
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
    /// Scores `kept` via [`Self::costs`]. For a two-row set where both rows
    /// hold or both lack a report, shortcuts directly to the same normalized
    /// scores and band without zeroing [`Walked`] or running the general loop.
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

    /// As [`Self::score`], for the rows asked. If a row asked holds no report,
    /// asks for the whole set, as for a mixed snapshot where a report
    /// behind the front could disable the KV floor. A missing rate uses the kept rows' mean, so
    /// a row asked costs what it costs among every kept row. Costs spread over
    /// the front's own span, so it can tell apart rows the whole pass cannot.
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
