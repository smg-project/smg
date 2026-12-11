use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{Arc, Mutex, RwLock},
    time::Instant,
};

use openai_protocol::worker::WorkerLoadResponse;
#[cfg(test)]
use rand::SeedableRng;
use rand::{rngs::StdRng, RngExt};
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::{RuntimeType, Worker, WorkerType},
    load::state::{LoadReceiver, LoadSnapshot},
};
use tracing::debug;

use super::{get_healthy_worker_indices, LoadBalancingPolicy, SelectWorkerInfo};
// Retain the public paths used by existing callers and configuration defaults.
pub use crate::policies::expected_wait::{
    DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
};
use crate::{observability::cache_trace, policies::expected_wait::ExpectedWait};

/// Dispatches kept per worker between reports. A worker that never reports
/// (a dark fleet is scored by its live in-flight count instead) would
/// otherwise accumulate them without end; past this the oldest entry is
/// folded into the one behind it.
const SINCE_POLL_DISPATCHES_KEPT: usize = 8_192;

/// Expected waits within this of the minimum are one tie and are drawn from
/// uniformly. Idle workers with identical reports score exactly equal, but a
/// report's throughput or a KV digit sets two otherwise identical workers a
/// few nanoseconds apart, and an exact-equality tie then hands every request
/// to the lower index: a cold fleet never spreads that way.
const TIE_EPSILON_SECS: f64 = 1e-6;

/// The candidate count up to which one write guard is held across the
/// decision. Above it the credit is read under the read guard, the scores
/// run with no guard held and the write guard covers the release and the
/// credit alone. Measured on 64 concurrent decisions over eight cores in
/// three sessions: at two and four candidates the split costs 18 to 23 %
/// of the decisions per second and one held guard, with the candidates'
/// scratch thread-local instead of shared under it, reads at main or
/// above; at eight the held guard ties main while the split reads ahead
/// in two sessions of three (by 23 and 52 %, alike in the first); from 16
/// candidates up the split returns 1.3 to 4.6 times. Five to seven are
/// unmeasured and sit on the shape that ties main at both measured
/// neighbours; the quiet-box measurement of candidates four to eight one
/// by one is tracked as item #350 and may move this down.
const HELD_GUARD_CANDIDATES: usize = 7;

/// Since-report dispatch tally for one worker: the token-work and request
/// count of the dispatches no report has reflected yet, with each dispatch's
/// instant, so a report that says when the engine was sampled releases the
/// dispatches it saw and keeps the later ones as credit. A full history
/// folds its oldest entry into the one behind it, which keeps its own
/// instant: the newest dispatches, the ones a report is least likely to
/// reflect yet, keep an entry each. A report sampled at or after a folded
/// entry's instant releases it whole. One sampled before it seals it: the
/// history then folds behind it, so the next report can release it, and
/// the tally exceeds the dispatches no report reflects by at most what one
/// sealed entry holds.
#[derive(Clone, Debug, Default)]
struct SincePollDispatch {
    tokens: u64,
    requests: u64,
    /// `(dispatched_at, tokens)` per entry, oldest first: the instant is
    /// read under the tally's write guard, so the entries keep the clock's
    /// order. An entry of several dispatches holds the last one's.
    dispatches: VecDeque<(Instant, u64)>,
    /// The dispatches folded into the first entry and into the second,
    /// beyond each entry's own. A fold lands in the first entry, or in the
    /// second behind a sealed first, so every later entry is one dispatch.
    folded: [u64; 2],
    /// The oldest entry is a fold that a report's sample did not reach.
    sealed: bool,
}

impl SincePollDispatch {
    /// Record one dispatch. A full history first folds its oldest entry
    /// into the one behind it.
    ///
    /// Inlined into the decision explicitly: with the fold in its body the
    /// inliner leaves it a call, which every dispatch then pays (measured
    /// on the instruction count of one pick).
    #[inline(always)]
    fn record(&mut self, at: Instant, tokens: u64) {
        debug_assert!(
            self.dispatches.back().is_none_or(|&(last, _)| last <= at),
            "a dispatch recorded out of clock order"
        );
        // The token total stops at its type's bound and the entry takes what
        // the total took, so the total stays the sum of the entries.
        let tokens = tokens.min(u64::MAX - self.tokens);
        self.tokens += tokens;
        self.requests += 1;
        if self.dispatches.len() >= SINCE_POLL_DISPATCHES_KEPT {
            // A sealed fold stays first and takes no more: the entry behind
            // it is the oldest one that folds.
            if self.sealed {
                self.dispatches.swap(0, 1);
            }
            let oldest = self.dispatches.pop_front();
            if let (Some((_, held)), Some((_, next_held))) =
                (oldest, self.dispatches.get_mut(usize::from(self.sealed)))
            {
                *next_held += held;
                self.folded = if self.sealed {
                    [self.folded[0], self.folded[1] + 1]
                } else {
                    [self.folded[0] + self.folded[1] + 1, 0]
                };
            }
        }
        self.dispatches.push_back((at, tokens));
    }

    /// Release the dispatches a report sampled at `sampled_at` already
    /// reflects: the entries at or before it. Idempotent: the entries are
    /// kept oldest first, so the same report read again, or an older sample
    /// read after a newer one, releases nothing more. A fold the sample did
    /// not reach is sealed.
    fn release_through(&mut self, sampled_at: Instant) {
        while let Some(&(at, _)) = self.dispatches.front() {
            if at > sampled_at {
                // Stored once for a fold, not on every read: each decision
                // passes here, and a store would dirty the record for the
                // other callers.
                if self.folded[0] > 0 && !self.sealed {
                    self.sealed = true;
                }
                break;
            }
            self.pop_oldest();
        }
    }

    /// The credit a decision reads, `(tokens, requests, release)`: the tally
    /// less the entries at or before `sampled_at`, which a report
    /// sampled then already reflects, read without releasing them.
    /// `release` says whether any such entry is held, or a fold to seal,
    /// so the decision's write phase can pop and seal
    /// ([`Self::release_through`]) once it holds the guard. No sample
    /// instant (no report) reads the whole tally.
    fn credit_after(&self, sampled_at: Option<Instant>) -> (u64, u64, bool) {
        let (mut tokens, mut requests) = (self.tokens, self.requests);
        let mut release = false;
        if let Some(sampled_at) = sampled_at {
            let mut reflected = 0;
            for &(at, dispatched) in &self.dispatches {
                if at > sampled_at {
                    break;
                }
                tokens -= dispatched;
                reflected += 1;
            }
            // An entry is one dispatch and what was folded into it: the
            // first two entries alone hold folds.
            let folded = match reflected {
                0 => 0,
                1 => self.folded[0],
                _ => self.folded[0] + self.folded[1],
            };
            requests -= reflected + folded;
            release = reflected > 0 || (self.folded[0] > 0 && !self.sealed);
        }
        (tokens, requests, release)
    }

    fn pop_oldest(&mut self) {
        if let Some((_, tokens)) = self.dispatches.pop_front() {
            self.tokens -= tokens;
            // The entry's own dispatch and the ones folded into it. The
            // second entry is the first now, and none behind it holds a fold.
            self.requests -= 1 + self.folded[0];
            self.folded = [self.folded[1], 0];
            self.sealed = false;
        }
    }
}

/// Least-(token-)work routing — route to the worker with the lowest estimated
/// time-to-drain plus a convex KV-pressure barrier (argmin, lower is better):
///
/// ```text
///   score_i = (queued_tokens_i + running_estimated_tokens_i + unaccounted_i · p̄
///              + inflight_tokens_i) / throughput_i
///             + kv_pressure_weight · k_i / (1 − k_i)
/// ```
///
/// - `queued_tokens` — the backend's waiting-queue token-work
///   (`num_waiting_uncached_tokens`, or `waiting_reqs · p̄` when the backend
///   reports a queue depth but no token count for it). Token-work, not request
///   count, is what sets the wait under size-skewed traffic: a long prompt is
///   far more work than a short one, regardless of how many requests are queued.
/// - `inflight_tokens` — token-work this router has dispatched to the worker
///   since its last load poll. Polls are stale between intervals; without this
///   correction, plain argmin sends a whole interval's arrivals to one worker
///   (incast). Crediting each dispatch water-fills load across workers instead.
/// - `unaccounted` — requests this router holds on the worker that neither the
///   report nor the since-poll credit accounts for: dispatches still on their
///   way to an engine that has not seen them. A report releases the credit of
///   the dispatches made before its sample; while those sit in transit the
///   report reads emptier than the worker is, and the router would keep
///   piling on (see `Self::unaccounted_requests`). Each is priced at `p̄`,
///   like a dispatch whose size is unknown.
/// - `/ throughput` — normalizes work to *time*, comparing heterogeneous
///   workers by drain time rather than raw token count.
/// - `k / (1 − k)` — the M/M/1 expected-occupancy barrier on KV utilization
///   `k`; convex and divergent at the KV cliff, so routing avoids the
///   preemption/recompute that begins as KV fills.
///
/// Both terms are in seconds, so they add directly. Missing signals degrade
/// gracefully and stay in time units:
/// - no queued-token report (backend exposes a queue depth but not its token
///   count, as Prometheus-gauge backends do): the queue is estimated at
///   `waiting_reqs · p̄`, keeping the queue visible in time units rather than
///   scoring a backlogged worker as idle. Only a backend reporting neither
///   scores `queued_tokens = 0`;
/// - running requests are estimated at `running_reqs · p̄` for prefill,
///   regular, and encode workers: a poll releases dispatch credit but does not
///   mean the request finished. For decode workers, when every reporting
///   decode candidate reports absolute KV token capacity, running work is
///   floored at the worker's non-evictable active KV tokens
///   (`max(active_kv_tokens, running_reqs · p̄)`), while unaccounted in-transit
///   requests are priced at `p̄` (`mean_prefill_tokens`). This prevents
///   long-context decode requests from dropping from their prompt length to
///   `p̄` at poll release and pulling new long-context arrivals onto a nearly
///   full decode worker; mixed pools with ratio-only decode peers fall back
///   uniformly to `running_reqs · p̄`;
/// - prefill workers: the sum of valid computed input rates across all DP
///   ranks, or the candidate fleet's nominal input rate when unavailable;
///   without any measured candidate, use configured `default_throughput`;
/// - decode workers: configured `default_throughput` scaled by verified
///   independent DP replicas (`dp_ranks / attn_dp_width`, or `1 / attn_dp_width`
///   for a rank-pinned attention-DP worker; a decode worker's live
///   `gen_throughput` grows with `num_running_reqs`, so dividing work by it
///   cancels the running count and prices new dispatches lower on busier
///   workers);
/// - zero/absent generation throughput on regular workers (the backend reports
///   no rate, or reports one for a rank with nothing running, which is a stale
///   gauge rather than a rate; see `live_throughput`): the fleet's nominal
///   rate, the mean live rate among the candidates, or `default_throughput`
///   when none has one;
/// - a worker with no fresh snapshot while peers report: its live in-flight is
///   converted to a drain-time estimate (`load · p̄ / fleet_nominal_throughput`)
///   so it is comparable to reporting workers, not scored on a raw count;
/// - the whole fleet dark (true cold start, or a backend that never reports
///   loads): join-shortest-queue on the live in-flight count.
///
/// In-flight token-work is exact on the gRPC routing path (the request's token
/// count is known at selection); the HTTP path has no token count and falls
/// back to `p̄ · count`, which is weaker on size-skewed traffic. This policy is
/// therefore intended for gRPC workers.
///
/// # Tuning knobs
///
/// All are fields of `PolicyConfig::LeastLoad` with the defaults below:
/// - `kv_pressure_weight` (λ_t, default `0.15` s) — weight of the KV-pressure
///   barrier. Raise it to steer harder away from near-full KV; lower it to
///   weight raw drain time more.
/// - `default_throughput` (default `2000` tok/s) — drain rate for decode
///   workers, and fallback when no candidate reports a live `gen_throughput`
///   or measured prefill capacity. Set it to per-replica input tokens/s for
///   prefill, output tokens/s otherwise; it co-tunes with
///   `kv_pressure_weight`.
/// - `mean_prefill_tokens` (p̄, default `1024`) — per-request token estimate for
///   the in-flight term when the request's token count is unknown at routing
///   (the HTTP path; ignored when tokens are known, i.e. gRPC).
#[derive(Debug)]
pub struct LeastLoadPolicy {
    /// The worker monitor's load feed: the shared snapshot of every worker's
    /// latest report, read once per decision. `None` until the registry
    /// wires it; the fleet is dark until then (join-shortest-queue on the
    /// live in-flight counts).
    loads: RwLock<Option<LoadReceiver>>,
    /// The per-worker dispatch tally, by worker URL: the dispatches no
    /// report reflects yet. A decision reads each candidate's credit as it
    /// stands after its current report's sample under the read guard,
    /// scores from what it resolved with no guard held, and takes the write
    /// guard for the release and the winner's credit alone, so decisions on
    /// other threads read meanwhile. Token-work feeds the score's in-flight
    /// term; the request count its floor on the router's own in-flight
    /// count. The key is the gateway's own string (a registered worker's
    /// URL), never request input, so the map hashes with FxHash.
    tally: RwLock<FxHashMap<String, SincePollDispatch>>,
    /// KV-pressure weight `λ_t` (seconds).
    kv_pressure_weight: f64,
    /// Mean prefill length (tokens) for estimating in-flight token-work when a
    /// request's token count is unknown at routing time.
    mean_prefill_tokens: u32,
    /// Fallback throughput (tokens/s) for the `/throughput` term when no
    /// candidate reports a live rate; input tokens/s for prefill.
    default_throughput: f64,
    /// Seeded source for the tie draw when set (tests reproduce a selection
    /// sequence with it); the thread's generator otherwise.
    tie_rng: Option<Mutex<StdRng>>,
}

thread_local! {
    /// The candidates of the decision in progress on this thread, each
    /// resolved once; kept across decisions, so a decision allocates
    /// nothing. Per thread rather than under the tally's guard, so a
    /// decision scores with no guard held.
    static CANDIDATES: RefCell<Vec<Candidate>> = const { RefCell::new(Vec::new()) };
}

/// One candidate as a decision reads it, resolved once: the facts of its
/// current report, if any, and its since-report credit less the dispatches
/// that report reflects. Plain numbers, so the decision scores from a
/// scratch slice instead of looking the worker up in the snapshot and the
/// tally at every step.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    /// The worker's position in the decision's slice.
    idx: usize,
    /// `None` without a fresh report: the feed is not wired, or it holds
    /// none for this worker (a report the monitor pruned after a failed
    /// fetch or a replacement is gone from the snapshot too), or the one it
    /// holds has no reading (`LeastLoadPolicy::report_facts`).
    report: Option<ReportFacts>,
    /// Token-work and requests dispatched since the report's sample.
    since_poll_tokens: u64,
    since_poll_requests: u64,
    /// The report's sample instant, and whether the tally still holds
    /// dispatches made at or before it, or a fold to seal, for the
    /// decision's write phase to release (a read under the held guard
    /// released them as it read). A report without a reading keeps its
    /// instant.
    sampled_at: Option<Instant>,
    release: bool,
}

/// The credit of `url` as a read under the tally's read guard answers it:
/// the dispatches the report reflects leave the credit and stay in the
/// tally for the decision's write phase to release
/// ([`SincePollDispatch::credit_after`]).
fn credit_read(
    tally: &FxHashMap<String, SincePollDispatch>,
    url: &str,
    sampled_at: Option<Instant>,
) -> (u64, u64, bool) {
    tally
        .get(url)
        .map_or((0, 0, false), |dispatch| dispatch.credit_after(sampled_at))
}

/// The credit of `url` as the guard held across a small decision answers
/// it: the dispatches the report reflects are released as the credit is
/// read ([`SincePollDispatch::release_through`]), one lookup per candidate,
/// and nothing is left for the write phase.
fn credit_released(
    tally: &mut FxHashMap<String, SincePollDispatch>,
    url: &str,
    sampled_at: Option<Instant>,
) -> (u64, u64, bool) {
    tally.get_mut(url).map_or((0, 0, false), |dispatch| {
        if let Some(sampled_at) = sampled_at {
            dispatch.release_through(sampled_at);
        }
        (dispatch.tokens, dispatch.requests, false)
    })
}

/// What the expected-wait score reads of one report.
#[derive(Clone, Copy, Debug)]
struct ReportFacts {
    /// Waiting-queue token-work (see `LeastLoadPolicy::queued_tokens`).
    queued_tokens: f64,
    /// Running requests priced at the mean prefill.
    running_estimated_tokens: f64,
    /// Running plus waiting requests: what the report says the worker holds.
    reported_requests: u64,
    /// Fresh KV-holding PD decode transfer-queue requests for reconciliation
    /// when decode active-KV pricing is active.
    decode_transfer_requests: u64,
    /// Verified DP scheduler count (`>= 1`) scaling decode drain rate.
    decode_dp_ranks: u32,
    /// Shared SGLang attention-DP group divisor (`>= 1`) dividing decode drain
    /// rate so grouped (`4 / 4 = 1x`) and rank-pinned (`1 / 4 = 0.25x`) agree.
    decode_attn_dp_width: u32,
    kv_pressure: f64,
    /// Resident token usage, for the trace record.
    token_usage: f64,
    /// Context tokens of the requests the worker holds, when every rank
    /// reports them (see `WorkerLoadResponse::total_resident_tokens`).
    resident_tokens: Option<f64>,
    /// Total non-evictable active KV tokens across all DP ranks, when every
    /// rank reports absolute KV capacity (see
    /// `WorkerLoadResponse::total_active_kv_tokens`).
    active_kv_tokens: Option<f64>,
    /// The worker's live drain rate when it has one (see
    /// `LeastLoadPolicy::live_drain_rate`): the live output rate of a regular
    /// worker, the measured input capacity of a prefill worker, and `None` for
    /// a decode worker.
    live_rate: Option<f64>,
}

/// What one expected-wait score reads besides the candidate and its worker.
#[derive(Clone, Copy)]
struct ScoreInputs {
    nominal_throughput: f64,
    fleet_has_loads: bool,
    /// Whether every reporting decode candidate in this decision carries
    /// absolute active KV token counts, so decode workers can be priced by
    /// their active KV occupancy without skewing against ratio-only peers.
    decode_uses_active_kv: bool,
    /// The best-known reporting peer's score: what a worker without a
    /// fresh report scores before its own in-flight.
    peer_baseline: f64,
}

/// What a decision minimizes.
#[derive(Clone, Copy, Debug)]
enum Objective {
    /// The expected wait (see [`LeastLoadPolicy::score`]).
    ExpectedWait,
    /// The resident work, each request priced at `request_tokens` (see
    /// [`LeastLoadPolicy::resident_score`]).
    ResidentWork { request_tokens: u64 },
}

/// What one resident-work score reads besides the candidate and its worker.
#[derive(Clone, Copy)]
struct ResidentInputs {
    request_tokens: f64,
    /// Whether any candidate reports resident tokens.
    fleet_has_resident: bool,
    /// The best-known reporting peer's score: what a worker without resident
    /// tokens scores before its own in-flight.
    peer_baseline: f64,
}

/// Generation rate a report can be scored against: the sum over ranks with
/// requests running.
///
/// An engine never clears `gen_throughput`: it is the rate of the last decode
/// interval, so an idle rank reports a residual (SGLang: the ~0.3 tok/s of
/// its last one-token health generation) or nothing at all. A dispatch
/// divided by a residual reads as thousands of seconds, so a burst followed
/// whichever worker happened to report the larger stale number until the
/// next poll. A rank with nothing running contributes no rate; a worker with
/// none is scored at the fleet's nominal rate, like one that never reports a
/// rate.
fn live_throughput(load: &WorkerLoadResponse) -> f64 {
    load.loads
        .iter()
        .filter(|rank| rank.num_running_reqs > 0)
        .map(|rank| rank.gen_throughput)
        .sum()
}

impl LeastLoadPolicy {
    pub fn new() -> Self {
        Self::with_params(
            DEFAULT_KV_PRESSURE_WEIGHT,
            DEFAULT_MEAN_PREFILL_TOKENS,
            DEFAULT_THROUGHPUT,
        )
    }

    pub fn with_params(
        kv_pressure_weight: f64,
        mean_prefill_tokens: u32,
        default_throughput: f64,
    ) -> Self {
        Self {
            loads: RwLock::new(None),
            tally: RwLock::new(FxHashMap::default()),
            kv_pressure_weight: if kv_pressure_weight.is_finite() && kv_pressure_weight >= 0.0 {
                kv_pressure_weight
            } else {
                DEFAULT_KV_PRESSURE_WEIGHT
            },
            mean_prefill_tokens: mean_prefill_tokens.max(1),
            default_throughput: if default_throughput.is_finite() && default_throughput > 0.0 {
                default_throughput
            } else {
                DEFAULT_THROUGHPUT
            },
            tie_rng: None,
        }
    }

    /// Draw ties from a seeded generator instead of the thread's: the tests'
    /// determinism. Production draws from the thread's generator.
    #[cfg(test)]
    pub(crate) fn with_tie_break_seed(mut self, seed: u64) -> Self {
        self.tie_rng = Some(Mutex::new(StdRng::seed_from_u64(seed)));
        self
    }

    /// Uniform draw in `0..n`: the reservoir step of the argmin's tie-break.
    fn tie_draw(&self, n: u32) -> u32 {
        match &self.tie_rng {
            Some(rng) => rng
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .random_range(0..n),
            None => rand::rng().random_range(0..n),
        }
    }

    /// Test-only view of the tunables so registry tests can assert
    /// operator values propagated.
    #[cfg(test)]
    pub(crate) fn params_for_test(&self) -> (f64, u32, f64) {
        (
            self.kv_pressure_weight,
            self.mean_prefill_tokens,
            self.default_throughput,
        )
    }

    /// The feed's current snapshot: one `Arc` clone, no guard held afterwards.
    fn snapshot(&self) -> Option<Arc<LoadSnapshot>> {
        let feed = self
            .loads
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        feed.as_ref().map(|rx| rx.borrow().clone())
    }

    /// One candidate as the decision reads it: one read of the snapshot and
    /// one of the tally through `read_credit`, which answers `(tokens, requests,
    /// release)` for the worker's url and its report's sample instant: the
    /// dispatches made at or before the sample are the engine's by now and
    /// leave the credit, the later ones stay. The two guard shapes answer it
    /// differently ([`credit_read`], [`credit_released`]). `pressure_scored`
    /// says whether the decision's score reads a report's KV pressure
    /// ([`Self::report_facts`]).
    fn resolve(
        &self,
        idx: usize,
        worker: &Arc<dyn Worker>,
        snapshot: Option<&LoadSnapshot>,
        read_credit: &mut impl FnMut(&str, Option<Instant>) -> (u64, u64, bool),
        pressure_scored: bool,
    ) -> Candidate {
        let url = worker.url();
        let report = snapshot.and_then(|snapshot| snapshot.report(url));
        let sampled_at = report.map(|(load, sampled_at)| load.credit_sampled_at(sampled_at));
        let (since_poll_tokens, since_poll_requests, release) = read_credit(url, sampled_at);
        Candidate {
            idx,
            // A report without a reading gives no facts and keeps its sample
            // instant: the dispatches made at or before it are the engine's
            // by then, whatever the report says of its pressure.
            report: report.and_then(|(load, _)| self.report_facts(worker, load, pressure_scored)),
            since_poll_tokens,
            since_poll_requests,
            sampled_at,
            release,
        }
    }

    /// What the score reads of `worker`'s report. `None` when the score reads
    /// the KV pressure (`pressure_scored`) and the report's is NaN: the
    /// report has no reading, and its worker is scored as one without a
    /// report. Scored, such a worker's wait is NaN too, no comparison holds
    /// against it, and the argmin keeps it or skips it by its position alone.
    ///
    /// Nothing else is dropped. An infinite pressure is a number: the wait
    /// clamps it into its range, a full cache or an empty one, as it does
    /// any ratio outside it. The resident-work score does not read the
    /// pressure, so under it every report keeps its facts.
    ///
    /// The pressure is the one ratio the score reads: a rank's active usage,
    /// or its usage where the rank states none. Beside a stated active usage
    /// a usage that is NaN is no input of the score, and the report reads
    /// on: the resident usage mean is a fact of the trace record alone.
    ///
    /// The test reads a figure the facts already hold, so a decision pays one
    /// comparison a candidate for it and the credit read does not wait on the
    /// report.
    ///
    /// Inlined into `Self::resolve` explicitly: left to the inliner it stays
    /// a call, and the facts it returns are copied into the candidate by
    /// loads wider than the stores that just wrote them, which wait for
    /// those stores to retire (measured on the selection bench).
    #[inline(always)]
    fn report_facts(
        &self,
        worker: &Arc<dyn Worker>,
        load: &WorkerLoadResponse,
        pressure_scored: bool,
    ) -> Option<ReportFacts> {
        let is_decode = worker.worker_type() == &WorkerType::Decode;
        let disable_active_kv =
            is_decode && worker.metadata().spec.runtime_type == RuntimeType::TokenSpeed;
        let verified_schedulers = if is_decode {
            load.verified_dp_rank_count()
        } else {
            None
        };
        let active_kv_tokens = if disable_active_kv {
            None
        } else {
            verified_schedulers
                .and_then(|_| load.sum_active_kv_tokens().map(|tokens| tokens as f64))
        };
        let decode_transfer_requests = if active_kv_tokens.is_some() {
            load.fresh_decode_transfer_reqs()
        } else {
            0
        };
        let decode_dp_ranks = verified_schedulers.unwrap_or(1).max(1);
        let decode_attn_dp_width = if is_decode {
            worker
                .metadata()
                .attention_dp_divisor(verified_schedulers)
                .max(1)
        } else {
            1
        };
        let facts = ReportFacts {
            queued_tokens: self.queued_tokens(load),
            running_estimated_tokens: self.running_estimated_tokens(load),
            reported_requests: u64::try_from(load.total_running_reqs() + load.total_waiting_reqs())
                .unwrap_or(0),
            decode_transfer_requests,
            decode_dp_ranks,
            decode_attn_dp_width,
            kv_pressure: load.effective_kv_pressure(),
            token_usage: load.effective_token_usage(),
            resident_tokens: load
                .total_resident_tokens()
                .map(|tokens| tokens.max(0) as f64),
            active_kv_tokens,
            live_rate: Self::live_drain_rate(worker, load),
        };
        (!(pressure_scored && facts.kv_pressure.is_nan())).then_some(facts)
    }

    /// Test-only: the candidates of an expected-wait decision over `indices`,
    /// as the scorer resolves them against the feed's current snapshot.
    #[cfg(test)]
    fn resolve_for_test(&self, workers: &[Arc<dyn Worker>], indices: &[usize]) -> Vec<Candidate> {
        let snapshot = self.snapshot();
        let snapshot = snapshot.as_deref();
        let tally = self
            .tally
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut read_credit = |url: &str, sampled_at| credit_read(&tally, url, sampled_at);
        indices
            .iter()
            .map(|&idx| self.resolve(idx, &workers[idx], snapshot, &mut read_credit, true))
            .collect()
    }

    /// Test-only view of one worker's report presence and dispatch credit as
    /// the next decision reads them: `(has_load, tokens, requests)`.
    #[cfg(test)]
    pub(super) fn load_state_for_test(&self, url: &str) -> (bool, u64, u64) {
        let snapshot = self.snapshot();
        let report = snapshot
            .as_deref()
            .and_then(|snapshot| snapshot.report(url));
        let tally = self
            .tally
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (tokens, requests, _) =
            credit_read(&tally, url, report.map(|(_, sampled_at)| sampled_at));
        (report.is_some(), tokens, requests)
    }

    /// Test-only: the dispatches the tally still holds for `url`, released
    /// by a report or not.
    #[cfg(test)]
    fn held_dispatches_for_test(&self, url: &str) -> usize {
        self.tally
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(url)
            .map_or(0, |dispatch| dispatch.dispatches.len())
    }

    /// Expected-wait score for a resolved candidate (lower is better).
    ///
    /// `nominal_throughput` (a peer-derived mean) estimates drain rate for a
    /// worker missing a fresh snapshot or reporting no live rate;
    /// `fleet_has_loads` is false only when no
    /// worker reports at all, in which case we fall back to join-shortest-queue
    /// on the live in-flight count (which, unlike the since-poll estimate,
    /// reflects completions and so suits backends that never report loads).
    fn score(&self, worker: &Arc<dyn Worker>, candidate: &Candidate, inputs: &ScoreInputs) -> f64 {
        let ScoreInputs {
            nominal_throughput,
            fleet_has_loads,
            decode_uses_active_kv,
            peer_baseline,
        } = *inputs;
        match candidate.report {
            Some(report) => {
                let reported_requests =
                    Self::reconciled_reported_requests(worker, &report, decode_uses_active_kv);
                let queued_tokens = report.queued_tokens
                    + self.running_tokens(worker, &report, decode_uses_active_kv)
                    + Self::unaccounted_requests(
                        worker,
                        reported_requests,
                        candidate.since_poll_requests,
                    ) as f64
                        * self.mean_prefill_tokens as f64;
                ExpectedWait::new(
                    queued_tokens,
                    self.drain_rate_for(
                        worker,
                        report.live_rate,
                        nominal_throughput,
                        report.decode_dp_ranks,
                        report.decode_attn_dp_width,
                    ),
                    report.kv_pressure,
                    self.kv_pressure_weight,
                )
                .seconds(candidate.since_poll_tokens)
            }
            // No fresh snapshot, but peers report: score it as the best-known
            // reporting peer plus its own live in-flight (count × mean prefill)
            // at the fleet's nominal throughput. Unknown load must not read as
            // idle, or every request would herd onto the one worker whose
            // report is missing; nor must it be starved.
            None if fleet_has_loads => {
                let attn_width = if worker.worker_type() == &WorkerType::Decode {
                    worker.metadata().attention_dp_divisor(None).max(1)
                } else {
                    1
                };
                let rate = self.drain_rate_for(worker, None, nominal_throughput, 1, attn_width);
                peer_baseline + worker.load() as f64 * self.mean_prefill_tokens as f64 / rate
            }
            // Whole fleet dark (cold start, or a backend that never reports
            // loads): join-shortest-queue on live in-flight.
            None => worker.load() as f64,
        }
    }

    /// Live drain rate for one worker report.
    ///
    /// - Prefill workers consume input tokens and use complete, valid computed
    ///   input capacity across all DP ranks.
    /// - Decode workers run requests concurrently in a batch, so their live
    ///   `gen_throughput` scales roughly linearly with `num_running_reqs`:
    ///   dividing queued, running, and since-poll work by `gen_throughput`
    ///   cancels the running count and prices new prompts lower on busier
    ///   workers, pulling traffic onto the busiest worker until KV saturation.
    ///   Returning `None` drains every decode worker at `default_throughput`.
    /// - Regular and encode workers use live generation throughput from ranks
    ///   with requests running (see `live_throughput`).
    ///
    /// A rate that is not a finite number is no live rate: an infinite one
    /// would price the worker's whole queue at zero.
    fn live_drain_rate(worker: &Arc<dyn Worker>, load: &WorkerLoadResponse) -> Option<f64> {
        match worker.worker_type() {
            WorkerType::Prefill => {
                // Partial DP reports cannot represent aggregate engine capacity.
                if !load.lists_every_rank() {
                    return None;
                }
                let rate = load.loads.iter().try_fold(0.0, |sum, rank| {
                    rank.prefill_throughput
                        .filter(|rate| rate.is_finite() && *rate > 0.0)
                        .map(|rate| sum + rate)
                })?;
                (rate.is_finite() && rate > 0.0).then_some(rate)
            }
            WorkerType::Decode => None,
            WorkerType::Regular | WorkerType::Encode => {
                let live = live_throughput(load);
                (live.is_finite() && live > 0.0).then_some(live)
            }
        }
    }

    /// The rate a worker's queued work drains at: its live rate when it has
    /// one (`live_rate`, the worker's `Self::live_drain_rate`: measured input
    /// capacity for prefill, the live output rate for regular workers, `None`
    /// for decode), else `nominal_throughput`. No live rate (decode, none
    /// reported, or only idle ranks) means the fleet's nominal rate, so an
    /// idle worker beside busy peers reads as fast as they are, not slower;
    /// with no live rate anywhere that is the configured default.
    fn drain_rate(live_rate: Option<f64>, nominal_throughput: f64) -> f64 {
        live_rate.unwrap_or(nominal_throughput)
    }

    /// Effective drain rate for `worker`: decode workers scale
    /// `default_throughput` by `decode_dp_ranks / decode_attn_dp_width` even
    /// in a mixed slice, while other roles use their live rate or
    /// `nominal_throughput`.
    fn drain_rate_for(
        &self,
        worker: &Arc<dyn Worker>,
        live_rate: Option<f64>,
        nominal_throughput: f64,
        decode_dp_ranks: u32,
        decode_attn_dp_width: u32,
    ) -> f64 {
        if worker.worker_type() == &WorkerType::Decode {
            self.default_throughput * f64::from(decode_dp_ranks.max(1))
                / f64::from(decode_attn_dp_width.max(1))
        } else {
            Self::drain_rate(live_rate, nominal_throughput)
        }
    }

    /// The scoring inputs for one pass over the resolved `candidates`: the
    /// nominal drain rate (mean of the live rates, see [`live_throughput`])
    /// that stands in for a worker missing a fresh snapshot or a live rate;
    /// whether anyone reports at all, which
    /// separates a partial gap (estimate the missing worker at the nominal
    /// rate) from a dark fleet (join-shortest-queue on live in-flight); and
    /// the best-known reporting peer's score, which a worker without a report
    /// starts from: never better than a worker whose load is known, never
    /// starved by one. The baseline is computed only when some candidate
    /// lacks a report, so the common all-reporting case pays nothing for it.
    fn score_inputs(&self, workers: &[Arc<dyn Worker>], candidates: &[Candidate]) -> ScoreInputs {
        let mut tp_sum = 0.0f64;
        let mut tp_count = 0u32;
        let mut reporting = 0usize;
        let mut decode_reporting = false;
        let mut decode_all_active_kv = true;
        for candidate in candidates {
            if let Some(report) = candidate.report {
                reporting += 1;
                if let Some(rate) = report.live_rate {
                    tp_sum += rate;
                    tp_count += 1;
                }
                if workers[candidate.idx].worker_type() == &WorkerType::Decode {
                    decode_reporting = true;
                    if report.active_kv_tokens.is_none() {
                        decode_all_active_kv = false;
                    }
                }
            }
        }
        let nominal_throughput = if tp_count > 0 && tp_sum.is_finite() {
            tp_sum / tp_count as f64
        } else {
            self.default_throughput
        };
        let mut inputs = ScoreInputs {
            nominal_throughput,
            fleet_has_loads: reporting > 0,
            decode_uses_active_kv: decode_reporting && decode_all_active_kv,
            peer_baseline: 0.0,
        };
        if reporting < candidates.len() {
            let best_known = candidates
                .iter()
                .filter(|candidate| candidate.report.is_some())
                .map(|candidate| self.score(&workers[candidate.idx], candidate, &inputs))
                .fold(f64::INFINITY, f64::min);
            // Nobody reports: the dark-fleet arm scores by live in-flight and
            // never reads the baseline; keep it neutral rather than infinite.
            if best_known.is_finite() {
                inputs.peer_baseline = best_known;
            }
        }
        inputs
    }

    /// Resident-work score for a resolved candidate (lower is better), in
    /// context tokens: the tokens the worker's report says it holds, the
    /// prompts dispatched to it since that report, and `request_tokens` for
    /// every request it holds. Requests the router holds beyond the report
    /// and the credit ([`Self::unaccounted_requests`]) are priced at the
    /// worker's mean context.
    ///
    /// A worker without resident tokens (no fresh report, or an engine that
    /// does not count them) scores as the best-known reporting peer plus its
    /// live in-flight, each request at the mean prefill and `request_tokens`;
    /// with no candidate reporting them, the live in-flight count decides.
    fn resident_score(
        &self,
        worker: &Arc<dyn Worker>,
        candidate: &Candidate,
        inputs: &ResidentInputs,
    ) -> f64 {
        let mean_prefill = f64::from(self.mean_prefill_tokens);
        let reported = candidate.report.and_then(|report| {
            report
                .resident_tokens
                .map(|resident| (report.reported_requests, resident))
        });
        match reported {
            Some((reported_requests, resident)) => {
                let unaccounted = Self::unaccounted_requests(
                    worker,
                    reported_requests,
                    candidate.since_poll_requests,
                );
                let mean_context = if reported_requests > 0 {
                    resident / reported_requests as f64
                } else {
                    mean_prefill
                };
                let requests = reported_requests + candidate.since_poll_requests + unaccounted;
                resident
                    + candidate.since_poll_tokens as f64
                    + unaccounted as f64 * mean_context
                    + inputs.request_tokens * requests as f64
            }
            None if inputs.fleet_has_resident => {
                inputs.peer_baseline + worker.load() as f64 * (mean_prefill + inputs.request_tokens)
            }
            None => worker.load() as f64,
        }
    }

    /// The resident-work inputs for one pass over the resolved `candidates`:
    /// whether any reports resident tokens, and the best such score.
    fn resident_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[Candidate],
        request_tokens: u64,
    ) -> ResidentInputs {
        let mut inputs = ResidentInputs {
            request_tokens: request_tokens as f64,
            fleet_has_resident: false,
            peer_baseline: 0.0,
        };
        let best_known = candidates
            .iter()
            .filter(|candidate| {
                candidate
                    .report
                    .is_some_and(|report| report.resident_tokens.is_some())
            })
            .map(|candidate| self.resident_score(&workers[candidate.idx], candidate, &inputs))
            .fold(f64::INFINITY, f64::min);
        if best_known.is_finite() {
            inputs.fleet_has_resident = true;
            inputs.peer_baseline = best_known;
        }
        inputs
    }

    /// Waiting-queue token-work for a worker.
    ///
    /// Prefers the backend's own `num_waiting_uncached_tokens`. Backends that
    /// report a queue depth but no token count for it — anything scored from
    /// Prometheus gauges, which have no waiting-token equivalent — would
    /// otherwise be read as having an empty queue, and the policy would go
    /// blind to the very imbalance it exists to correct. Estimate their queue
    /// from the same mean prefill the in-flight term uses, so a queued request
    /// and a just-dispatched one weigh the same.
    fn queued_tokens(&self, load: &WorkerLoadResponse) -> f64 {
        let reported = load.total_waiting_uncached_tokens();
        if reported > 0 {
            return reported as f64;
        }
        load.total_waiting_reqs().max(0) as f64 * self.mean_prefill_tokens as f64
    }

    /// Load snapshots do not report remaining running token-work. Keep running
    /// requests visible after the poll resets dispatch credit, including during
    /// a mixed-version rollout: optional KV fields must not change this cost
    /// for non-decode roles or mixed ratio-only decode pools.
    fn running_estimated_tokens(&self, load: &WorkerLoadResponse) -> f64 {
        load.loads
            .iter()
            .map(|rank| rank.num_running_reqs.max(0) as f64 * self.mean_prefill_tokens as f64)
            .sum()
    }

    /// Running-request token-work for `worker`.
    ///
    /// Decode workers keep each active request's KV context across its full
    /// generation lifetime. When every reporting decode peer carries absolute
    /// active KV token counts (`decode_uses_active_kv`), running work is
    /// floored at `active_kv_tokens` so long-context prompts do not collapse
    /// to `running * mean_prefill_tokens` on poll release. Other roles and
    /// mixed ratio-only decode pools keep `running * mean_prefill_tokens`.
    fn running_tokens(
        &self,
        worker: &Arc<dyn Worker>,
        report: &ReportFacts,
        decode_uses_active_kv: bool,
    ) -> f64 {
        if decode_uses_active_kv && worker.worker_type() == &WorkerType::Decode {
            if let Some(active_kv) = report.active_kv_tokens {
                let floor = report.running_estimated_tokens
                    + report.decode_transfer_requests as f64 * self.mean_prefill_tokens as f64;
                return active_kv.max(floor);
            }
        }
        report.running_estimated_tokens
    }

    /// Reported request count reconciled against live in-flight requests:
    /// `running + waiting`, plus fresh KV-holding PD decode transfers when
    /// active-KV pricing is active (so transfers already counted in active KV
    /// are not billed a second time, while 0-KV prealloc handoffs and
    /// mixed-pool fallback stay billed at `mean_prefill_tokens`).
    fn reconciled_reported_requests(
        worker: &Arc<dyn Worker>,
        report: &ReportFacts,
        decode_uses_active_kv: bool,
    ) -> u64 {
        if decode_uses_active_kv && worker.worker_type() == &WorkerType::Decode {
            report
                .reported_requests
                .saturating_add(report.decode_transfer_requests)
        } else {
            report.reported_requests
        }
    }

    /// Requests the router holds on `worker` beyond what its report and the
    /// since-poll credit account for: work in transit that the engine has not
    /// seen yet.
    ///
    /// A report is sampled at the engine, and the credit for the dispatches
    /// made before its sample is released on the assumption that the engine
    /// had them by then. Under a backlog between the router and the engine's
    /// queue (a saturated router, a slow servicer) that assumption fails: the
    /// report keeps saying "nearly idle" while the router piles requests on
    /// the worker, every fresh sample releases the credit for dispatches the
    /// engine never saw, and the worker reads as the emptiest of the fleet
    /// until it holds most of it (a fleet sent every new request to three of
    /// its workers for over a minute this way while the rest sat idle). The
    /// router's own in-flight count is the floor: a report cannot claim fewer
    /// requests than the router has outstanding on the worker.
    /// `reported_requests` is the report's running plus waiting count.
    fn unaccounted_requests(
        worker: &Arc<dyn Worker>,
        reported_requests: u64,
        since_poll_requests: u64,
    ) -> u64 {
        (worker.load() as u64).saturating_sub(reported_requests.saturating_add(since_poll_requests))
    }

    /// Token-work the request being routed adds to the chosen worker's
    /// in-flight estimate: its token count if known, else the mean prefill.
    fn request_tokens(&self, info: &SelectWorkerInfo) -> u64 {
        info.tokens
            .map(|t| t.len() as u64)
            .unwrap_or(self.mean_prefill_tokens as u64)
    }

    /// The mean prefill (tokens): the work a request of unknown size, or a
    /// reported running request, is priced at.
    pub(super) fn mean_prefill_tokens(&self) -> u32 {
        self.mean_prefill_tokens
    }

    /// Argmin of the expected-wait score over `candidates` (indices into
    /// `workers`), crediting the winner's in-flight estimate. The nominal
    /// throughput and dark-fleet fallback are scoped to `candidates`, so a
    /// caller scoring a sampled subset (power-of-two) gets a self-consistent
    /// comparison. `policy` labels the selection log line.
    ///
    /// Up to [`HELD_GUARD_CANDIDATES`] candidates one write guard is held
    /// across the decision. Above it the decision reads under the tally's
    /// read guard, scores with no guard held and writes under the write
    /// guard: each candidate's credit is
    /// read as it stands after its current report's sample, the veto and
    /// the scores read the result, then the dispatches those reports
    /// reflect are released and the winner is credited. No decision pairs a
    /// report with a credit the report already reflects, or a new dispatch
    /// with an old report. Decisions on other threads read between one
    /// decision's read and its write, so every decision in flight at once
    /// can pick the least-loaded worker before any of their credits lands:
    /// a herd of at most one decision per runtime thread, inside one
    /// scoring window; every credit lands.
    pub(super) fn select_min_expected_wait(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
        policy: &'static str,
    ) -> Option<usize> {
        self.select_min_expected_wait_credited(workers, candidates, info, policy, None)
    }

    /// [`Self::select_min_expected_wait`], crediting the winner with
    /// `credit(winner)` tokens of work instead of the request's whole prompt
    /// ([`Self::request_tokens`]) when `credit` is given: a caller that knows
    /// how much of the prompt the winner already holds in its cache credits
    /// the work left to prefill.
    pub(super) fn select_min_expected_wait_credited(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
        policy: &'static str,
        credit: Option<&dyn Fn(usize) -> u64>,
    ) -> Option<usize> {
        CANDIDATES.with(|scratch| {
            self.decide(
                workers,
                candidates,
                info,
                policy,
                Objective::ExpectedWait,
                credit,
                &mut scratch.borrow_mut(),
            )
        })
    }

    /// Argmin of the resident-work score ([`Self::resident_score`]) over
    /// `candidates`, with each request priced at `request_tokens` context
    /// tokens, crediting the winner with the request's prompt. The decision,
    /// its tie-break and its credit are [`Self::select_min_expected_wait`]'s.
    pub(super) fn select_min_resident_work(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
        policy: &'static str,
        request_tokens: u64,
    ) -> Option<usize> {
        CANDIDATES.with(|scratch| {
            self.decide(
                workers,
                candidates,
                info,
                policy,
                Objective::ResidentWork { request_tokens },
                None,
                &mut scratch.borrow_mut(),
            )
        })
    }

    /// The argmin of `objective` over `candidates`, crediting the winner (see
    /// [`Self::select_min_expected_wait_credited`]), with `resolved` this
    /// thread's scratch for the candidates it reads.
    #[expect(clippy::too_many_arguments)]
    fn decide(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
        policy: &'static str,
        objective: Objective,
        credit: Option<&dyn Fn(usize) -> u64>,
        resolved: &mut Vec<Candidate>,
    ) -> Option<usize> {
        let snapshot = self.snapshot();
        let snapshot = snapshot.as_deref();

        // Up to `HELD_GUARD_CANDIDATES` candidates one write guard is held
        // across the decision: each candidate is read under it with the
        // dispatches its report reflects released as they are read (one
        // lookup per candidate), the scoring is short, and a second guard
        // handoff costs more than it frees. Above it each candidate is read
        // once under the read guard, its report and its credit after the
        // report's sample, every pass below scores from this with the guard
        // released, and the write guard covers the release and the credit
        // alone.
        let mut held = (candidates.len() <= HELD_GUARD_CANDIDATES).then(|| {
            self.tally
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        });
        // The expected wait reads a report's KV pressure. The resident-work
        // score does not, and keeps every report's facts.
        let pressure_scored = matches!(objective, Objective::ExpectedWait);
        resolved.clear();
        match held.as_deref_mut() {
            Some(tally) => {
                let mut read_credit =
                    |url: &str, sampled_at| credit_released(tally, url, sampled_at);
                resolved.extend(candidates.iter().map(|&idx| {
                    self.resolve(
                        idx,
                        &workers[idx],
                        snapshot,
                        &mut read_credit,
                        pressure_scored,
                    )
                }));
            }
            None => {
                let tally = self
                    .tally
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let mut read_credit = |url: &str, sampled_at| credit_read(&tally, url, sampled_at);
                resolved.extend(candidates.iter().map(|&idx| {
                    self.resolve(
                        idx,
                        &workers[idx],
                        snapshot,
                        &mut read_credit,
                        pressure_scored,
                    )
                }));
            }
        }

        let (first, rest) = resolved.split_first()?;

        let inputs = self.score_inputs(workers, resolved);
        let resident = match objective {
            Objective::ExpectedWait => None,
            Objective::ResidentWork { request_tokens } => {
                Some(self.resident_inputs(workers, resolved, request_tokens))
            }
        };
        let score_of = |candidate: &Candidate| match &resident {
            Some(resident) => self.resident_score(&workers[candidate.idx], candidate, resident),
            None => self.score(&workers[candidate.idx], candidate, &inputs),
        };

        // Argmin with reservoir tie-breaking: workers within
        // `TIE_EPSILON_SECS` of the minimum (the common idle/homogeneous case
        // scores equal to the digit) are sampled uniformly instead of
        // first-index-wins, which herded ties onto one worker. Every score
        // here is a number: under the expected wait a report whose pressure
        // is NaN gives no facts (`Self::report_facts`), the wait clamps the
        // pressure into its range, and a rate is read only when it is
        // finite (`Self::live_drain_rate`). A comparison with a NaN is false
        // both ways, so a score that is NaN would keep or skip its worker by
        // position.
        let observe_score = |candidate: &Candidate, score: f64| {
            if cache_trace::enabled() {
                let worker = &workers[candidate.idx];
                let report = candidate.report;
                if let Some(resident) = &resident {
                    cache_trace::score(serde_json::json!({
                        "source": "resident_work", "worker": worker.redacted_url(), "score": score,
                        "score_unit": if resident.fleet_has_resident { "tokens" } else { "requests" },
                        "resident_tokens": report.and_then(|report| report.resident_tokens),
                        "reported_requests": report.map(|report| report.reported_requests),
                        "since_poll_tokens": candidate.since_poll_tokens,
                        "since_poll_requests": candidate.since_poll_requests,
                        "unaccounted_requests": report.map(|report| {
                            Self::unaccounted_requests(
                                worker,
                                report.reported_requests,
                                candidate.since_poll_requests,
                            )
                        }),
                        "fresh_load": report.is_some(),
                    }));
                    return;
                }
                cache_trace::score(serde_json::json!({
                    "source": "expected_wait", "worker": worker.redacted_url(), "score": score,
                    "score_unit": if inputs.fleet_has_loads { "seconds" } else { "requests" },
                    "queued_tokens": report.map(|report| report.queued_tokens),
                    "running_estimated_tokens": report.map(|report| {
                        self.running_tokens(worker, &report, inputs.decode_uses_active_kv)
                    }),
                    "kv_pressure": report.map(|report| report.kv_pressure),
                    "resident_token_usage": report.map(|report| report.token_usage),
                    "drain_rate": report.map(|report| {
                        self.drain_rate_for(
                            worker,
                            report.live_rate,
                            inputs.nominal_throughput,
                            report.decode_dp_ranks,
                            report.decode_attn_dp_width,
                        )
                    }),
                    "since_poll_tokens": candidate.since_poll_tokens,
                    "unaccounted_requests": report.map(|report| {
                        Self::unaccounted_requests(
                            worker,
                            Self::reconciled_reported_requests(
                                worker,
                                &report,
                                inputs.decode_uses_active_kv,
                            ),
                            candidate.since_poll_requests,
                        )
                    }),
                    // A fresh report the score did not read (its pressure
                    // is NaN) is fresh all the same: the record says both.
                    "fresh_load": candidate.sampled_at.is_some(),
                    "load_read": report.is_some(),
                }));
            }
        };
        let mut best = first;
        let mut best_score = score_of(best);
        observe_score(best, best_score);
        let mut tied = 1u32;
        for candidate in rest {
            let s = score_of(candidate);
            observe_score(candidate, s);
            if s < best_score - TIE_EPSILON_SECS {
                best = candidate;
                best_score = s;
                tied = 1;
            } else if (s - best_score).abs() <= TIE_EPSILON_SECS {
                // Keep each tying candidate with probability 1/k so the final
                // pick is uniform over all ties without collecting them.
                tied += 1;
                best_score = best_score.min(s);
                if self.tie_draw(tied) == 0 {
                    best = candidate;
                }
            }
        }
        let best = best.idx;

        // In-flight correction: credit the chosen worker with this request's
        // token-work until its next poll refreshes the snapshot. Above
        // `HELD_GUARD_CANDIDATES` the write guard taken here covers the
        // release of the dispatches the reports read above reflect, and the
        // credit; the guard held across a smaller decision released as it
        // read, so only the credit is left under it. The key is allocated
        // the first time a worker is dispatched to, never after.
        let req_tokens = credit.map_or_else(|| self.request_tokens(info), |credit| credit(best));
        let mut tally = match held.take() {
            Some(guard) => guard,
            None => self
                .tally
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        };
        // Read under the guard: the deque's order is the clock's order only when
        // no decision records an earlier instant after a later one landed.
        let dispatched_at = Instant::now();
        for candidate in resolved.iter().filter(|candidate| candidate.release) {
            if let (Some(dispatch), Some(sampled_at)) = (
                tally.get_mut(workers[candidate.idx].url()),
                candidate.sampled_at,
            ) {
                dispatch.release_through(sampled_at);
            }
        }
        match tally.get_mut(workers[best].url()) {
            Some(dispatch) => dispatch.record(dispatched_at, req_tokens),
            None => {
                let mut dispatch = SincePollDispatch::default();
                dispatch.record(dispatched_at, req_tokens);
                tally.insert(workers[best].url().to_string(), dispatch);
            }
        }
        drop(tally);

        debug!(
            "{policy} selected {} (score {:.4}, in_flight {})",
            workers[best].redacted_url(),
            best_score,
            workers[best].load()
        );
        workers[best].increment_processed();
        Some(best)
    }
}

impl LoadBalancingPolicy for LeastLoadPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        let healthy = get_healthy_worker_indices(workers, info);
        if healthy.is_empty() {
            return None;
        }
        if healthy.len() == 1 {
            return Some(healthy[0]);
        }
        self.select_min_expected_wait(workers, &healthy, info, self.name())
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "least_load"
    }

    fn set_load_receiver(&self, rx: Option<LoadReceiver>) {
        *self
            .loads
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = rx;
    }

    fn needs_backend_loads(&self) -> bool {
        true
    }

    fn remove_worker(&self, url: &str) {
        self.tally
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(url);
    }

    fn reset(&self) {
        self.tally
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Default for LeastLoadPolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use openai_protocol::worker::SchedulerLoadSnapshot;
    use smg_worker::{
        identity::basic::WorkerType,
        load::state::{one_rank_load, one_rank_load_reqs_only, TestFeed},
        test_support::no_health_check,
    };

    use super::*;
    use crate::{
        policies::test_support::{fed_pair, make_worker},
        routers::{
            common::snapshot::test_support::worker_of, grpc::backend_client::BasicWorkerBuilder,
        },
    };

    /// The selection's debug line names the worker it selected masked.
    #[test]
    fn the_selection_line_names_the_worker_masked() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let workers = [
            make_worker("http://user:s3cret@a:8000/v1?token=s3cret"),
            make_worker("http://user:s3cret@b:8000/v1?token=s3cret"),
        ];
        let selected = LeastLoadPolicy::new()
            .select_worker(&workers, &SelectWorkerInfo::default())
            .expect("one of two healthy workers");
        let host = ["a", "b"][selected];
        assert!(logs.contain(&format!(
            "least_load selected http://***@{host}:8000/v1 (score"
        )));
        assert!(!logs.contain("s3cret"));
    }

    /// Invalid or incomplete rank capacity falls back to the fleet input rate.
    #[test]
    fn prefill_uses_only_valid_complete_input_capacity() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://prefill:1")
                .worker_type(WorkerType::Prefill)
                .build(),
        );
        let drain = |load: &WorkerLoadResponse| {
            LeastLoadPolicy::drain_rate(LeastLoadPolicy::live_drain_rate(&prefill, load), 9_000.0)
        };
        let mut load = one_rank_load(10_000, 0.0, 0.5);
        // Input capacity remains usable between batches, with no running requests.
        load.loads[0].num_running_reqs = 0;
        for rate in [
            None,
            Some(0.0),
            Some(-1.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            load.loads[0].prefill_throughput = rate;
            assert_eq!(drain(&load), 9_000.0);
        }
        load.loads[0].prefill_throughput = Some(5_000.0);
        assert_eq!(drain(&load), 5_000.0);
        load.dp_rank_count = 2;
        assert_eq!(drain(&load), 9_000.0);
        let mut second = load.loads[0].clone();
        second.dp_rank = 1;
        second.prefill_throughput = Some(7_000.0);
        load.loads.push(second);
        assert_eq!(drain(&load), 12_000.0);
        load.loads[1].prefill_throughput = None;
        assert_eq!(drain(&load), 9_000.0);
        for rank in &mut load.loads {
            rank.prefill_throughput = Some(f64::MAX);
        }
        assert_eq!(drain(&load), 9_000.0);
        load.loads.clear();
        assert_eq!(drain(&load), 9_000.0);
    }

    /// Finite per-worker rates can overflow when summed; unmeasured peers must
    /// still price their queued work at a finite, positive fallback rate.
    #[test]
    fn prefill_fleet_rate_overflow_uses_configured_capacity() {
        let policy = LeastLoadPolicy::with_params(0.15, 1024, 4_000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = ["http://p1:1", "http://p2:2", "http://p3:3"]
            .into_iter()
            .map(|url| {
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .worker_type(WorkerType::Prefill)
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect();
        for (measured, expected) in [(5_000.0, 5_000.0), (f64::MAX, 4_000.0)] {
            let loads = workers
                .iter()
                .enumerate()
                .map(|(index, worker)| {
                    let mut load = one_rank_load(1_000, 0.0, 0.0);
                    load.loads[0].prefill_throughput = (index < 2).then_some(measured);
                    (worker.url().to_string(), load)
                })
                .collect();
            feed.publish(&loads);
            let candidates = policy.resolve_for_test(&workers, &[0, 1, 2]);
            let inputs = policy.score_inputs(&workers, &candidates);
            assert_eq!(inputs.nominal_throughput, expected);
            assert_eq!(
                policy.score(&workers[2], &candidates[2], &inputs),
                2_024.0 / expected
            );
        }
    }

    /// A mixed prefill pool, each worker's load read through its own
    /// engine's `GetLoads` conversion: a measured worker is priced on its
    /// own rate whichever engine reported it, so the faster one wins with
    /// four times the queued work; a worker whose conversion carries no
    /// measurement is priced at the fleet's measured mean, not at the
    /// configured default (which would hand the pick to its slower peer).
    #[test]
    fn a_mixed_fleet_prices_measured_workers_alike_and_unmeasured_ones_at_the_mean() {
        use smg_grpc_client::{sglang_proto, tokenspeed_proto};
        let report = |snapshot: SchedulerLoadSnapshot| WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![snapshot],
            ..Default::default()
        };
        let measured_fast = report(SchedulerLoadSnapshot::from(sglang_proto::SchedulerLoad {
            num_running_reqs: 1,
            num_waiting_uncached_tokens: 8_000,
            prefill_throughput: Some(40_000.0),
            ..Default::default()
        }));
        let measured_slow = report(SchedulerLoadSnapshot::from(
            tokenspeed_proto::SchedulerLoad {
                num_running_reqs: 1,
                num_waiting_uncached_tokens: 2_000,
                prefill_throughput: Some(4_000.0),
                ..Default::default()
            },
        ));
        let unmeasured = report(SchedulerLoadSnapshot::from(
            tokenspeed_proto::SchedulerLoad {
                num_running_reqs: 1,
                num_waiting_uncached_tokens: 2_000,
                ..Default::default()
            },
        ));
        for (peer, peer_score, expected) in [
            (measured_slow, 3_024.0 / 4_000.0, 0),
            (unmeasured, 3_024.0 / 40_000.0, 1),
        ] {
            let policy = LeastLoadPolicy::with_params(0.15, 1024, 1_000.0);
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            let workers: Vec<Arc<dyn Worker>> = ["http://p1:1", "http://p2:2"]
                .into_iter()
                .map(|url| worker_of(url, WorkerType::Prefill))
                .collect();
            feed.publish(&HashMap::from([
                (workers[0].url().to_string(), measured_fast.clone()),
                (workers[1].url().to_string(), peer),
            ]));
            let candidates = policy.resolve_for_test(&workers, &[0, 1]);
            let inputs = policy.score_inputs(&workers, &candidates);
            assert_eq!(
                policy.score(&workers[0], &candidates[0], &inputs),
                9_024.0 / 40_000.0
            );
            assert_eq!(
                policy.score(&workers[1], &candidates[1], &inputs),
                peer_score
            );
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(expected)
            );
        }
    }

    /// Prefill scores and missing-peer estimates must not track output-token rates.
    #[test]
    fn prefill_ignores_generation_rate() {
        let policy = LeastLoadPolicy::with_params(0.15, 1024, 4_000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = ["http://prefill:1", "http://missing:2"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Prefill))
            .collect();
        workers[1].increment_load();
        for generated in [0.0, 0.5, 10_000.0] {
            feed.publish(&HashMap::from([(
                workers[0].url().to_string(),
                one_rank_load(10_000, 0.0, generated),
            )]));
            let candidates = policy.resolve_for_test(&workers, &[0, 1]);
            let inputs = policy.score_inputs(&workers, &candidates);
            assert_eq!(inputs.nominal_throughput, 4_000.0);
            // 10,000 queued plus the fixture's one running request at p̄.
            let prefill = (10_000.0 + 1024.0) / 4_000.0;
            assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), prefill);
            assert_eq!(
                policy.score(&workers[1], &candidates[1], &inputs),
                prefill + 1024.0 / 4_000.0
            );
        }
    }

    /// Decode scores and missing-peer estimates ignore batch-dependent
    /// generation throughput and drain at the configured default rate.
    #[test]
    fn decode_ignores_generation_rate() {
        let policy = LeastLoadPolicy::with_params(0.15, 1024, 4_000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = ["http://decode:1", "http://missing:2"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Decode))
            .collect();
        workers[1].increment_load();
        for generated in [0.0, 0.5, 10_000.0] {
            let mut load = one_rank_load(10_000, 0.0, generated);
            load.loads[0].prefill_throughput = Some(99_000.0);
            assert_eq!(
                LeastLoadPolicy::live_drain_rate(&workers[0], &load),
                None,
                "decode workers must not use gen_throughput or prefill_throughput as live drain rate"
            );
            feed.publish(&HashMap::from([(workers[0].url().to_string(), load)]));
            let candidates = policy.resolve_for_test(&workers, &[0, 1]);
            let inputs = policy.score_inputs(&workers, &candidates);
            assert_eq!(inputs.nominal_throughput, 4_000.0);
            // 10,000 queued plus the fixture's one running request at p̄.
            let expected = (10_000.0 + 1024.0) / 4_000.0;
            assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), expected);
            assert_eq!(
                policy.score(&workers[1], &candidates[1], &inputs),
                expected + 1024.0 / 4_000.0
            );
        }
    }

    /// A busy decode worker reporting higher aggregate `gen_throughput` must
    /// not pull long-prompt or short-prompt bursts away from a lighter peer.
    #[test]
    fn busy_decode_worker_does_not_attract_traffic_through_higher_gen_throughput() {
        let decode_load = |running: i32, waiting: i32, usage: f64, gen_tp: f64| {
            let mut load = one_rank_load(0, usage, gen_tp);
            load.loads[0].num_running_reqs = running;
            load.loads[0].num_waiting_reqs = waiting;
            load
        };
        let workers: Vec<Arc<dyn Worker>> = ["http://decode-busy:1", "http://decode-light:2"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Decode))
            .collect();
        let snapshot = HashMap::from([
            (
                workers[0].url().to_string(),
                decode_load(54, 7, 0.60, 1_620.0),
            ),
            (
                workers[1].url().to_string(),
                decode_load(14, 0, 0.11, 420.0),
            ),
        ]);

        // Long-context (128k) burst between polls: dividing by gen_throughput
        // would price 128k at +305s on the light worker vs +79s on the busy
        // worker, sending 4 of 5 dispatches to the busy worker.
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        feed.publish(&snapshot);
        let long_prompt = vec![1u32; 128_000];
        let long_info = SelectWorkerInfo {
            tokens: Some(&long_prompt),
            ..Default::default()
        };
        let long_picks: Vec<usize> = (0..5)
            .map(|_| {
                policy
                    .select_worker(&workers, &long_info)
                    .expect("a healthy decode worker")
            })
            .collect();
        assert_eq!(
            long_picks,
            vec![1, 0, 1, 0, 1],
            "long-prompt burst must start on the light decode worker and water-fill evenly"
        );

        // Short-prompt burst between polls: the lighter worker must absorb
        // dispatches until its load catches up to the busier peer.
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        feed.publish(&snapshot);
        for step in 0..20 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(1),
                "step {step} should route to the lighter decode worker"
            );
        }
    }

    /// Long-context decode requests keep their active KV footprint visible
    /// after poll release: a burst of 45.5k-token requests steers to the
    /// lighter decode peer until its KV occupancy catches up instead of
    /// alternating 50/50 into a nearly full worker.
    #[test]
    fn decode_active_kv_tokens_prevent_long_context_poll_cliff_and_steer_bursts_to_lighter_peer() {
        use smg_worker::worker::LoadTelemetry;

        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-heavy:8000", WorkerType::Decode),
            worker_of("http://decode-light:8000", WorkerType::Decode),
        ];

        // Heavy decode holds 3 x 45.5k active KV tokens (~62% KV); light is idle.
        let mut heavy = one_rank_load(0, 136_557.0 / 220_783.0, 600.0);
        heavy.loads[0].num_running_reqs = 3;
        heavy.loads[0].num_used_tokens = 136_557;
        heavy.loads[0].max_total_num_tokens = 220_783;

        let mut light = one_rank_load(0, 0.0, 0.0);
        light.loads[0].num_running_reqs = 0;
        light.loads[0].num_used_tokens = 0;
        light.loads[0].max_total_num_tokens = 220_783;

        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), heavy),
            (workers[1].url().to_string(), light),
        ]));

        let prompt = vec![1u32; 45_519];
        let info = SelectWorkerInfo {
            tokens: Some(&prompt),
            ..Default::default()
        };
        // First 4 dispatches all go to the idle decode worker (0 -> 45.5k ->
        // 91.0k -> 136.6k -> 182.1k; at 136.6k tie on tokens, heavy still has
        // higher KV barrier). The 5th dispatch then balances onto heavy.
        let picks: Vec<Option<usize>> = (0..5)
            .map(|_| policy.select_worker(&workers, &info))
            .collect();
        assert_eq!(
            picks,
            vec![Some(1), Some(1), Some(1), Some(1), Some(0)],
            "light decode worker must absorb long-context burst until KV catches up"
        );

        // Poll-release continuity: once a newer report sampled after the
        // dispatches releases light's 4 x 45.5k credit and moves those tokens
        // into `token_usage`, light must remain heavier than heavy (4 vs 3)
        // instead of dropping back to `4 * 1024`.
        for _ in 0..4 {
            workers[1].increment_load();
        }
        for _ in 0..3 {
            workers[0].increment_load();
        }
        let mut heavy_after = one_rank_load(0, 136_557.0 / 220_783.0, 600.0);
        heavy_after.loads[0].num_running_reqs = 3;
        heavy_after.loads[0].num_used_tokens = 136_557;
        heavy_after.loads[0].max_total_num_tokens = 220_783;
        let mut light_after = one_rank_load(0, 182_076.0 / 220_783.0, 800.0);
        light_after.loads[0].num_running_reqs = 4;
        light_after.loads[0].num_used_tokens = 182_076;
        light_after.loads[0].max_total_num_tokens = 220_783;
        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), heavy_after),
            (workers[1].url().to_string(), light_after),
        ]));
        assert_eq!(policy.load_state_for_test(workers[1].url()), (true, 0, 0));
        assert_eq!(
            policy.select_worker(&workers, &info),
            Some(0),
            "after poll releases credit into active KV, light (182k) must not drop below heavy (136.6k)"
        );

        // Core-only event push during PD decode transfer queue keeps full
        // active KV visible even when disaggregation telemetry is omitted.
        let handoff_policy = LeastLoadPolicy::new();
        let handoff_feed = TestFeed::attached_to(|rx| handoff_policy.set_load_receiver(rx));
        let handoff_workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-transfer:8000", WorkerType::Decode),
            worker_of("http://decode-idle:8000", WorkerType::Decode),
        ];
        for _ in 0..4 {
            handoff_workers[0].increment_load();
        }
        let transfer_usage = 260_000.0 / 733_386.0;
        let mut transfer = one_rank_load(0, transfer_usage, 0.0);
        transfer.loads[0].num_running_reqs = 0;
        transfer.loads[0].num_waiting_reqs = 0;
        transfer.loads[0].decode_queue_reqs = None;
        transfer.loads[0].num_used_tokens = 0;
        transfer.loads[0].max_total_num_tokens = 733_386;
        transfer.loads[0].kept = LoadTelemetry::USED_TOKENS | LoadTelemetry::DISAGGREGATION;
        let mut idle = one_rank_load(0, 0.0, 0.0);
        idle.loads[0].num_running_reqs = 0;
        idle.loads[0].num_used_tokens = 0;
        idle.loads[0].max_total_num_tokens = 733_386;
        handoff_feed.publish(&HashMap::from([
            (handoff_workers[0].url().to_string(), transfer),
            (handoff_workers[1].url().to_string(), idle),
        ]));
        let hc = handoff_policy.resolve_for_test(&handoff_workers, &[0, 1]);
        let hi = handoff_policy.score_inputs(&handoff_workers, &hc);
        let transfer_score = handoff_policy.score(&handoff_workers[0], &hc[0], &hi);
        let expected_transfer = (260_000.0 + 4.0 * 1024.0) / DEFAULT_THROUGHPUT
            + 0.15 * transfer_usage / (1.0 - transfer_usage);
        assert!(
            (transfer_score - expected_transfer).abs() < 1e-4,
            "transfer-queue core-only push must keep active KV visible: got {transfer_score}, expected {expected_transfer}"
        );
    }

    /// Adding a queued waiter strictly increases wait, and prealloc handoffs
    /// with `active_kv = 0` stay billed as unaccounted in-flight requests
    /// rather than scoring zero.
    #[test]
    fn decode_active_kv_keeps_waiter_monotonicity_and_charges_prealloc_handoffs() {
        let mono_policy = LeastLoadPolicy::new();
        let mono_feed = TestFeed::attached_to(|rx| mono_policy.set_load_receiver(rx));
        let mono_workers: Vec<Arc<dyn Worker>> =
            vec![worker_of("http://decode-mono:8000", WorkerType::Decode)];
        for _ in 0..2 {
            mono_workers[0].increment_load();
        }
        let mut no_waiter = one_rank_load(0, 90_000.0 / 220_000.0, 200.0);
        no_waiter.loads[0].num_running_reqs = 1;
        no_waiter.loads[0].num_waiting_reqs = 0;
        no_waiter.loads[0].num_used_tokens = 90_000;
        no_waiter.loads[0].max_total_num_tokens = 220_000;
        mono_feed.publish(&HashMap::from([(
            mono_workers[0].url().to_string(),
            no_waiter.clone(),
        )]));
        let c0 = mono_policy.resolve_for_test(&mono_workers, &[0]);
        let i0 = mono_policy.score_inputs(&mono_workers, &c0);
        assert!(i0.decode_uses_active_kv);
        let s_no_waiter = mono_policy.score(&mono_workers[0], &c0[0], &i0);

        mono_workers[0].increment_load(); // 3 in-flight = 1 running + 1 waiting + 1 unaccounted
        let mut with_waiter = no_waiter;
        with_waiter.loads[0].num_waiting_reqs = 1;
        mono_feed.publish(&HashMap::from([(
            mono_workers[0].url().to_string(),
            with_waiter,
        )]));
        let c1 = mono_policy.resolve_for_test(&mono_workers, &[0]);
        let i1 = mono_policy.score_inputs(&mono_workers, &c1);
        let s_with_waiter = mono_policy.score(&mono_workers[0], &c1[0], &i1);
        assert!(
            ((s_with_waiter - s_no_waiter) - (1024.0 / DEFAULT_THROUGHPUT)).abs() < 1e-6,
            "adding a waiter must increase wait by +1024/2000s, got {}",
            s_with_waiter - s_no_waiter
        );

        // Prealloc handoffs: 4 in-flight, 0 running, 0 waiting, 4 prealloc
        // (`active_kv = 0`) must still be billed as 4 * 1024 tokens, never 0.
        let prealloc_policy = LeastLoadPolicy::new();
        let prealloc_feed = TestFeed::attached_to(|rx| prealloc_policy.set_load_receiver(rx));
        let prealloc_workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-prealloc:8000", WorkerType::Decode),
            worker_of("http://decode-idle-peer:8000", WorkerType::Decode),
        ];
        for _ in 0..4 {
            prealloc_workers[0].increment_load();
        }
        let mut prealloc = one_rank_load(0, 0.0, 0.0);
        prealloc.loads[0].num_running_reqs = 0;
        prealloc.loads[0].num_waiting_reqs = 0;
        prealloc.loads[0].decode_queue_reqs = Some(4);
        prealloc.loads[0].num_used_tokens = 0;
        prealloc.loads[0].max_total_num_tokens = 733_386;
        let mut idle = one_rank_load(0, 0.0, 0.0);
        idle.loads[0].num_running_reqs = 0;
        idle.loads[0].max_total_num_tokens = 733_386;
        prealloc_feed.publish(&HashMap::from([
            (prealloc_workers[0].url().to_string(), prealloc),
            (prealloc_workers[1].url().to_string(), idle),
        ]));
        let pc = prealloc_policy.resolve_for_test(&prealloc_workers, &[0, 1]);
        let pi = prealloc_policy.score_inputs(&prealloc_workers, &pc);
        assert!(pi.decode_uses_active_kv);
        let prealloc_score = prealloc_policy.score(&prealloc_workers[0], &pc[0], &pi);
        let expected_prealloc = (4.0 * 1024.0) / DEFAULT_THROUGHPUT;
        assert!(
            (prealloc_score - expected_prealloc).abs() < 1e-6,
            "prealloc handoffs must stay charged at 4 * 1024 tokens: got {prealloc_score}, expected {expected_prealloc}"
        );
        assert_eq!(
            prealloc_policy.select_worker(&prealloc_workers, &SelectWorkerInfo::default()),
            Some(1),
            "idle peer must beat a worker holding 4 prealloc handoffs"
        );

        // Fresh KV-holding transfer-queue requests reconcile to 0 unaccounted:
        // 5 in-flight = 0 running + 2 waiters + 3 KV-holding transfers ->
        // 260_000 + 2 * 1024 = 262_048 tokens (not 265_120).
        let xfer_policy = LeastLoadPolicy::new();
        let xfer_feed = TestFeed::attached_to(|rx| xfer_policy.set_load_receiver(rx));
        let xfer_workers: Vec<Arc<dyn Worker>> =
            vec![worker_of("http://decode-xfer:8000", WorkerType::Decode)];
        for _ in 0..5 {
            xfer_workers[0].increment_load();
        }
        let kv_usage = 260_000.0 / 733_386.0;
        let mut xfer = one_rank_load(0, kv_usage, 0.0);
        xfer.loads[0].num_running_reqs = 0;
        xfer.loads[0].num_waiting_reqs = 2;
        xfer.loads[0].decode_queue_reqs = Some(3);
        xfer.loads[0].decode_transfer_queue_reqs = 3;
        xfer.loads[0].num_used_tokens = 260_000;
        xfer.loads[0].max_total_num_tokens = 733_386;
        xfer_feed.publish(&HashMap::from([(xfer_workers[0].url().to_string(), xfer)]));
        let xc = xfer_policy.resolve_for_test(&xfer_workers, &[0]);
        let xi = xfer_policy.score_inputs(&xfer_workers, &xc);
        let expected_xfer =
            (260_000.0 + 2.0 * 1024.0) / DEFAULT_THROUGHPUT + 0.15 * kv_usage / (1.0 - kv_usage);
        let actual_xfer = xfer_policy.score(&xfer_workers[0], &xc[0], &xi);
        assert!(
            (actual_xfer - expected_xfer).abs() < 1e-4,
            "KV-holding transfers must not be double-billed: got {actual_xfer}, expected {expected_xfer}"
        );
    }

    /// Total active KV preserves DP=4 poll-release continuity, skips partial DP
    /// reports, TokenSpeed workers (including idle native ranks carrying a
    /// retained `active_token_usage`), and nested-gateway fleet rollups, while
    /// keeping core-only pushed records eligible.
    #[test]
    fn decode_total_active_kv_handles_dp4_continuity_tokenspeed_fleet_rollup_and_core_only() {
        use smg_worker::{identity::basic::RuntimeType, worker::LoadTelemetry};

        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let dp_worker = worker_of("http://decode-dp:8000", WorkerType::Decode);
        let native_ts_idle: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://decode-ts-idle:8000")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::TokenSpeed)
                .build(),
        );
        let legacy_ts: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://decode-ts-legacy:8000")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::TokenSpeed)
                .build(),
        );

        let make_rank = |dp_rank: i32, running: i32, used: i32, max: i32| {
            let mut r = one_rank_load(0, used as f64 / max as f64, 200.0)
                .loads
                .pop()
                .unwrap();
            r.dp_rank = dp_rank;
            r.num_running_reqs = running;
            r.num_used_tokens = used;
            r.max_total_num_tokens = max;
            r
        };

        // Complete DP=4 worker with 45k on rank 0 and 0 on ranks 1..3 keeps the
        // full 45k total across poll release (no 4x drop to 11.25k).
        let dp4_full = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: vec![
                make_rank(0, 1, 45_000, 200_000),
                make_rank(1, 0, 0, 200_000),
                make_rank(2, 0, 0, 200_000),
                make_rank(3, 0, 0, 200_000),
            ],
            ..Default::default()
        };
        let mut ts_idle_load = one_rank_load(0, 0.1, 0.0);
        ts_idle_load.loads[0].num_running_reqs = 0;
        ts_idle_load.loads[0].max_total_num_tokens = 200_000;
        ts_idle_load.loads[0].active_token_usage = Some(0.1);
        let ts_legacy_load = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![make_rank(0, 1, 100_000, 200_000)],
            ..Default::default()
        };
        feed.publish(&HashMap::from([
            (dp_worker.url().to_string(), dp4_full),
            (native_ts_idle.url().to_string(), ts_idle_load),
            (legacy_ts.url().to_string(), ts_legacy_load),
        ]));
        let c_dp = policy.resolve_for_test(std::slice::from_ref(&dp_worker), &[0]);
        assert_eq!(c_dp[0].report.unwrap().active_kv_tokens, Some(45_000.0));
        // TokenSpeed decode workers opt out of active-KV pricing altogether so
        // an idle native rank with retained `active_token_usage = Some(0.1)`
        // stays on `running * mean_prefill_tokens` (`0` when idle).
        let c_ts_idle = policy.resolve_for_test(std::slice::from_ref(&native_ts_idle), &[0]);
        assert_eq!(c_ts_idle[0].report.unwrap().active_kv_tokens, None);
        // Legacy TokenSpeed also opts out -> None.
        let c_ts_legacy = policy.resolve_for_test(std::slice::from_ref(&legacy_ts), &[0]);
        assert_eq!(c_ts_legacy[0].report.unwrap().active_kv_tokens, None);
        // Idle native TokenSpeed (stale 10% usage, 0 running) still beats a
        // busy TokenSpeed peer (1 running) under the fallback.
        let ts_pool: Vec<Arc<dyn Worker>> = vec![native_ts_idle.clone(), legacy_ts.clone()];
        let ts_c = policy.resolve_for_test(&ts_pool, &[0, 1]);
        let ts_i = policy.score_inputs(&ts_pool, &ts_c);
        assert!(
            policy.score(&ts_pool[0], &ts_c[0], &ts_i) < policy.score(&ts_pool[1], &ts_c[1], &ts_i),
            "idle native TokenSpeed worker must beat busy peer on running*p_bar fallback"
        );

        // Partial DP report (2 of 4 ranks) fails lists_every_rank() -> None.
        let dp4_partial = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: vec![
                make_rank(0, 1, 45_000, 200_000),
                make_rank(1, 0, 0, 200_000),
            ],
            ..Default::default()
        };
        feed.publish(&HashMap::from([(dp_worker.url().to_string(), dp4_partial)]));
        let c_partial = policy.resolve_for_test(std::slice::from_ref(&dp_worker), &[0]);
        assert_eq!(c_partial[0].report.unwrap().active_kv_tokens, None);

        // Nested-gateway fleet rollup sets `rank.worker = Some(...)` -> None.
        let mut rollup_rank = make_rank(0, 1, 100_000, 200_000);
        rollup_rank.worker = Some("http://child-tokenspeed:8000".to_string());
        let fleet_rollup = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![rollup_rank],
            ..Default::default()
        };
        feed.publish(&HashMap::from([(
            dp_worker.url().to_string(),
            fleet_rollup,
        )]));
        let c_rollup = policy.resolve_for_test(std::slice::from_ref(&dp_worker), &[0]);
        assert_eq!(c_rollup[0].report.unwrap().active_kv_tokens, None);

        // Idle-to-busy pushed core-only record derives 45k from fresh token_usage.
        let mut kept_load = one_rank_load(0, 0.225, 100.0);
        kept_load.loads[0].num_running_reqs = 1;
        kept_load.loads[0].num_used_tokens = 0;
        kept_load.loads[0].max_total_num_tokens = 200_000;
        kept_load.loads[0].kept = LoadTelemetry::USED_TOKENS;
        kept_load.loads[0].kept_used_tokens_age_ms = Some(500);
        feed.publish(&HashMap::from([(dp_worker.url().to_string(), kept_load)]));
        let c_kept = policy.resolve_for_test(&[dp_worker], &[0]);
        assert_eq!(c_kept[0].report.unwrap().active_kv_tokens, Some(45_000.0));

        // Heterogeneous DP widths: a DP=2 worker holding 6k + 6k = 12k active
        // KV drains at 2 * DEFAULT_THROUGHPUT (3.0s) and beats a DP=1 worker
        // holding 10k active KV (5.0s).
        let het_policy = LeastLoadPolicy::new();
        let het_feed = TestFeed::attached_to(|rx| het_policy.set_load_receiver(rx));
        let het_workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-dp2:8000", WorkerType::Decode),
            worker_of("http://decode-dp1:8000", WorkerType::Decode),
        ];
        let dp2_report = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                make_rank(0, 1, 6_000, 200_000),
                make_rank(1, 1, 6_000, 200_000),
            ],
            ..Default::default()
        };
        let dp1_report = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![make_rank(0, 1, 10_000, 200_000)],
            ..Default::default()
        };
        het_feed.publish(&HashMap::from([
            (het_workers[0].url().to_string(), dp2_report),
            (het_workers[1].url().to_string(), dp1_report.clone()),
        ]));
        let hc = het_policy.resolve_for_test(&het_workers, &[0, 1]);
        let hi = het_policy.score_inputs(&het_workers, &hc);
        assert!(
            het_policy.score(&het_workers[0], &hc[0], &hi)
                < het_policy.score(&het_workers[1], &hc[1], &hi),
            "DP=2 worker (6k+6k across 2 ranks) must beat DP=1 worker (10k on 1 rank)"
        );
        assert_eq!(
            het_policy.select_worker(&het_workers, &SelectWorkerInfo::default()),
            Some(0)
        );

        // SGLang attention-DP (`dp_size=1, attn_dp_size=4`): 4 scheduler rows
        // share one TP group, so active KV sums all 4 schedulers for coverage
        // while drain throughput stays at 1 * DEFAULT_THROUGHPUT (not 4x).
        let attn_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://decode-attn-dp:8000")
                .worker_type(WorkerType::Decode)
                .label("attn_dp_size", "4")
                .build(),
        );
        let attn_report = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: vec![
                make_rank(0, 1, 6_000, 200_000),
                make_rank(1, 1, 6_000, 200_000),
                make_rank(2, 1, 6_000, 200_000),
                make_rank(3, 1, 6_000, 200_000),
            ],
            ..Default::default()
        };
        het_feed.publish(&HashMap::from([
            (attn_worker.url().to_string(), attn_report),
            (het_workers[1].url().to_string(), dp1_report.clone()),
        ]));
        let attn_pair = vec![attn_worker, het_workers[1].clone()];
        let ac = het_policy.resolve_for_test(&attn_pair, &[0, 1]);
        assert_eq!(ac[0].report.unwrap().active_kv_tokens, Some(24_000.0));
        assert_eq!(
            (
                ac[0].report.unwrap().decode_dp_ranks,
                ac[0].report.unwrap().decode_attn_dp_width,
            ),
            (4, 4)
        );
        let ai = het_policy.score_inputs(&attn_pair, &ac);
        // 24k / (4/4 * 2000) = 12.0s > 10k / 2000 = 5.0s, so single-rank 10k wins.
        assert!(
            het_policy.score(&attn_pair[0], &ac[0], &ai)
                > het_policy.score(&attn_pair[1], &ac[1], &ai),
            "attention-DP group sharing one TP group must not multiply drain rate by 4x"
        );
        assert_eq!(
            het_policy.select_worker(&attn_pair, &SelectWorkerInfo::default()),
            Some(1)
        );

        // Rank-pinned attention-DP expansion: one pinned rank of a 4-way
        // attention-DP group holding 6k tokens drains at 1/4 * DEFAULT_THROUGHPUT
        // (6k / 500 = 12.0s), matching the grouped result above against 10k (5.0s).
        let pinned_attn: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://decode-attn-pin:8000")
                .worker_type(WorkerType::Decode)
                .dp_config(0, 4)
                .label("attn_dp_size", "4")
                .build(),
        );
        let pinned_attn_report = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![make_rank(0, 1, 6_000, 200_000)],
            ..Default::default()
        };
        het_feed.publish(&HashMap::from([
            (pinned_attn.url().to_string(), pinned_attn_report),
            (het_workers[1].url().to_string(), dp1_report.clone()),
        ]));
        let pinned_pair = vec![pinned_attn, het_workers[1].clone()];
        let pc = het_policy.resolve_for_test(&pinned_pair, &[0, 1]);
        assert_eq!(
            (
                pc[0].report.unwrap().decode_dp_ranks,
                pc[0].report.unwrap().decode_attn_dp_width,
            ),
            (1, 4)
        );
        let pi = het_policy.score_inputs(&pinned_pair, &pc);
        assert!(
            het_policy.score(&pinned_pair[0], &pc[0], &pi)
                > het_policy.score(&pinned_pair[1], &pc[1], &pi),
            "rank-pinned attention-DP rank (6k / 0.25x) must lose to single-rank 10k"
        );
        assert_eq!(
            het_policy.select_worker(&pinned_pair, &SelectWorkerInfo::default()),
            Some(1)
        );

        // Unpinned attention-DP worker with an unverified partial report, a
        // single-row `/metrics` aggregate, or a missing report must stay at
        // neutral 1x (`decode_attn_dp_width == 1`), while a rank-pinned
        // attention-DP worker with a missing report still drains at 1/4x.
        let mut unverified_attn = WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            loads: vec![make_rank(0, 1, 6_000, 200_000)],
            ..Default::default()
        };
        het_feed.publish(&HashMap::from([
            (attn_pair[0].url().to_string(), unverified_attn.clone()),
            (het_workers[1].url().to_string(), dp1_report.clone()),
        ]));
        let uc = het_policy.resolve_for_test(&attn_pair, &[0, 1]);
        assert_eq!(
            (
                uc[0].report.unwrap().decode_dp_ranks,
                uc[0].report.unwrap().decode_attn_dp_width,
            ),
            (1, 1)
        );
        unverified_attn.dp_rank_count_unverified = false;
        het_feed.publish(&HashMap::from([
            (attn_pair[0].url().to_string(), unverified_attn),
            (het_workers[1].url().to_string(), dp1_report.clone()),
        ]));
        let agg = het_policy.resolve_for_test(&attn_pair, &[0, 1]);
        assert_eq!(
            (
                agg[0].report.unwrap().decode_dp_ranks,
                agg[0].report.unwrap().decode_attn_dp_width,
            ),
            (1, 1)
        );

        // Missing-report parity: an unpinned attention-DP worker with 2 live
        // in-flight requests drains at 1x (1.024s above baseline), beating a
        // rank-pinned attention-DP worker with 1 live in-flight request at
        // 1/4x (2.048s above baseline).
        let dark_unpinned = Arc::new(
            BasicWorkerBuilder::new("http://decode-attn-dark-group:8000")
                .worker_type(WorkerType::Decode)
                .label("attn_dp_size", "4")
                .build(),
        );
        dark_unpinned.increment_load();
        dark_unpinned.increment_load();
        let dark_pinned = Arc::new(
            BasicWorkerBuilder::new("http://decode-attn-dark-pin:8000")
                .worker_type(WorkerType::Decode)
                .dp_config(0, 4)
                .label("attn_dp_size", "4")
                .build(),
        );
        dark_pinned.increment_load();
        het_feed.publish(&HashMap::from([(
            het_workers[1].url().to_string(),
            dp1_report,
        )]));
        let dark_pool: Vec<Arc<dyn Worker>> =
            vec![het_workers[1].clone(), dark_unpinned, dark_pinned];
        let dc = het_policy.resolve_for_test(&dark_pool, &[0, 1, 2]);
        let di = het_policy.score_inputs(&dark_pool, &dc);
        assert!(
            het_policy.score(&dark_pool[1], &dc[1], &di)
                < het_policy.score(&dark_pool[2], &dc[2], &di),
            "unpinned dark attn-DP worker (2 req / 1x) must beat rank-pinned dark attn-DP worker (1 req / 0.25x)"
        );

        // Multi-rank pushed report: an idle heartbeat on rank 1 keeps rank 0's
        // unchanged 3 KV-holding transfers (90k active KV) reconciled against
        // the 3 live in-flight requests without double-charging them.
        let t_now = Instant::now();
        let t_old = t_now - std::time::Duration::from_secs(1);
        let mut rank0_xfer = make_rank(0, 0, 90_000, 200_000);
        rank0_xfer.sampled_at = Some(t_old);
        rank0_xfer.decode_transfer_queue_reqs = 3;
        let mut rank1_idle = make_rank(1, 0, 0, 200_000);
        rank1_idle.sampled_at = Some(t_now);
        let mut pushed_xfer = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![rank0_xfer, rank1_idle],
            ..Default::default()
        };
        pushed_xfer.sampled_at = Some(t_now);
        let xfer_facts = het_policy
            .report_facts(&het_workers[0], &pushed_xfer, true)
            .expect("valid report");
        assert_eq!(xfer_facts.decode_transfer_requests, 3);
        assert_eq!(xfer_facts.active_kv_tokens, Some(90_000.0));
        let xfer_worker = Arc::new(
            BasicWorkerBuilder::new("http://decode-dp2-push-xfer:8000")
                .worker_type(WorkerType::Decode)
                .build(),
        );
        for _ in 0..3 {
            xfer_worker.increment_load();
        }
        let xfer_ref = Arc::new(
            BasicWorkerBuilder::new("http://decode-dp2-push-ref:8000")
                .worker_type(WorkerType::Decode)
                .build(),
        );
        let mut ref_report = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                make_rank(0, 0, 90_000, 200_000),
                make_rank(1, 0, 0, 200_000),
            ],
            ..Default::default()
        };
        ref_report.loads[0].num_running_reqs = 3;
        for _ in 0..3 {
            xfer_ref.increment_load();
        }
        het_feed.publish(&HashMap::from([
            (xfer_worker.url().to_string(), pushed_xfer),
            (xfer_ref.url().to_string(), ref_report),
        ]));
        let xfer_pool: Vec<Arc<dyn Worker>> = vec![xfer_worker, xfer_ref];
        let xc = het_policy.resolve_for_test(&xfer_pool, &[0, 1]);
        let xi = het_policy.score_inputs(&xfer_pool, &xc);
        assert!(
            (het_policy.score(&xfer_pool[0], &xc[0], &xi)
                - het_policy.score(&xfer_pool[1], &xc[1], &xi))
            .abs()
                < 1e-6,
            "idle rank-1 heartbeat must not double-charge rank-0's 3 unchanged transfers"
        );

        // Multi-rank credit release: if rank 0's old 1k transfer finishes and a
        // new 45k request is dispatched before rank 0 reports again, an idle
        // rank-1 heartbeat must not release the 45k dispatch credit (cutoff is
        // the oldest participating rank sample, rank 0's `t_old`).
        let stale_xfer_worker = worker_of("http://decode-dp2-stale-xfer:8000", WorkerType::Decode);
        let stale_busy_peer = worker_of("http://decode-dp2-stale-peer:8000", WorkerType::Decode);
        let t_rank0 = Instant::now() - std::time::Duration::from_secs(2);
        let mut stale_r0 = make_rank(0, 0, 1_024, 200_000);
        stale_r0.sampled_at = Some(t_rank0);
        stale_r0.decode_transfer_queue_reqs = 1;
        let mut peer_load = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![make_rank(0, 1, 180_000, 200_000)],
            ..Default::default()
        };
        peer_load.sampled_at = Some(t_rank0);
        let mut initial_stale = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![stale_r0.clone(), make_rank(1, 0, 0, 200_000)],
            ..Default::default()
        };
        initial_stale.loads[1].sampled_at = Some(t_rank0);
        initial_stale.sampled_at = Some(t_rank0);
        het_feed.publish(&HashMap::from([
            (stale_xfer_worker.url().to_string(), initial_stale),
            (stale_busy_peer.url().to_string(), peer_load.clone()),
        ]));
        let stale_pool: Vec<Arc<dyn Worker>> =
            vec![stale_xfer_worker.clone(), stale_busy_peer.clone()];
        let prompt_45k = vec![1u32; 45_000];
        let info_45k = SelectWorkerInfo {
            tokens: Some(&prompt_45k),
            ..Default::default()
        };
        assert_eq!(het_policy.select_worker(&stale_pool, &info_45k), Some(0));
        stale_xfer_worker.increment_load();
        let t_rank1 = Instant::now() + std::time::Duration::from_millis(5);
        let mut fresh_r1 = make_rank(1, 0, 0, 200_000);
        fresh_r1.sampled_at = Some(t_rank1);
        let mut stale_pushed = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![stale_r0, fresh_r1.clone()],
            ..Default::default()
        };
        stale_pushed.sampled_at = Some(t_rank1);
        het_feed.publish(&HashMap::from([
            (stale_xfer_worker.url().to_string(), stale_pushed),
            (stale_busy_peer.url().to_string(), peer_load.clone()),
        ]));
        let sc = het_policy.resolve_for_test(&stale_pool, &[0, 1]);
        assert_eq!(
            sc[0].since_poll_tokens, 45_000,
            "idle rank-1 heartbeat must not release credit for a dispatch newer than rank-0's sample"
        );
        assert_eq!(sc[0].sampled_at, Some(t_rank0));
        // Once rank 0 reports past the dispatch, credit releases cleanly.
        let t_rank0_after = t_rank1 + std::time::Duration::from_millis(5);
        let mut updated_r0 = make_rank(0, 1, 45_000, 200_000);
        updated_r0.sampled_at = Some(t_rank0_after);
        let mut updated_pushed = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![updated_r0, fresh_r1],
            ..Default::default()
        };
        updated_pushed.sampled_at = Some(t_rank0_after);
        het_feed.publish(&HashMap::from([
            (stale_xfer_worker.url().to_string(), updated_pushed),
            (stale_busy_peer.url().to_string(), peer_load),
        ]));
        let sc_after = het_policy.resolve_for_test(&stale_pool, &[0, 1]);
        assert_eq!(sc_after[0].since_poll_tokens, 0);
        assert_eq!(sc_after[0].sampled_at, Some(t_rank1));
    }

    /// Reclaimable prefix cache does not inflate active KV work on decode
    /// workers: an idle cached worker scores 0, and an engine reporting
    /// `active_token_usage` uses its active share rather than total cache.
    #[test]
    fn decode_reclaimable_prefix_cache_does_not_inflate_active_kv_work() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-cached-idle:8000", WorkerType::Decode),
            worker_of("http://decode-active:8000", WorkerType::Decode),
        ];
        let mut idle = one_rank_load(0, 1.0, 0.0);
        idle.loads[0].num_running_reqs = 0;
        idle.loads[0].num_used_tokens = 200_000;
        idle.loads[0].max_total_num_tokens = 200_000;
        idle.loads[0].active_token_usage = Some(0.0);

        let mut active = one_rank_load(0, 1.0, 200.0);
        active.loads[0].num_running_reqs = 1;
        active.loads[0].num_used_tokens = 200_000;
        active.loads[0].max_total_num_tokens = 200_000;
        active.loads[0].active_token_usage = Some(0.25);

        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), idle),
            (workers[1].url().to_string(), active),
        ]));
        let candidates = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &candidates);
        assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), 0.0);
        let active_score = policy.score(&workers[1], &candidates[1], &inputs);
        // 0.25 * 200_000 = 50_000 active tokens -> 50_000 / 2000 + 0.15 * 0.25 / 0.75 = 25.05s.
        assert!(
            (active_score - 25.05).abs() < 1e-6,
            "active_token_usage should price active share only, got {active_score}"
        );
    }

    /// A decode pool mixing a worker with KV capacity and a ratio-only peer
    /// falls back uniformly to `running * mean_prefill_tokens` (and still
    /// charges in-flight handoff requests at `mean_prefill_tokens`) so the
    /// ratio-only peer does not attract traffic by a unit mismatch.
    #[test]
    fn decode_mixed_telemetry_pool_falls_back_to_mean_prefill_consistently() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-grpc:8000", WorkerType::Decode),
            worker_of("http://decode-prom:8000", WorkerType::Decode),
        ];
        // Both run 2 requests; worker 0 reports 100k KV tokens, worker 1 is ratio-only
        // with 3 running requests. Worker 0 must still win under uniform fallback.
        let mut grpc = one_rank_load(0, 0.4, 400.0);
        grpc.loads[0].num_running_reqs = 2;
        grpc.loads[0].num_used_tokens = 100_000;
        grpc.loads[0].max_total_num_tokens = 250_000;

        let mut prom = one_rank_load(0, 0.4, 400.0);
        prom.loads[0].num_running_reqs = 3;
        prom.loads[0].num_used_tokens = 0;
        prom.loads[0].max_total_num_tokens = 0;

        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), grpc),
            (workers[1].url().to_string(), prom.clone()),
        ]));
        let candidates = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &candidates);
        assert!(!inputs.decode_uses_active_kv);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );

        // Mixed-pool handoff case: 4 in-flight transfers with running=0,
        // waiting=0, decode_queue_reqs=Some(4) must still be charged as 4
        // unaccounted requests (4 * 1024 tokens) rather than dropped to 0.
        let handoff_workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-transfer-mix:8000", WorkerType::Decode),
            worker_of("http://decode-prom-mix:8000", WorkerType::Decode),
        ];
        for _ in 0..4 {
            handoff_workers[0].increment_load();
        }
        let mut transfer = one_rank_load(0, 0.4, 0.0);
        transfer.loads[0].num_running_reqs = 0;
        transfer.loads[0].num_waiting_reqs = 0;
        transfer.loads[0].decode_queue_reqs = Some(4);
        transfer.loads[0].decode_transfer_queue_reqs = 4;
        transfer.loads[0].num_used_tokens = 260_000;
        transfer.loads[0].max_total_num_tokens = 733_386;
        feed.publish(&HashMap::from([
            (handoff_workers[0].url().to_string(), transfer),
            (handoff_workers[1].url().to_string(), prom),
        ]));
        let hc = policy.resolve_for_test(&handoff_workers, &[0, 1]);
        assert_eq!(hc[0].report.unwrap().decode_transfer_requests, 4);
        let hi = policy.score_inputs(&handoff_workers, &hc);
        assert!(!hi.decode_uses_active_kv);
        // 4 unaccounted * 1024 = 4096 tokens > 3 running * 1024 = 3072 tokens.
        assert!(
            policy.score(&handoff_workers[0], &hc[0], &hi)
                > policy.score(&handoff_workers[1], &hc[1], &hi),
            "mixed-pool fallback must still bill in-flight handoffs at mean_prefill"
        );

        // Short-context transfer floor: 4 running + 1 KV-holding transfer with
        // 512 active KV tokens and 5 in-flight requests must charge (4 + 1) * p̄
        // = 5120 tokens, losing to a 4-running, 0-transfer peer (4096 tokens).
        let short_workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-short-xfer:8000", WorkerType::Decode),
            worker_of("http://decode-four-run:8000", WorkerType::Decode),
        ];
        for _ in 0..5 {
            short_workers[0].increment_load();
        }
        for _ in 0..4 {
            short_workers[1].increment_load();
        }
        let mut with_xfer = one_rank_load(0, 512.0 / 200_000.0, 0.0);
        with_xfer.loads[0].num_running_reqs = 4;
        with_xfer.loads[0].decode_transfer_queue_reqs = 1;
        with_xfer.loads[0].num_used_tokens = 512;
        with_xfer.loads[0].max_total_num_tokens = 200_000;
        let mut no_xfer = one_rank_load(0, 512.0 / 200_000.0, 0.0);
        no_xfer.loads[0].num_running_reqs = 4;
        no_xfer.loads[0].num_used_tokens = 512;
        no_xfer.loads[0].max_total_num_tokens = 200_000;
        feed.publish(&HashMap::from([
            (short_workers[0].url().to_string(), with_xfer),
            (short_workers[1].url().to_string(), no_xfer),
        ]));
        let sc = policy.resolve_for_test(&short_workers, &[0, 1]);
        let si = policy.score_inputs(&short_workers, &sc);
        assert!(si.decode_uses_active_kv);
        assert!(
            policy.score(&short_workers[0], &sc[0], &si)
                > policy.score(&short_workers[1], &sc[1], &si),
            "reconciled short transfer must stay visible in the running+transfer floor"
        );
    }

    /// Classic `LeastLoadPolicy` and Grand Central `LeastLoad` agree numerically
    /// on decode active-KV scoring (including disjoint waiters + transfers and
    /// mixed-pool fallback) from the same `WorkerLoadResponse`.
    #[test]
    fn decode_active_kv_matches_grand_central_on_transfer_queue_and_mixed_pool() {
        use smg_grand_central::{
            engine::{
                Candidate as GcCandidate, RequestFacts, Role, Scorer, SignalSource, WorkerId,
            },
            load::load_row,
            policies::least_load::LeastLoad as GcLeastLoad,
        };

        let normalize = |costs: [f32; 3]| -> [f32; 3] {
            let lo = costs.into_iter().fold(f32::INFINITY, f32::min);
            let hi = costs.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let span = hi - lo;
            costs.map(|c| 1.0 - (c - lo) / span)
        };

        let now = Instant::now();
        let classic = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| classic.set_load_receiver(rx));
        let gc = GcLeastLoad::new(0.15, 1024, DEFAULT_THROUGHPUT as f32);

        let workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://decode-parity-mid:8000", WorkerType::Decode),
            worker_of("http://decode-parity-low:8000", WorkerType::Decode),
            worker_of("http://decode-parity-high:8000", WorkerType::Decode),
        ];
        // Peer 0: 5 in-flight = 0 running + 2 waiters + 3 KV-holding transfers (0 unaccounted).
        for _ in 0..5 {
            workers[0].increment_load();
        }
        for _ in 0..2 {
            workers[1].increment_load();
        }
        for _ in 0..3 {
            workers[2].increment_load();
        }
        let mut transfer = one_rank_load(0, 260_000.0 / 733_386.0, 0.0);
        transfer.loads[0].num_running_reqs = 0;
        transfer.loads[0].num_waiting_reqs = 2;
        transfer.loads[0].decode_queue_reqs = Some(3);
        transfer.loads[0].decode_transfer_queue_reqs = 3;
        transfer.loads[0].num_used_tokens = 260_000;
        transfer.loads[0].max_total_num_tokens = 733_386;

        let mut low_peer = one_rank_load(0, 150_000.0 / 733_386.0, 400.0);
        low_peer.loads[0].num_running_reqs = 2;
        low_peer.loads[0].num_used_tokens = 150_000;
        low_peer.loads[0].max_total_num_tokens = 733_386;

        let mut high_peer = one_rank_load(0, 350_000.0 / 733_386.0, 600.0);
        high_peer.loads[0].num_running_reqs = 3;
        high_peer.loads[0].num_used_tokens = 350_000;
        high_peer.loads[0].max_total_num_tokens = 733_386;

        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), transfer.clone()),
            (workers[1].url().to_string(), low_peer.clone()),
            (workers[2].url().to_string(), high_peer.clone()),
        ]));
        let c_candidates = classic.resolve_for_test(&workers, &[0, 1, 2]);
        let c_inputs = classic.score_inputs(&workers, &c_candidates);
        let classic_norm = normalize([
            classic.score(&workers[0], &c_candidates[0], &c_inputs) as f32,
            classic.score(&workers[1], &c_candidates[1], &c_inputs) as f32,
            classic.score(&workers[2], &c_candidates[2], &c_inputs) as f32,
        ]);

        let gc_candidate = |id: u64, in_flight: u32, report: &WorkerLoadResponse| {
            let mut c = GcCandidate::default();
            c.id = WorkerId(id);
            c.role = Role::Decode;
            c.in_flight = in_flight;
            c.load = Some(load_row(report, Role::Decode, now, now, SignalSource::Poll));
            c
        };
        let mut gc_pool = [
            gc_candidate(0, 5, &transfer),
            gc_candidate(1, 2, &low_peer),
            gc_candidate(2, 3, &high_peer),
        ];
        let mut gc_norm = [0.0f32; 3];
        gc.score(&RequestFacts::default(), &gc_pool, &[0, 1, 2], &mut gc_norm);
        for i in 0..3 {
            assert!(
                (classic_norm[i] - gc_norm[i]).abs() < 1e-3,
                "Classic and Grand Central must agree on active-KV score[{i}]: classic={classic_norm:?}, gc={gc_norm:?}"
            );
        }

        // Mixed-pool parity: replacing peer 2 with a ratio-only peer (3 running)
        // must price peer 0 (2 waiters + 3 unaccounted = 5120) above peer 2 (3072)
        // and peer 1 (2048) identically on both scorers.
        let mut ratio_only = one_rank_load(0, 260_000.0 / 733_386.0, 0.0);
        ratio_only.loads[0].num_running_reqs = 3;
        ratio_only.loads[0].max_total_num_tokens = 0;
        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), transfer.clone()),
            (workers[1].url().to_string(), low_peer.clone()),
            (workers[2].url().to_string(), ratio_only.clone()),
        ]));
        let mc = classic.resolve_for_test(&workers, &[0, 1, 2]);
        let mi = classic.score_inputs(&workers, &mc);
        let classic_mix = normalize([
            classic.score(&workers[0], &mc[0], &mi) as f32,
            classic.score(&workers[1], &mc[1], &mi) as f32,
            classic.score(&workers[2], &mc[2], &mi) as f32,
        ]);
        gc_pool[2].load = Some(load_row(
            &ratio_only,
            Role::Decode,
            now,
            now,
            SignalSource::Poll,
        ));
        let mut gc_mix = [0.0f32; 3];
        gc.score(&RequestFacts::default(), &gc_pool, &[0, 1, 2], &mut gc_mix);
        for i in 0..3 {
            assert!(
                (classic_mix[i] - gc_mix[i]).abs() < 1e-3,
                "Classic and Grand Central must agree on mixed-pool score[{i}]: classic={classic_mix:?}, gc={gc_mix:?}"
            );
        }
    }

    /// Regular and prefill workers continue to price running requests at
    /// `running * mean_prefill_tokens` even when `num_used_tokens` is high.
    #[test]
    fn non_decode_workers_keep_mean_prefill_running_estimate() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = vec![
            worker_of("http://regular:8000", WorkerType::Regular),
            worker_of("http://prefill:8000", WorkerType::Prefill),
        ];
        let mut load = one_rank_load(0, 0.0, 2_000.0);
        load.loads[0].num_running_reqs = 2;
        load.loads[0].num_used_tokens = 100_000;
        load.loads[0].max_total_num_tokens = 200_000;
        load.loads[0].prefill_throughput = Some(2_000.0);
        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), load.clone()),
            (workers[1].url().to_string(), load),
        ]));
        let candidates = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &candidates);
        assert!(!inputs.decode_uses_active_kv);
        // 2 * 1024 / 2000 = 1.024s (not 100_000 / 2000 = 50.0s).
        assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), 1.024);
        assert_eq!(policy.score(&workers[1], &candidates[1], &inputs), 1.024);
    }

    /// Regular workers retain live generation rates and zero-rate fallback.
    #[test]
    fn generation_rate_still_prices_regular() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
            BasicWorkerBuilder::new("http://worker:1")
                .worker_type(WorkerType::Regular)
                .build(),
        )];
        for generated in [0.0, 0.5, 10_000.0] {
            let mut load = one_rank_load(10_000, 0.0, generated);
            load.loads[0].prefill_throughput = Some(99_000.0);
            let expected = if generated > 0.0 {
                generated
            } else {
                DEFAULT_THROUGHPUT
            };
            assert_eq!(
                LeastLoadPolicy::drain_rate(
                    LeastLoadPolicy::live_drain_rate(&workers[0], &load),
                    DEFAULT_THROUGHPUT
                ),
                expected
            );
            feed.publish(&HashMap::from([(workers[0].url().to_string(), load)]));
            let candidates = policy.resolve_for_test(&workers, &[0]);
            let inputs = policy.score_inputs(&workers, &candidates);
            assert_eq!(inputs.nominal_throughput, expected);
            // 10,000 queued plus the fixture's one running request at p̄.
            assert_eq!(
                policy.score(&workers[0], &candidates[0], &inputs),
                (10_000.0 + 1024.0) / expected
            );
        }
    }

    #[test]
    fn running_work_survives_the_poll_credit_reset() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut busy = one_rank_load(0, 0.0, 0.0);
        busy.loads[0].num_running_reqs = 1;
        let mut idle = one_rank_load(0, 0.1, 0.0);
        idle.loads[0].num_running_reqs = 0;
        let loads = HashMap::from([
            (workers[0].url().to_string(), busy),
            (workers[1].url().to_string(), idle),
        ]);
        // Dispatch credit is gone once the scheduler reports the request.
        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test(workers[0].url()), (true, 0, 0));
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn reclaimable_prefix_cache_does_not_make_an_idle_worker_busy() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut idle = one_rank_load(0, 1.0, 0.0);
        idle.loads[0].active_token_usage = Some(0.0);
        let mut busy = one_rank_load(0, 0.5, 0.0);
        busy.loads[0].active_token_usage = Some(0.5);
        busy.loads[0].num_running_reqs = 1;
        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), idle),
            (workers[1].url().to_string(), busy),
        ]));
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn a_cold_fleet_of_128_spreads_a_thousand_misses() {
        // No report anywhere: every worker scores its live in-flight count,
        // zero for all, so the whole fleet ties on every request.
        let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
        let workers: Vec<Arc<dyn Worker>> = (0..128)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        let info = SelectWorkerInfo::default();
        let mut hits = vec![0usize; workers.len()];
        for _ in 0..1000 {
            hits[policy.select_worker(&workers, &info).unwrap()] += 1;
        }
        let mean = 1000.0 / workers.len() as f64;
        assert!(
            hits.iter().all(|&h| h >= 1),
            "a worker never chosen: {hits:?}"
        );
        let max = *hits.iter().max().unwrap();
        assert!(
            max as f64 <= 3.0 * mean,
            "max {max} over a mean of {mean:.1}: {hits:?}"
        );
    }

    #[test]
    fn a_strictly_cheaper_worker_wins_every_time() {
        let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
        let workers: Vec<Arc<dyn Worker>> = (0..128)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        for (i, worker) in workers.iter().enumerate() {
            if i != 77 {
                worker.increment_load();
            }
        }
        let info = SelectWorkerInfo::default();
        for _ in 0..1000 {
            assert_eq!(policy.select_worker(&workers, &info), Some(77));
        }
    }

    #[test]
    fn scores_within_epsilon_of_the_minimum_tie() {
        // Four idle workers whose reports differ by a KV digit far below the
        // epsilon; an exact-equality tie handed everything to the first.
        let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        let mut loads = HashMap::new();
        for (i, worker) in workers.iter().enumerate() {
            loads.insert(
                worker.url().to_string(),
                one_rank_load(0, i as f64 * 1e-9, 100.0),
            );
        }
        feed.publish(&loads);
        let info = SelectWorkerInfo::default();
        let mut hits = [0usize; 4];
        for _ in 0..400 {
            hits[policy.select_worker(&workers, &info).unwrap()] += 1;
            // Release the winner's credit so every pick sees the same four scores.
            feed.publish(&loads);
        }
        assert!(hits.iter().all(|&h| h >= 50), "{hits:?}");
    }

    #[test]
    fn equal_score_ties_spread_across_workers() {
        // Three identically-loaded workers score exactly equal; the argmin
        // must sample ties uniformly rather than herd on the first index.
        // Fresh policy per draw: selection credits in-flight tokens to the
        // winner, which breaks the tie for subsequent draws on one instance.
        let urls = ["http://a:8000", "http://b:8000", "http://c:8000"];
        let mut seen = [false; 3];
        for _ in 0..150 {
            let policy = LeastLoadPolicy::new();
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|u| make_worker(u)).collect();
            let mut loads = HashMap::new();
            for url in urls {
                loads.insert(url.to_string(), one_rank_load(1000, 0.2, 100.0));
            }
            feed.publish(&loads);
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            seen[idx] = true;
            if seen.iter().all(|&s| s) {
                break;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "equal-score ties must spread across all workers, saw {seen:?}"
        );
    }

    #[test]
    fn a_worker_without_a_report_is_scored_like_its_peers() {
        // Two workers report queues of different depth; the third never
        // answered the load poll. Unknown load must not read as idle, or the
        // whole fleet herds onto the one worker nobody has heard from; nor
        // may it read as the peers' average, which would let the deeper
        // queue beat it. It ties with the best-known peer: both the lightly
        // loaded peer and the unreported worker are picked, the heavily
        // loaded peer never.
        let urls = ["http://a:8000", "http://b:8000", "http://c:8000"];
        let mut seen = [0usize; 3];
        for _ in 0..150 {
            let policy = LeastLoadPolicy::new();
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|u| make_worker(u)).collect();
            let mut loads = HashMap::new();
            loads.insert(
                urls[0].to_string(),
                one_rank_load_reqs_only(1, 0.125, 100.0),
            );
            loads.insert(
                urls[1].to_string(),
                one_rank_load_reqs_only(3, 0.125, 100.0),
            );
            feed.publish(&loads);
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            seen[idx] += 1;
        }
        assert_eq!(seen[1], 0, "the deeper queue must never win: {seen:?}");
        assert!(
            seen[0] > 0 && seen[2] > 0,
            "the unreported worker ties with the best-known peer: {seen:?}"
        );
        // Two-way tie sampled uniformly: Binomial(150, 1/2), mean 75.
        assert!(
            seen[2] < 120,
            "the unreported worker must share, not take, the traffic: {seen:?}"
        );
    }

    #[test]
    fn cold_start_picks_lowest_in_flight() {
        // No load reports yet -> join-shortest-queue on live in-flight count.
        let policy = LeastLoadPolicy::new();
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        for _ in 0..5 {
            a.increment_load();
        }
        let workers = vec![a, b];
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn unaccounted_requests_are_the_in_flight_beyond_the_report_and_the_credit() {
        let w = make_worker("http://a:8000");
        for _ in 0..12 {
            w.increment_load();
        }
        let mut load = one_rank_load(0, 0.0, 100.0);
        load.loads[0].num_running_reqs = 5;
        load.loads[0].num_waiting_reqs = 2;
        let reported = LeastLoadPolicy::new()
            .report_facts(&w, &load, true)
            .expect("a usage that is a number is a reading")
            .reported_requests;
        assert_eq!(reported, 7, "running plus waiting");
        assert_eq!(
            LeastLoadPolicy::unaccounted_requests(&w, reported, 3),
            2,
            "12 held, 7 reported, 3 credited since the sample"
        );
        assert_eq!(
            LeastLoadPolicy::unaccounted_requests(&w, reported, 10),
            0,
            "a report that covers the in-flight leaves nothing"
        );
    }

    #[test]
    fn a_report_that_omits_the_requests_the_router_holds_is_floored_by_them() {
        // Both workers report an empty engine, sampled now; the router holds
        // 40 requests on `a` that the report does not show (dispatched, not
        // yet seen by the engine, their credit released by the fresh sample).
        // `a` must read as 40 requests of work, not as an idle peer of `b`:
        // every pick goes to `b` until its own credit has grown to the same.
        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0).with_tie_break_seed(1);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        for _ in 0..40 {
            a.increment_load();
        }
        let workers = vec![a, b];
        let mut idle = one_rank_load(0, 0.0, 2000.0);
        idle.loads[0].num_running_reqs = 0;
        idle.sampled_at = Some(Instant::now());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), idle.clone());
        loads.insert("http://b:8000".to_string(), idle);
        feed.publish(&loads);
        let info = SelectWorkerInfo::default();
        for pick in 0..40 {
            assert_eq!(
                policy.select_worker(&workers, &info),
                Some(1),
                "pick {pick} went to the worker whose report hides its load"
            );
        }
    }

    #[test]
    fn a_report_that_accounts_for_the_routers_requests_adds_nothing() {
        // `a` holds 10 requests and reports them running; `b` holds 10 and
        // reports them waiting, at the mean prefill each. The floor adds
        // nothing to either, so the reports alone decide: `a`, whose work is
        // running rather than queued, ties with `b` on the estimate, and a
        // third worker that holds nothing wins outright.
        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        let c = make_worker("http://c:8000");
        for _ in 0..10 {
            a.increment_load();
            b.increment_load();
        }
        let workers = vec![a, b, c];
        let mut running = one_rank_load(0, 0.0, 2000.0);
        running.loads[0].num_running_reqs = 10;
        let mut waiting = one_rank_load_reqs_only(10, 0.0, 2000.0);
        waiting.loads[0].num_running_reqs = 0;
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), running);
        loads.insert("http://b:8000".to_string(), waiting);
        loads.insert("http://c:8000".to_string(), one_rank_load(0, 0.0, 2000.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(2)
        );
        let inputs = ScoreInputs {
            nominal_throughput: 2000.0,
            fleet_has_loads: true,
            decode_uses_active_kv: false,
            peer_baseline: 0.0,
        };
        let candidates = policy.resolve_for_test(&workers, &[0, 1]);
        let score_a = policy.score(&workers[0], &candidates[0], &inputs);
        let score_b = policy.score(&workers[1], &candidates[1], &inputs);
        assert!(
            (score_a - score_b).abs() < TIE_EPSILON_SECS,
            "{score_a} vs {score_b}"
        );
        assert!((score_a - 10.0 * 1024.0 / 2000.0).abs() < 1e-9, "{score_a}");
    }

    #[test]
    fn the_floor_excludes_hidden_backlogs_without_tilting_the_healthy_fleet() {
        // Two of eight workers hold 16 requests each that their fresh reports
        // do not show (admission throttled: the requests wait in front of the
        // engine); the six healthy ones hold 2 each, reported as running.
        // Over 60 picks, each dispatched (the load counter moves as the
        // router's would) with no report in between, the two take nothing
        // and the six water-fill evenly: the floor steers off the hidden
        // backlogs, not onto a favourite.
        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        let mut loads = HashMap::new();
        for (i, worker) in workers.iter().enumerate() {
            let hidden = i < 2;
            for _ in 0..if hidden { 16 } else { 2 } {
                worker.increment_load();
            }
            let mut load = one_rank_load(0, 0.0, 2000.0);
            load.loads[0].num_running_reqs = if hidden { 0 } else { 2 };
            loads.insert(worker.url().to_string(), load);
        }
        feed.publish(&loads);
        let mut picks = [0usize; 8];
        for _ in 0..60 {
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            workers[idx].increment_load();
            picks[idx] += 1;
        }
        assert_eq!(&picks[..2], &[0, 0], "{picks:?}");
        let healthy = &picks[2..];
        let spread = healthy.iter().max().unwrap() - healthy.iter().min().unwrap();
        assert!(spread <= 1, "{picks:?}");
    }

    #[test]
    fn a_report_releases_the_dispatches_made_up_to_its_sample_and_keeps_the_rest() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = vec![make_worker("http://a:8000")];
        let info = SelectWorkerInfo::default();
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);

        // Two dispatches, then the engine is sampled, then one more.
        policy.select_min_expected_wait(&workers, &[0], &info, "test");
        policy.select_min_expected_wait(&workers, &[0], &info, "test");
        std::thread::sleep(std::time::Duration::from_millis(2));
        let sampled_at = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        policy.select_min_expected_wait(&workers, &[0], &info, "test");
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 3072, 3));

        let mut sampled = one_rank_load(0, 0.1, 100.0);
        sampled.sampled_at = Some(sampled_at);
        loads.insert("http://a:8000".to_string(), sampled.clone());
        feed.publish(&loads);
        assert_eq!(
            policy.load_state_for_test("http://a:8000"),
            (true, 1024, 1),
            "the dispatch after the sample stays as credit"
        );

        // The same record republished (the monitor's shared snapshot on a
        // pushed record from another worker) releases nothing more.
        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));

        // A report without a sample instant is taken as sampled when it is
        // published: it releases everything dispatched before then.
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
    }

    #[test]
    fn the_tally_keeps_a_bounded_history_for_a_worker_that_never_reports() {
        let mut dispatch = SincePollDispatch::default();
        let at = Instant::now();
        let later = at + std::time::Duration::from_millis(1);
        let kept = SINCE_POLL_DISPATCHES_KEPT as u64;
        for _ in 0..kept {
            dispatch.record(at, 7);
        }
        for _ in 0..100 {
            dispatch.record(later, 7);
        }
        // Past the bound the oldest entry is folded into the one behind it:
        // the tally counts every dispatch, and a report sampled at the first
        // instant releases the folded entry and leaves the 100 later ones.
        assert_eq!(dispatch.dispatches.len(), SINCE_POLL_DISPATCHES_KEPT);
        assert_eq!(
            (dispatch.tokens, dispatch.requests),
            (7 * (kept + 100), kept + 100)
        );
        assert_eq!(dispatch.credit_after(Some(at)), (7 * 100, 100, true));
        dispatch.release_through(at);
        assert_eq!((dispatch.tokens, dispatch.requests), (7 * 100, 100));

        // A worker that takes 10,000 dispatches a report, each report sampled
        // 9,000 dispatches back: the fold a sample does not reach is sealed
        // and the next report releases it. The tally settles at 18,190 where
        // 9,000 dispatches are unreported, and each read asks for the write
        // phase, the first one for the seal alone.
        let mut steady = SincePollDispatch::default();
        let (mut now, mut asked) = (later, Vec::new());
        for charged in [10_000, 18_191, 18_190, 18_190] {
            let mut sampled_at = now;
            for dispatched in 1..=10_000 {
                now += std::time::Duration::from_nanos(1);
                steady.record(now, 1);
                if dispatched == 1_000 {
                    sampled_at = now;
                }
            }
            asked.push(steady.credit_after(Some(sampled_at)).2);
            // The read prices what the release leaves, and a report sampled
            // now leaves nothing: the folds of both entries count in it.
            assert_eq!(
                steady.credit_after(Some(sampled_at)),
                (charged, charged, true)
            );
            assert_eq!(steady.credit_after(Some(now)), (0, 0, true));
            steady.release_through(sampled_at);
            assert_eq!((steady.tokens, steady.requests), (charged, charged));
            // Sealed once: a further read of the same report asks for nothing.
            assert!(!steady.credit_after(Some(sampled_at)).2);
        }
        assert_eq!(asked, [true; 4]);
    }

    #[test]
    fn waiting_queue_cap_zero_disables_veto() {
        // Cap 0 keeps the historical behavior: arbitrarily deep queues stay
        // routable.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(0.0, 1024, 100.0));
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load_reqs_only(1000, 0.0, 100.0),
        );
        loads.insert(
            "http://b:8000".to_string(),
            one_rank_load_reqs_only(1000, 0.0, 100.0),
        );
        feed.publish(&loads);
        assert!(policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .is_some());
    }

    #[test]
    fn nominal_throughput_is_scoped_to_the_candidates() {
        // Dark a (2 in-flight) vs reporting b, with an outsider c reporting an
        // extreme throughput. a's drain-time estimate must use the nominal
        // rate of the CANDIDATES (b's 100 tok/s -> 20.48s > b's 10.04s), not
        // a fleet-wide mean that c's 100k tok/s would dominate (0.04s < b).
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let a = make_worker("http://a:8000");
        for _ in 0..2 {
            a.increment_load();
        }
        let workers = vec![
            a,
            make_worker("http://b:8000"),
            make_worker("http://c:8000"),
        ];
        let mut loads = HashMap::new();
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        loads.insert(
            "http://c:8000".to_string(),
            one_rank_load(0, 0.2, 100_000.0),
        );
        feed.publish(&loads);
        assert_eq!(
            policy.select_min_expected_wait(
                &workers,
                &[0, 1],
                &SelectWorkerInfo::default(),
                "test"
            ),
            Some(1)
        );
    }

    #[test]
    fn known_token_count_credits_exact_inflight_work() {
        // pick1 routes a 2100-token request to idle a, crediting exactly its
        // token count: a becomes 21.04s vs b's 20.52s, so pick2 goes to b.
        // The p̄ = 1024 fallback would leave a at 10.28s and herd onto a.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.2, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(2048, 0.2, 100.0));
        feed.publish(&loads);

        let tokens = vec![7u32; 2100];
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info), Some(0));
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn routes_to_lower_queued_token_work() {
        // Equal KV/throughput; the worker with fewer queued tokens wins.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        feed.publish(&loads);
        // a: 8000/100 = 80s ; b: 1000/100 = 10s -> pick b.
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn queue_depth_without_token_count_still_ranks_workers() {
        // Both backends report a queue but no token count for it. Reading the
        // absent count as an empty queue scores them identically, so the pick
        // is a coin flip and a badly backlogged worker keeps drawing traffic.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new()); // p̄ = 1024
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load_reqs_only(64, 0.2, 100.0),
        );
        loads.insert(
            "http://b:8000".to_string(),
            one_rank_load_reqs_only(6, 0.2, 100.0),
        );
        feed.publish(&loads);
        // a: 64*1024/100 ≈ 655s ; b: 6*1024/100 ≈ 61s -> b, on every draw
        // (20 is well short of the in-flight credit crossover).
        for _ in 0..20 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(1)
            );
        }
    }

    #[test]
    fn reported_queue_tokens_win_over_the_estimate() {
        // A backend reporting both must be scored on the real token count:
        // 200 queued short requests are less work than one long one.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut a = one_rank_load(500, 0.2, 100.0);
        a.loads[0].num_waiting_reqs = 200;
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), a);
        loads.insert("http://b:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
        feed.publish(&loads);
        // a: its reported 500/100 = 5s, not 200*1024 ; b: 8000/100 = 80s -> a.
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn empty_queue_is_not_penalized() {
        // Neither backend has a queue; the estimate must not manufacture one,
        // leaving the KV barrier to decide.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(
            2.0,
            DEFAULT_MEAN_PREFILL_TOKENS,
            DEFAULT_THROUGHPUT,
        ));
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load_reqs_only(0, 0.9, 100.0),
        );
        loads.insert(
            "http://b:8000".to_string(),
            one_rank_load_reqs_only(0, 0.1, 100.0),
        );
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn throughput_normalization_prefers_faster_worker() {
        // Same queued tokens; the faster worker (higher throughput) drains sooner.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(5000, 0.2, 50.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(5000, 0.2, 500.0));
        feed.publish(&loads);
        // a: 5000/50 = 100s ; b: 5000/500 = 10s -> pick b.
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn idle_rank_rate_is_not_a_live_throughput() {
        // Only a rank with requests running has a live rate; an idle rank's
        // gauge is whatever its last decode interval left behind.
        let mut load = one_rank_load(0, 0.1, 0.36);
        load.loads[0].num_running_reqs = 0;
        assert_eq!(live_throughput(&load), 0.0);

        load.loads.push(SchedulerLoadSnapshot {
            dp_rank: 1,
            num_running_reqs: 4,
            gen_throughput: 800.0,
            ..Default::default()
        });
        assert_eq!(live_throughput(&load), 800.0);
    }

    #[test]
    fn stale_idle_rate_does_not_herd_a_burst() {
        // Two idle workers: a reports the ~0.36 tok/s residual of its last
        // one-token health generation, b reports nothing. Scored against the
        // residual, a's first dispatch would read as 1024 / 0.36 ≈ 2800 s and
        // the rest of the burst would follow b until the next poll. Neither
        // rate is live, so both score at the default throughput and the
        // burst water-fills.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut a = one_rank_load(0, 0.1, 0.36);
        a.loads[0].num_running_reqs = 0;
        let mut b = one_rank_load(0, 0.1, 0.0);
        b.loads[0].num_running_reqs = 0;
        feed.publish(&HashMap::from([
            ("http://a:8000".to_string(), a),
            ("http://b:8000".to_string(), b),
        ]));

        let mut picks = [0usize; 2];
        for _ in 0..8 {
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            picks[idx] += 1;
        }
        assert_eq!(picks, [4, 4]);
    }

    #[test]
    fn idle_worker_is_scored_at_its_busy_peers_rate() {
        // a is busy at 8000 tok/s; b is idle, its gauge a stale residual. At a
        // flat 2000 tok/s a dispatch to b would read as four times one to a
        // and a would take four of every five; at its peers' nominal rate the
        // two score alike (a's running request apart) and the burst
        // water-fills, the ties drawn at random.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut b = one_rank_load(0, 0.1, 0.36);
        b.loads[0].num_running_reqs = 0;
        feed.publish(&HashMap::from([
            ("http://a:8000".to_string(), one_rank_load(0, 0.1, 8000.0)),
            ("http://b:8000".to_string(), b),
        ]));

        let mut picks = [0usize; 2];
        for _ in 0..8 {
            let idx = policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .unwrap();
            picks[idx] += 1;
        }
        assert!(picks.iter().all(|&n| n >= 3), "{picks:?}");
    }

    #[test]
    fn zero_throughput_falls_back_to_default() {
        // A backend that reports no gen_throughput (0); the score must still
        // discriminate via the configured default_throughput, not collapse.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new()); // default_throughput = 2000
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(10000, 0.2, 0.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 0.0));
        feed.publish(&loads);
        // gen_throughput=0 -> default 2000: a 10000/2000=5s ; b 1000/2000=0.5s -> pick b.
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn missing_snapshot_estimated_in_time_units() {
        // Worker a reports ~40s of queued work; worker b has no snapshot but 5
        // live in-flight. Scoring b on raw count (5) would wrongly beat a's 40s;
        // scoring it as drain time (5 * p̄ / nominal ≈ 51s) keeps the lighter a.
        let policy = LeastLoadPolicy::new(); // p̄ = 1024
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let a = make_worker("http://a:8000");
        let b = make_worker("http://b:8000");
        for _ in 0..5 {
            b.increment_load();
        }
        let workers = vec![a, b];
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(4000, 0.0, 100.0));
        feed.publish(&loads);
        // a: 4000/100 = 40s ; b: 5 * 1024 / 100 ≈ 51.2s -> pick a.
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn kv_barrier_avoids_full_worker() {
        // No queued work; the convex KV barrier steers off the near-full worker.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(
            2.0,
            DEFAULT_MEAN_PREFILL_TOKENS,
            DEFAULT_THROUGHPUT,
        ));
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.98, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.0, 100.0));
        feed.publish(&loads);
        // a: 0 + 2*0.98/0.02 = 98 ; b: 0 -> pick b.
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    /// Twenty picks over the pair, the reports published again after each so
    /// every pick reads the same two.
    fn twenty_picks(
        policy: &LeastLoadPolicy,
        feed: &TestFeed,
        workers: &[Arc<dyn Worker>],
        loads: &HashMap<String, WorkerLoadResponse>,
    ) -> [usize; 2] {
        let mut picks = [0usize; 2];
        feed.publish(loads);
        for _ in 0..20 {
            picks[policy
                .select_worker(workers, &SelectWorkerInfo::default())
                .unwrap()] += 1;
            feed.publish(loads);
        }
        picks
    }

    /// A report whose KV usage is not a number has no reading. Scored, its
    /// wait is not a number either and no comparison holds against it: the
    /// first worker of the order kept every request, whatever its queue and
    /// whatever its peer reported.
    #[test]
    fn a_usage_that_is_not_a_number_in_first_position_does_not_keep_every_request() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        let mut loads = HashMap::new();
        // The first: eight requests waiting and a usage nobody can read.
        // The second: idle.
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load_reqs_only(8, f64::NAN, 100.0),
        );
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));

        let picks = twenty_picks(&policy, &feed, &workers, &loads);

        assert!(
            picks[1] > 0,
            "the idle worker is taken, not shut out by its peer's position: {picks:?}"
        );
    }

    /// The same report in a later position lost every comparison instead: a
    /// worker with an empty queue was never taken.
    #[test]
    fn a_usage_that_is_not_a_number_in_a_later_position_is_not_shut_out() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load_reqs_only(3, 0.1, 100.0),
        );
        loads.insert(
            "http://b:8000".to_string(),
            one_rank_load(0, f64::NAN, 100.0),
        );

        let picks = twenty_picks(&policy, &feed, &workers, &loads);

        assert!(
            picks[1] > 0,
            "scored as a worker without a report: it shares with its best-known peer: {picks:?}"
        );
    }

    /// The rule of the two cases above, at the report: under the expected
    /// wait a pressure that is NaN is no reading, on the only rank as on one
    /// rank of several. A rank's usage is its pressure where it states no
    /// active usage; beside a stated one it is no input of the score, and the
    /// report reads on. Nothing else is dropped: an infinite pressure is a
    /// number, and the resident-work score keeps every report.
    #[test]
    fn a_report_whose_pressure_is_nan_has_no_reading_for_the_expected_wait() {
        let policy = LeastLoadPolicy::new();
        let worker = make_worker("http://a:8000");
        let facts = |load: &WorkerLoadResponse| policy.report_facts(&worker, load, true);
        // A rank that states no active usage: its usage is its pressure.
        let usage = one_rank_load(0, f64::NAN, 100.0);
        assert!(facts(&usage).is_none(), "the usage");
        // The active usage a rank states, beside a usage that is a number.
        let mut active = one_rank_load(0, 0.5, 100.0);
        active.loads[0].active_token_usage = Some(f64::NAN);
        assert!(facts(&active).is_none(), "the active usage");
        let mut two = one_rank_load(0, 0.5, 100.0);
        let mut second = two.loads[0].clone();
        second.dp_rank = 1;
        second.token_usage = f64::NAN;
        two.loads.push(second);
        two.dp_rank_count = 2;
        assert!(facts(&two).is_none(), "one rank of two");
        // A usage that is NaN beside a stated active usage that is a number:
        // the pressure is the stated one.
        let mut stated = one_rank_load(0, f64::NAN, 100.0);
        stated.loads[0].active_token_usage = Some(0.2);
        let read = facts(&stated).expect("the pressure is the stated active usage");
        assert_eq!(read.kv_pressure, 0.2, "the usage beside an active usage");

        // An infinite pressure is a number: the report reads on.
        for value in [f64::NEG_INFINITY, f64::INFINITY, 0.5] {
            let plain = one_rank_load(0, value, 100.0);
            let read = facts(&plain).expect("a pressure that is a number is a reading");
            assert_eq!(read.kv_pressure, value);
        }
        // The resident-work score does not read the pressure.
        assert!(
            policy.report_facts(&worker, &usage, false).is_some(),
            "a NaN pressure under the resident-work score keeps its report"
        );
    }

    /// Twenty picks for one cell of the table below. The first worker
    /// reports `usage` as its KV usage and a tenth of its peer's resident
    /// tokens; each worker holds the one request its report counts.
    fn picks_of_cell(usage: f64, resident_work: bool) -> [usize; 2] {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        let report = |usage: f64, resident: i64| {
            let mut load = one_rank_load(0, usage, 100.0);
            load.loads[0].num_resident_tokens = Some(resident);
            load
        };
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), report(usage, 100_000));
        loads.insert("http://b:8000".to_string(), report(0.1, 1_000_000));
        for worker in &workers {
            worker.increment_load();
        }
        let info = SelectWorkerInfo::default();
        let mut picks = [0usize; 2];
        feed.publish(&loads);
        for _ in 0..20 {
            let pick = if resident_work {
                policy.select_min_resident_work(&workers, &[0, 1], &info, "test", 0)
            } else {
                policy.select_worker(&workers, &info)
            };
            picks[pick.unwrap()] += 1;
            feed.publish(&loads);
        }
        picks
    }

    /// The fix changes the answer only where the answer was the defect: a
    /// NaN pressure under the expected wait, where the first worker of the
    /// order kept every request. Every other cell of objective by value
    /// reads as it did: the wait clamps an infinite pressure into its range,
    /// and the resident-work score never reads the pressure, so the worker
    /// holding a tenth of its peer's tokens takes every request.
    #[test]
    fn only_a_nan_pressure_under_the_expected_wait_changes_its_answer() {
        let table = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
            .map(|usage| (picks_of_cell(usage, false), picks_of_cell(usage, true)));
        assert_eq!(
            table,
            [
                // No reading: the best-known peer's wait plus its own request.
                ([0, 20], [20, 0]),
                // A full cache.
                ([0, 20], [20, 0]),
                // An empty cache.
                ([20, 0], [20, 0]),
            ],
            "the expected wait, then the resident work; NaN, +inf, -inf"
        );
    }

    /// A generation rate that is infinite is no live rate. Read as one, it
    /// priced its worker's whole queue at zero, and the worker with the
    /// deepest queue took every request.
    #[test]
    fn an_infinite_generation_rate_does_not_empty_its_workers_queue() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        let mut loads = HashMap::new();
        // The first: four thousand tokens waiting and a rate nobody can
        // use. The second: four hundred waiting at a hundred a second.
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load(4000, 0.1, f64::INFINITY),
        );
        loads.insert("http://b:8000".to_string(), one_rank_load(400, 0.1, 100.0));

        let picks = twenty_picks(&policy, &feed, &workers, &loads);

        assert_eq!(picks, [0, 20], "the shorter queue is taken");
    }

    /// A usage that is not a number beside an active usage its rank states
    /// is no input of the score: the report reads on, its score is a number,
    /// and the queue decides in either position.
    #[test]
    fn a_usage_that_is_not_a_number_beside_a_stated_active_usage_is_scored_by_its_queue() {
        for busy_first in [true, false] {
            let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
            // The busy worker: eight requests waiting, a usage nobody can
            // read, an active usage of one tenth. The other: idle.
            let mut busy = one_rank_load_reqs_only(8, f64::NAN, 100.0);
            busy.loads[0].active_token_usage = Some(0.1);
            let idle = one_rank_load(0, 0.1, 100.0);
            let (first, second) = if busy_first {
                (busy, idle)
            } else {
                (idle, busy)
            };
            let mut loads = HashMap::new();
            loads.insert("http://a:8000".to_string(), first);
            loads.insert("http://b:8000".to_string(), second);

            let picks = twenty_picks(&policy, &feed, &workers, &loads);

            // Scored as a worker without a report, the busy one would tie
            // with its idle peer and share the picks.
            let idle_at = usize::from(busy_first);
            assert_eq!(
                picks[idle_at], 20,
                "the busy worker's queue keeps it out, whichever comes first: {picks:?}"
            );
        }
    }

    /// A report without a reading gives its worker no facts and keeps its
    /// sample instant: the dispatches made before it are the engine's by
    /// then, and leave the credit as they do for any report.
    #[test]
    fn a_report_without_a_reading_gives_no_facts_and_keeps_its_sample_instant() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        let info = SelectWorkerInfo::default();
        for _ in 0..4 {
            policy.select_worker(&workers, &info);
        }
        let held = policy.resolve_for_test(&workers, &[0, 1]);
        assert!(
            held[0].since_poll_requests > 0,
            "the first worker holds dispatches made since its report"
        );

        // The first worker's next report has a usage nobody can read. Both
        // reports are sampled after the four dispatches.
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load(0, f64::NAN, 100.0),
        );
        feed.publish(&loads);
        let resolved = policy.resolve_for_test(&workers, &[0, 1]);

        assert!(resolved[0].report.is_none() && resolved[0].sampled_at.is_some());
        assert!(resolved[1].report.is_some() && resolved[1].sampled_at.is_some());
        assert_eq!(
            (
                resolved[0].since_poll_tokens,
                resolved[0].since_poll_requests
            ),
            (0, 0),
            "the dispatches made before the sample leave the credit"
        );
    }

    /// The decision record of a worker whose report has no reading says
    /// both: the report is fresh, and the score did not read it. Its peer's
    /// record reads fresh and read.
    #[tokio::test]
    async fn the_decision_record_names_a_fresh_report_without_a_reading() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load(0, f64::NAN, 100.0),
        );
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);

        let rows = cache_trace::scope(true, async {
            let picked = policy.select_worker(&workers, &SelectWorkerInfo::default());
            cache_trace::selection("least_load", "test", &workers, picked);
            cache_trace::captured_selections()
        })
        .await;

        let scores = rows[0]["scores"].as_array().expect("a score a candidate");
        let flags = |row: &serde_json::Value| (row["fresh_load"] == true, row["load_read"] == true);
        assert_eq!(flags(&scores[0]), (true, false), "{}", scores[0]);
        assert_eq!(flags(&scores[1]), (true, true), "{}", scores[1]);
    }

    #[test]
    fn inflight_correction_spreads_within_poll_interval() {
        // Two identical workers, no fresh poll between dispatches: the in-flight
        // token credit must push the second request to the other worker rather
        // than herding both onto the first.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);

        let info = SelectWorkerInfo::default(); // tokens unknown -> mean prefill
        let first = policy.select_worker(&workers, &info).unwrap();
        let second = policy.select_worker(&workers, &info).unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn a_new_report_releases_the_credit_the_next_decision_reads() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);

        let info = SelectWorkerInfo::default();
        for _ in 0..4 {
            policy.select_worker(&workers, &info);
        }
        let credited: u64 = workers
            .iter()
            .map(|worker| policy.load_state_for_test(worker.url()).1)
            .sum();
        assert_eq!(credited, 4 * 1024);

        // A fresh report, sampled after the dispatches, releases them all.
        feed.publish(&loads);
        for worker in &workers {
            assert_eq!(policy.load_state_for_test(worker.url()), (true, 0, 0));
        }
    }

    #[test]
    fn a_credited_selection_books_the_work_the_caller_gives() {
        // a's report is the lighter: it wins both picks. Uncredited, the
        // 64-token prompt is booked whole; credited, the caller's count is.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert(
            "http://b:8000".to_string(),
            one_rank_load(10_000, 0.1, 100.0),
        );
        feed.publish(&loads);
        let tokens: Vec<u32> = (0..64).collect();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };

        let picked = policy.select_min_expected_wait(&workers, &[0, 1], &info, "test");
        assert_eq!(picked, Some(0));
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 64, 1));

        let credit = |idx: usize| if idx == 0 { 7 } else { 1_000 };
        let picked = policy.select_min_expected_wait_credited(
            &workers,
            &[0, 1],
            &info,
            "test",
            Some(&credit),
        );
        assert_eq!(picked, Some(0));
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 71, 2));
        assert_eq!(policy.load_state_for_test("http://b:8000"), (true, 0, 0));
    }

    #[test]
    fn reset_discards_the_in_flight_credit() {
        // pick1 -> a; its credit tips pick2 -> b; after reset the credit is
        // gone and pick3 returns to a. The reports are the feed's, not the
        // policy's to discard.
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(2000, 0.2, 100.0));
        feed.publish(&loads);

        let info = SelectWorkerInfo::default();
        assert_eq!(policy.select_worker(&workers, &info), Some(0));
        assert_eq!(policy.select_worker(&workers, &info), Some(1));
        policy.reset();
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
        assert_eq!(policy.select_worker(&workers, &info), Some(0));
    }

    #[test]
    fn single_worker_always_selected() {
        let policy = LeastLoadPolicy::new();
        let workers = vec![make_worker("http://a:8000")];
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn remove_worker_prunes_its_tally() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        let info = SelectWorkerInfo::default();
        let first = policy.select_worker(&workers, &info).unwrap();
        let second = policy.select_worker(&workers, &info).unwrap();
        assert_ne!(first, second);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));

        // Removing a worker drops only its tally (no unbounded growth on
        // churn); its report is the monitor's to evict.
        policy.remove_worker("http://a:8000");
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
        assert_eq!(policy.load_state_for_test("http://b:8000"), (true, 1024, 1));
    }

    /// SplitMix64: the replay's fleet state, the same run to run.
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// Worker `worker`'s report for round `round` of the replay: queued
    /// token-work, running and waiting requests, KV pressure, a live rate
    /// that is sometimes missing, a second rank on every third worker, and
    /// the instant it was sampled.
    fn replay_report(round: u64, worker: u64, sampled_at: Instant) -> WorkerLoadResponse {
        let draw = |salt: u64| mix(round * 1_000 + worker * 10 + salt);
        let mut load = one_rank_load(
            (draw(1) % 8_192) as i32,
            (draw(2) % 95) as f64 / 100.0,
            if draw(3) % 4 == 0 {
                0.0
            } else {
                500.0 + (draw(3) % 3_500) as f64
            },
        );
        load.loads[0].num_running_reqs = (draw(4) % 12) as i32;
        load.loads[0].num_waiting_reqs = (draw(5) % 6) as i32;
        if worker.is_multiple_of(3) {
            let mut rank = load.loads[0].clone();
            rank.dp_rank = 1;
            rank.num_running_reqs = (draw(6) % 12) as i32;
            rank.num_waiting_uncached_tokens = (draw(7) % 8_192) as i32;
            rank.gen_throughput = (draw(8) % 3_000) as f64;
            load.loads.push(rank);
            load.dp_rank_count = 2;
        }
        load.sampled_at = Some(sampled_at);
        load
    }

    /// An instant every later dispatch is strictly after, so a report
    /// sampled then releases exactly the dispatches made before it.
    fn instant_before_the_next_dispatch() -> Instant {
        let at = Instant::now();
        while Instant::now() <= at {}
        at
    }

    /// The pick sequence over a replayed fleet: twelve workers, one of them
    /// prefill and one that never reports; reports published with explicit
    /// sample instants between rounds of picks; the router's in-flight
    /// counts moving with the dispatches and with completions; token counts
    /// known and unknown; every third pick over every other worker with a
    /// holder's credit, as cache-aware picks; ties drawn from a seeded
    /// generator. The sequence was recorded from the scorer that looked each
    /// candidate up at every step of a decision; the scorer that resolves a
    /// candidate once must pick the same.
    #[test]
    fn the_replayed_fleet_picks_the_recorded_sequence() {
        const WORKERS: usize = 12;
        const PREFILL: usize = 3;
        const DARK: usize = 11;
        const ROUNDS: u64 = 8;
        const PICKS_PER_ROUND: usize = 12;
        const RECORDED: [usize; 96] = [
            11, 10, 10, 9, 11, 10, 9, 9, 10, 9, 9, 10, 1, 1, 8, 1, 11, 0, 1, 4, 0, 11, 0, 8, 5, 5,
            2, 5, 2, 2, 5, 10, 2, 5, 2, 8, 0, 4, 8, 9, 7, 4, 5, 9, 2, 8, 5, 2, 4, 10, 4, 10, 4, 4,
            10, 4, 10, 2, 10, 4, 7, 1, 2, 7, 1, 2, 1, 5, 8, 7, 1, 2, 7, 7, 10, 7, 7, 4, 7, 3, 10,
            3, 7, 4, 0, 0, 0, 0, 8, 2, 6, 8, 2, 6, 0, 2,
        ];
        let policy = LeastLoadPolicy::with_params(0.15, 1024, 2_000.0).with_tie_break_seed(11);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = (0..WORKERS)
            .map(|i| {
                let role = if i == PREFILL {
                    WorkerType::Prefill
                } else {
                    WorkerType::Regular
                };
                Arc::new(
                    BasicWorkerBuilder::new(format!("http://w{i:02}:8000"))
                        .worker_type(role)
                        .health_config(no_health_check())
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect();
        let prompt: Vec<u32> = (0..4_096).collect();
        let every_other: Vec<usize> = (0..WORKERS).step_by(2).collect();
        let held = |idx: usize| 256 + (idx as u64 * 97) % 2_048;
        let mut picks = Vec::with_capacity(RECORDED.len());
        for round in 0..ROUNDS {
            let sampled_at = instant_before_the_next_dispatch();
            let reports = (0..WORKERS)
                .filter(|&i| i != DARK)
                .map(|i| {
                    (
                        workers[i].url().to_string(),
                        replay_report(round, i as u64, sampled_at),
                    )
                })
                .collect();
            feed.publish(&reports);
            for pick in 0..PICKS_PER_ROUND {
                let draw = mix(round * 100 + pick as u64);
                let tokens =
                    (!draw.is_multiple_of(3)).then(|| &prompt[..64 + (draw % 4_000) as usize]);
                let info = SelectWorkerInfo {
                    tokens,
                    ..Default::default()
                };
                let chosen = if pick % 3 == 2 {
                    policy.select_min_expected_wait_credited(
                        &workers,
                        &every_other,
                        &info,
                        "replay",
                        Some(&held),
                    )
                } else {
                    policy.select_worker(&workers, &info)
                }
                .expect("a healthy pool picks");
                workers[chosen].increment_load();
                picks.push(chosen);
                if pick % 4 == 3 {
                    // A completion: the request dispatched three picks ago ends.
                    workers[picks[picks.len() - 4]].decrement_load();
                }
            }
        }
        assert_eq!(
            picks, RECORDED,
            "the replay picked {picks:?}; the recorded sequence is the decision"
        );
    }

    /// A read under the read guard (a split decision's resolve, the test
    /// view) subtracts the dispatches a report reflects without releasing
    /// them; a decision under the held guard releases them as it resolves;
    /// a split decision releases them for its candidates in its write
    /// phase, once it holds the guard. Either decision credits its winner.
    #[test]
    fn a_decision_releases_what_its_reports_reflect_and_a_read_does_not() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = vec![make_worker("http://a:8000"), make_worker("http://b:8000")];
        let info = SelectWorkerInfo::default();
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        for _ in 0..3 {
            policy.select_min_expected_wait(&workers, &[0], &info, "test");
        }
        assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 3);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 3072, 3));

        // A report sampled after the three: the credit reads released, the
        // tally still holds them.
        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
        assert_eq!(
            policy.held_dispatches_for_test("http://a:8000"),
            3,
            "a read releases nothing"
        );
        // A decision whose candidates do not include a leaves its tally.
        assert_eq!(
            policy.select_min_expected_wait(&workers, &[1], &info, "test"),
            Some(1)
        );
        assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 3);
        assert_eq!(policy.held_dispatches_for_test("http://b:8000"), 1);
        // A decision over both releases a's three (a reads idle, b holds
        // its credit) and records the dispatch on a.
        assert_eq!(
            policy.select_min_expected_wait(&workers, &[0, 1], &info, "test"),
            Some(0)
        );
        assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 1);
        assert_eq!(policy.held_dispatches_for_test("http://b:8000"), 1);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));
    }

    /// Decisions on several threads at once each land their credit: the
    /// tally counts every dispatch, whichever worker each decision picked.
    #[test]
    fn decisions_on_several_threads_all_land_their_credit() {
        // Four workers hold one guard across the decision, sixteen split it.
        threads_land_their_credit(4);
        threads_land_their_credit(16);
    }

    fn threads_land_their_credit(fleet: usize) {
        let policy = Arc::new(LeastLoadPolicy::new());
        let feed = TestFeed::attached_to(|rx| policy.as_ref().set_load_receiver(rx));
        let workers: Arc<Vec<Arc<dyn Worker>>> = Arc::new(
            (0..fleet)
                .map(|i| make_worker(&format!("http://w{i}:8000")))
                .collect(),
        );
        let mut loads = HashMap::new();
        for worker in workers.iter() {
            loads.insert(worker.url().to_string(), one_rank_load(0, 0.1, 100.0));
        }
        feed.publish(&loads);
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (policy, workers) = (policy.clone(), workers.clone());
                std::thread::spawn(move || {
                    let info = SelectWorkerInfo::default();
                    for _ in 0..250 {
                        policy
                            .select_worker(&workers, &info)
                            .expect("a healthy pool picks");
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("a decision thread panicked");
        }
        let requests: u64 = workers
            .iter()
            .map(|worker| policy.load_state_for_test(worker.url()).2)
            .sum();
        assert_eq!(requests, 8 * 250);
    }

    /// The two guard shapes meet at [`HELD_GUARD_CANDIDATES`]: seven
    /// candidates hold one write guard, eight split the read, the scoring and
    /// the write. On the same inputs both pick the same worker, twice, and
    /// leave the same tally.
    #[test]
    fn seven_and_eight_candidates_take_the_two_guard_shapes_and_agree() {
        assert_eq!(HELD_GUARD_CANDIDATES, 7);
        let decide_twice = |candidates: usize| {
            let policy = LeastLoadPolicy::new();
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            let workers: Vec<Arc<dyn Worker>> = (0..9)
                .map(|i| make_worker(&format!("http://w{i}:8000")))
                .collect();
            let mut loads = HashMap::new();
            for (i, worker) in workers.iter().enumerate() {
                // Worker 5 is idle, every other one queues work.
                let waiting = if i == 5 { 0 } else { 4096 };
                loads.insert(worker.url().to_string(), one_rank_load(waiting, 0.1, 100.0));
            }
            feed.publish(&loads);
            let info = SelectWorkerInfo::default();
            let indices: Vec<usize> = (0..candidates).collect();
            let first = policy.select_min_expected_wait(&workers, &indices, &info, "test");
            let second = policy.select_min_expected_wait(&workers, &indices, &info, "test");
            let tally: Vec<(u64, u64, usize)> = workers
                .iter()
                .map(|worker| {
                    let (_, tokens, requests) = policy.load_state_for_test(worker.url());
                    (
                        tokens,
                        requests,
                        policy.held_dispatches_for_test(worker.url()),
                    )
                })
                .collect();
            (first, second, tally)
        };
        let seven = decide_twice(7);
        let eight = decide_twice(8);
        assert_eq!(seven.0, Some(5));
        assert_eq!(eight.0, Some(5));
        assert_eq!(
            seven.1, eight.1,
            "the second pick, after one credit, agrees"
        );
        assert_eq!(seven.2, eight.2, "the tallies agree");
    }
}
