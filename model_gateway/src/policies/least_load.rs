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
    identity::basic::{Worker, WorkerType},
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
/// - running requests are estimated
///   at `running_reqs · p̄`: a poll releases dispatch credit but does not mean
///   the request finished. This is a fallback estimate, not remaining prefill;
/// - prefill workers: the sum of valid computed input rates across all DP
///   ranks, or the candidate fleet's nominal input rate when unavailable;
///   without any measured candidate, use configured `default_throughput`;
/// - zero/absent generation throughput (the backend reports no rate, or
///   reports one for a rank with nothing running, which is a stale gauge
///   rather than a rate; see `live_throughput`): the fleet's nominal rate,
///   the mean live rate among the candidates, or `default_throughput` when
///   none has one;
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
/// - `default_throughput` (default `2000` tok/s) — drain rate used when no
///   candidate reports a live `gen_throughput` or measured prefill capacity.
///   Set it to per-replica input tokens/s for prefill, output tokens/s otherwise;
///   it co-tunes with `kv_pressure_weight`.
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
    kv_pressure: f64,
    /// Resident token usage, for the trace record.
    token_usage: f64,
    /// Context tokens of the requests the worker holds, when every rank
    /// reports them (see `WorkerLoadResponse::total_resident_tokens`).
    resident_tokens: Option<f64>,
    /// The worker's live drain rate when it has one (see
    /// `LeastLoadPolicy::live_drain_rate`): the live output rate of a decode
    /// or regular worker, the measured input capacity of a prefill worker.
    live_rate: Option<f64>,
}

/// What one expected-wait score reads besides the candidate and its worker.
#[derive(Clone, Copy)]
struct ScoreInputs {
    nominal_throughput: f64,
    fleet_has_loads: bool,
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
        let sampled_at = report.map(|(_, sampled_at)| sampled_at);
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
        let facts = ReportFacts {
            queued_tokens: self.queued_tokens(load),
            running_estimated_tokens: self.running_estimated_tokens(load),
            reported_requests: u64::try_from(load.total_running_reqs() + load.total_waiting_reqs())
                .unwrap_or(0),
            kv_pressure: load.effective_kv_pressure(),
            token_usage: load.effective_token_usage(),
            resident_tokens: load
                .total_resident_tokens()
                .map(|tokens| tokens.max(0) as f64),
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
            peer_baseline,
        } = *inputs;
        match candidate.report {
            Some(report) => {
                let queued_tokens = report.queued_tokens
                    + report.running_estimated_tokens
                    + Self::unaccounted_requests(
                        worker,
                        report.reported_requests,
                        candidate.since_poll_requests,
                    ) as f64
                        * f64::from(self.mean_prefill_tokens);
                ExpectedWait::new(
                    queued_tokens,
                    Self::drain_rate(report.live_rate, nominal_throughput),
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
                peer_baseline
                    + worker.load() as f64 * self.mean_prefill_tokens as f64 / nominal_throughput
            }
            // Whole fleet dark (cold start, or a backend that never reports
            // loads): join-shortest-queue on live in-flight.
            None => worker.load() as f64,
        }
    }

    /// Generation throughput is a usable drain rate only for decode and regular
    /// workers, and only from ranks with requests running (see
    /// [`live_throughput`]). Prefill consumes input tokens, which the output
    /// rate cannot price; use complete, valid computed input capacity instead.
    /// A rate that is not a finite number is no live rate for either: an
    /// infinite one would price the worker's whole queue at zero.
    fn live_drain_rate(worker: &Arc<dyn Worker>, load: &WorkerLoadResponse) -> Option<f64> {
        if worker.worker_type() == &WorkerType::Prefill {
            // Partial DP reports cannot represent aggregate engine capacity.
            if !load.lists_every_rank() {
                return None;
            }
            let rate = load.loads.iter().try_fold(0.0, |sum, rank| {
                rank.prefill_throughput
                    .filter(|rate| rate.is_finite() && *rate > 0.0)
                    .map(|rate| sum + rate)
            })?;
            return (rate.is_finite() && rate > 0.0).then_some(rate);
        }
        let live = live_throughput(load);
        (live.is_finite() && live > 0.0).then_some(live)
    }

    /// The rate a worker's queued work drains at: its live rate when it has
    /// one (`live_rate`, the worker's [`Self::live_drain_rate`]: measured
    /// input capacity for prefill, the live output rate for the other roles),
    /// else `nominal_throughput`. No live rate (none reported, or only idle
    /// ranks) means the fleet's nominal rate, so an idle worker beside busy
    /// peers reads as fast as they are, not slower; with no live rate
    /// anywhere that is the configured default.
    fn drain_rate(live_rate: Option<f64>, nominal_throughput: f64) -> f64 {
        live_rate.unwrap_or(nominal_throughput)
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
        let (tp_sum, tp_count) = candidates
            .iter()
            .filter_map(|candidate| candidate.report.and_then(|report| report.live_rate))
            .fold((0.0, 0u32), |(s, n), t| (s + t, n + 1));
        let nominal_throughput = if tp_count > 0 && tp_sum.is_finite() {
            tp_sum / tp_count as f64
        } else {
            self.default_throughput
        };
        let reporting = candidates
            .iter()
            .filter(|candidate| candidate.report.is_some())
            .count();
        let mut inputs = ScoreInputs {
            nominal_throughput,
            fleet_has_loads: reporting > 0,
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
    /// a mixed-version rollout: optional KV fields must not change this cost.
    fn running_estimated_tokens(&self, load: &WorkerLoadResponse) -> f64 {
        load.loads
            .iter()
            .map(|rank| rank.num_running_reqs.max(0) as f64 * self.mean_prefill_tokens as f64)
            .sum()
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
                    "running_estimated_tokens": report.map(|report| report.running_estimated_tokens),
                    "kv_pressure": report.map(|report| report.kv_pressure),
                    "resident_token_usage": report.map(|report| report.token_usage),
                    "drain_rate": report.map(|report| {
                        Self::drain_rate(report.live_rate, inputs.nominal_throughput)
                    }),
                    "since_poll_tokens": candidate.since_poll_tokens,
                    "unaccounted_requests": report.map(|report| {
                        Self::unaccounted_requests(
                            worker,
                            report.reported_requests,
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
#[path = "../../tests/unit/policies/least_load/tests.rs"]
mod tests;
