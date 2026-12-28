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
    load::state::{DecodeActiveKvMean, DecodeSlot, LoadReceiver, LoadSnapshot},
};
use tracing::debug;

use super::{get_healthy_worker_indices, LoadBalancingPolicy, SelectWorkerInfo};
// Retain the public paths used by existing callers and configuration defaults.
pub use crate::policies::expected_wait::{
    DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
};
use crate::{observability::cache_trace, policies::expected_wait::ExpectedWait};

/// A worker that never reports would accumulate dispatches without end; past this the oldest entry
/// is folded into the one behind it.
const SINCE_POLL_DISPATCHES_KEPT: usize = 8_192;

/// Waits within this of the minimum are one tie: a report's throughput or a KV digit sets identical
/// workers nanoseconds apart, and exact equality hands every request to the lower index.
const TIE_EPSILON_SECS: f64 = 1e-6;

/// Up to this candidate count one write guard is held across the decision; above it the credit is
/// read under the read guard and the scores run with no guard held.
const HELD_GUARD_CANDIDATES: usize = 7;

#[derive(Clone, Debug, Default)]
struct SincePollDispatch {
    tokens: u64,
    requests: u64,
    /// The instant is read under the tally's write guard, so the entries keep the clock's order.
    dispatches: VecDeque<(Instant, u64)>,
    /// A fold lands in the first entry, or in the second behind a sealed first, so every later
    /// entry is one dispatch.
    folded: [u64; 2],
    sealed: bool,
    /// Picks whose request has not ended. The router counts a request only when it takes the load
    /// guard, after the pick; until then this is the only record of it.
    picked: u64,
    /// Picks above the router's live count that the last load poll kept.
    kept_by_poll: u64,
}

impl SincePollDispatch {
    /// Inlined into the decision explicitly: otherwise the inliner leaves it a call that every
    /// dispatch pays.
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
        self.picked += 1;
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

    /// Nothing tells a pick waiting for its guard from one the router dropped, so the first poll to
    /// find it keeps it and the next drops it.
    fn reconcile(&mut self, in_flight: u64) {
        self.kept_by_poll = self
            .picked
            .saturating_sub(in_flight)
            .saturating_sub(self.kept_by_poll);
        self.picked = in_flight + self.kept_by_poll;
    }

    fn release_through(&mut self, sampled_at: Instant) {
        while let Some(&(at, _)) = self.dispatches.front() {
            if at > sampled_at {
                // Stored once for a fold, not on every read: a store would dirty the record for the
                // other callers.
                if self.folded[0] > 0 && !self.sealed {
                    self.sealed = true;
                }
                break;
            }
            self.pop_oldest();
        }
    }

    /// The tally less the entries at or before `sampled_at`, read without releasing them;
    /// `release` says whether any such entry is held, or a fold to seal, so the decision's write
    /// phase can pop and seal once it holds the guard.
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
            self.requests -= 1 + self.folded[0];
            self.folded = [self.folded[1], 0];
            self.sealed = false;
        }
    }
}

/// Least-(token-)work routing: route to the worker with the lowest estimated time-to-drain plus a
/// convex KV-pressure barrier. In-flight token-work is exact only on the gRPC path, so this policy
/// is intended for gRPC workers.
#[derive(Debug)]
pub struct LeastLoadPolicy {
    /// `None` until the registry wires it; the fleet is dark until then (join-shortest-queue on the
    /// in-flight counts).
    loads: RwLock<Option<LoadReceiver>>,
    /// The key is the gateway's own string (a registered worker's URL), never request input, so the
    /// map hashes with FxHash.
    tally: RwLock<FxHashMap<String, SincePollDispatch>>,
    /// KV-pressure weight `λ_t` (seconds).
    kv_pressure_weight: f64,
    mean_prefill_tokens: u32,
    /// Tokens/s; input tokens/s for prefill.
    default_throughput: f64,
    tie_rng: Option<Mutex<StdRng>>,
}

thread_local! {
    /// Per thread rather than under the tally's guard, so a decision scores with no guard held.
    static CANDIDATES: RefCell<Vec<Candidate>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    idx: usize,
    report: Option<ReportFacts>,
    decode_slot: Option<DecodeSlot>,
    since_poll_tokens: u64,
    since_poll_requests: u64,
    sampled_at: Option<Instant>,
    release: bool,
    picked: u64,
}

fn credit_read(
    tally: &FxHashMap<String, SincePollDispatch>,
    url: &str,
    sampled_at: Option<Instant>,
) -> (u64, u64, bool, u64) {
    tally.get(url).map_or((0, 0, false, 0), |dispatch| {
        let (tokens, requests, release) = dispatch.credit_after(sampled_at);
        (tokens, requests, release, dispatch.picked)
    })
}

fn credit_released(
    tally: &mut FxHashMap<String, SincePollDispatch>,
    url: &str,
    sampled_at: Option<Instant>,
) -> (u64, u64, bool, u64) {
    tally.get_mut(url).map_or((0, 0, false, 0), |dispatch| {
        if let Some(sampled_at) = sampled_at {
            dispatch.release_through(sampled_at);
        }
        (dispatch.tokens, dispatch.requests, false, dispatch.picked)
    })
}

#[derive(Clone, Copy, Debug)]
struct ReportFacts {
    queued_tokens: f64,
    running_estimated_tokens: f64,
    decode_kv_tokens: Option<u32>,
    reported_requests: u64,
    kv_pressure: f64,
    token_usage: f64,
    resident_tokens: Option<f64>,
    live_rate: Option<f64>,
}

impl ReportFacts {
    fn running_tokens(&self, use_kv: bool) -> f64 {
        if use_kv {
            self.running_estimated_tokens
                .max(f64::from(self.decode_kv_tokens.unwrap_or_default()) - self.queued_tokens)
        } else {
            self.running_estimated_tokens
        }
    }
}

#[derive(Clone, Copy)]
struct ScoreInputs {
    use_kv: bool,
    decode_unaccounted_tokens: f64,
    nominal_throughput: f64,
    fleet_has_loads: bool,
    peer_baseline: f64,
}

#[derive(Clone, Copy, Debug)]
enum Objective {
    ExpectedWait,
    ResidentWork { request_tokens: u64 },
}

#[derive(Clone, Copy)]
struct ResidentInputs {
    request_tokens: f64,
    fleet_has_resident: bool,
    peer_baseline: f64,
}

/// An engine never clears `gen_throughput`, so an idle rank reports a residual or nothing; a rank
/// with nothing running contributes no rate.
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

    #[cfg(test)]
    pub(crate) fn with_tie_break_seed(mut self, seed: u64) -> Self {
        self.tie_rng = Some(Mutex::new(StdRng::seed_from_u64(seed)));
        self
    }

    fn tie_draw(&self, n: u32) -> u32 {
        match &self.tie_rng {
            Some(rng) => rng
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .random_range(0..n),
            None => rand::rng().random_range(0..n),
        }
    }

    #[cfg(test)]
    pub(crate) fn params_for_test(&self) -> (f64, u32, f64) {
        (
            self.kv_pressure_weight,
            self.mean_prefill_tokens,
            self.default_throughput,
        )
    }

    #[cfg(test)]
    pub(crate) fn picked_for_test(&self, url: &str) -> u64 {
        self.tally
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(url)
            .map_or(0, |dispatch| dispatch.picked)
    }

    fn snapshot(&self) -> Option<Arc<LoadSnapshot>> {
        let feed = self
            .loads
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        feed.as_ref().map(|rx| rx.borrow().clone())
    }

    fn resolve(
        &self,
        idx: usize,
        worker: &Arc<dyn Worker>,
        snapshot: Option<&LoadSnapshot>,
        read_credit: &mut impl FnMut(&str, Option<Instant>) -> (u64, u64, bool, u64),
        expected_wait: bool,
    ) -> Candidate {
        let url = worker.url();
        let report = snapshot.and_then(|snapshot| snapshot.live_report_with_decode_slot(worker));
        let sampled_at = report.map(|(_, sampled_at, _)| sampled_at);
        let decode_slot = report.and_then(|(_, _, slot)| slot);
        let (since_poll_tokens, since_poll_requests, release, picked) =
            read_credit(url, sampled_at);
        Candidate {
            idx,
            // A report without a reading keeps its sample instant: the dispatches made at or before
            // it are the engine's by then.
            report: report.and_then(|(load, sampled_at, _)| {
                self.report_facts(worker, load, expected_wait, sampled_at)
            }),
            decode_slot,
            since_poll_tokens,
            since_poll_requests,
            sampled_at,
            release,
            picked,
        }
    }

    /// Inlined into `Self::resolve` explicitly: left to the inliner it stays a call and the copy of
    /// its result stalls on store forwarding.
    #[inline(always)]
    fn report_facts(
        &self,
        worker: &Arc<dyn Worker>,
        load: &WorkerLoadResponse,
        expected_wait: bool,
        sampled_at: Instant,
    ) -> Option<ReportFacts> {
        let role = worker.worker_type();
        let facts = ReportFacts {
            queued_tokens: self.queued_tokens(load),
            running_estimated_tokens: if !expected_wait {
                0.0
            } else if role == &WorkerType::Prefill {
                self.running_estimated_tokens(load, sampled_at, Instant::now())?
            } else {
                load.loads
                    .iter()
                    .map(|rank| {
                        rank.num_running_reqs.max(0) as f64 * self.mean_prefill_tokens as f64
                    })
                    .sum()
            },
            decode_kv_tokens: if expected_wait && role == &WorkerType::Decode {
                load.decode_active_kv_tokens(&worker.metadata().spec)
            } else {
                Some(0)
            },
            reported_requests: u64::try_from(load.total_running_reqs() + load.total_waiting_reqs())
                .unwrap_or(0),
            kv_pressure: load.effective_kv_pressure(),
            token_usage: load.effective_token_usage(),
            resident_tokens: load
                .total_resident_tokens()
                .map(|tokens| tokens.max(0) as f64),
            live_rate: Self::live_drain_rate(worker, load),
        };
        (!(expected_wait && facts.kv_pressure.is_nan())).then_some(facts)
    }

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
        let (tokens, requests, _, _) =
            credit_read(&tally, url, report.map(|(_, sampled_at)| sampled_at));
        (report.is_some(), tokens, requests)
    }

    #[cfg(test)]
    fn held_dispatches_for_test(&self, url: &str) -> usize {
        self.tally
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(url)
            .map_or(0, |dispatch| dispatch.dispatches.len())
    }

    fn score(&self, worker: &Arc<dyn Worker>, candidate: &Candidate, inputs: &ScoreInputs) -> f64 {
        let ScoreInputs {
            use_kv,
            decode_unaccounted_tokens,
            nominal_throughput,
            fleet_has_loads,
            peer_baseline,
        } = *inputs;
        match candidate.report {
            Some(report) => {
                let base_reported = report.queued_tokens + report.running_estimated_tokens;
                let reported_work = report.queued_tokens + report.running_tokens(use_kv);
                let unaccounted = Self::unaccounted_requests(
                    worker,
                    report.reported_requests,
                    candidate.since_poll_requests,
                );
                let mean = f64::from(self.mean_prefill_tokens);
                let unaccounted_work = if unaccounted == 0 {
                    0.0
                } else if use_kv && worker.worker_type() == &WorkerType::Decode {
                    let active = f64::from(report.decode_kv_tokens.unwrap_or_default());
                    let explained_kv = base_reported
                        .max(report.reported_requests as f64 * decode_unaccounted_tokens);
                    let excess_kv = (active - explained_kv).max(0.0);
                    (unaccounted as f64 * decode_unaccounted_tokens - excess_kv)
                        .max(unaccounted as f64 * mean)
                } else {
                    unaccounted as f64 * mean
                };
                let queued_tokens = reported_work + unaccounted_work;
                ExpectedWait::new(
                    queued_tokens,
                    self.drain_rate_for(worker, report.live_rate, nominal_throughput),
                    report.kv_pressure,
                    self.kv_pressure_weight,
                )
                .seconds(candidate.since_poll_tokens)
            }
            // Unknown load must not read as idle, or every request would herd onto the worker whose
            // report is missing; nor must it be starved.
            None if fleet_has_loads => {
                let rate = self.drain_rate_for(worker, None, nominal_throughput);
                peer_baseline
                    + Self::in_flight(worker, candidate) as f64 * self.mean_prefill_tokens as f64
                        / rate
            }
            None => Self::in_flight(worker, candidate) as f64,
        }
    }

    /// A pick whose load guard is taken is in both counts, so the larger is the count.
    fn in_flight(worker: &Arc<dyn Worker>, candidate: &Candidate) -> u64 {
        (worker.load() as u64).max(candidate.picked)
    }

    /// Decode and regular `gen_throughput` scales with `num_running_reqs`, so dividing work by it
    /// prices new prompts lower on busier workers. A non-finite rate is no live rate.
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
            WorkerType::Decode | WorkerType::Regular => None,
            WorkerType::Encode => {
                let live = live_throughput(load);
                (live.is_finite() && live > 0.0).then_some(live)
            }
        }
    }

    fn drain_rate(live_rate: Option<f64>, nominal_throughput: f64) -> f64 {
        live_rate.unwrap_or(nominal_throughput)
    }

    fn drain_rate_for(
        &self,
        worker: &Arc<dyn Worker>,
        live_rate: Option<f64>,
        nominal_throughput: f64,
    ) -> f64 {
        if matches!(
            worker.worker_type(),
            WorkerType::Decode | WorkerType::Regular
        ) {
            self.default_throughput
        } else {
            Self::drain_rate(live_rate, nominal_throughput)
        }
    }

    fn score_inputs(&self, workers: &[Arc<dyn Worker>], candidates: &[Candidate]) -> ScoreInputs {
        let (mut tp_sum, mut tp_count) = (0.0, 0u32);
        let mut reporting = 0;
        let mut use_kv = true;
        let mut decode_mean = DecodeActiveKvMean::default();
        for candidate in candidates {
            let Some(report) = candidate.report else {
                continue;
            };
            reporting += 1;
            use_kv &= report.decode_kv_tokens.is_some();
            if let Some(slot) = candidate.decode_slot {
                decode_mean.record_slot(slot);
            }
            if let Some(rate) = report.live_rate {
                tp_sum += rate;
                tp_count += 1;
            }
        }
        let mean_prefill = f64::from(self.mean_prefill_tokens);
        let pool_mean = if use_kv {
            decode_mean.mean_active_tokens()
        } else {
            0
        };
        let decode_unaccounted_tokens = f64::from(pool_mean).max(mean_prefill);
        let nominal_throughput = if tp_count > 0 && tp_sum.is_finite() {
            tp_sum / tp_count as f64
        } else {
            self.default_throughput
        };
        let mut inputs = ScoreInputs {
            use_kv,
            decode_unaccounted_tokens,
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
            None => {
                // The picks stand in for a missing report, not for one without resident tokens.
                let in_flight = if candidate.report.is_none() {
                    Self::in_flight(worker, candidate)
                } else {
                    worker.load() as u64
                } as f64;
                if inputs.fleet_has_resident {
                    inputs.peer_baseline + in_flight * (mean_prefill + inputs.request_tokens)
                } else {
                    in_flight
                }
            }
        }
    }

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

    /// Backends scored from Prometheus gauges report a queue depth but no token count; their queue
    /// is estimated at the mean prefill instead of read as empty.
    fn queued_tokens(&self, load: &WorkerLoadResponse) -> f64 {
        let reported = load.total_waiting_uncached_tokens();
        if reported > 0 {
            return reported as f64;
        }
        load.total_waiting_reqs().max(0) as f64 * self.mean_prefill_tokens as f64
    }

    /// A partial or invalid estimate makes the report unreadable.
    fn running_estimated_tokens(
        &self,
        load: &WorkerLoadResponse,
        sampled_at: Instant,
        now: Instant,
    ) -> Option<f64> {
        load.loads.iter().try_fold(0., |sum, rank| {
            let work = match (
                rank.estimated_running_prefill_tokens,
                rank.estimated_prefill_token_rate,
            ) {
                (None, None) => {
                    rank.num_running_reqs.max(0) as f64 * self.mean_prefill_tokens as f64
                }
                (Some(work), Some(rate))
                    if work.is_finite()
                        && work >= 0.
                        && rate.is_finite()
                        && rate >= 0.
                        && (work == 0. || rate > 0.) =>
                {
                    let age = now.saturating_duration_since(rank.sampled_at.unwrap_or(sampled_at));
                    (work - rate * age.as_secs_f64()).max(0.)
                }
                _ => return None,
            };
            (sum + work).is_finite().then_some(sum + work)
        })
    }

    /// Under a backlog before the engine's queue, reports read nearly idle while the router piles
    /// on, so the router's own in-flight count floors the report.
    fn unaccounted_requests(
        worker: &Arc<dyn Worker>,
        reported_requests: u64,
        since_poll_requests: u64,
    ) -> u64 {
        (worker.load() as u64).saturating_sub(reported_requests.saturating_add(since_poll_requests))
    }

    fn request_tokens(&self, info: &SelectWorkerInfo) -> u64 {
        info.tokens
            .map(|t| t.len() as u64)
            .unwrap_or(self.mean_prefill_tokens as u64)
    }

    pub(super) fn mean_prefill_tokens(&self) -> u32 {
        self.mean_prefill_tokens
    }

    pub(super) fn select_min_expected_wait(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
        policy: &'static str,
    ) -> Option<usize> {
        self.select_min_expected_wait_credited(workers, candidates, info, policy, None)
    }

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
                false,
            )
        })
    }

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
                false,
            )
        })
    }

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
        hold_guard: bool,
    ) -> Option<usize> {
        let snapshot = self.snapshot();
        let snapshot = snapshot.as_deref();

        let mut held = (hold_guard || candidates.len() <= HELD_GUARD_CANDIDATES).then(|| {
            self.tally
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        });
        let expected_wait = matches!(objective, Objective::ExpectedWait);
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
                        expected_wait,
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
                        expected_wait,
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

        // Every score here must be a number: a comparison with a NaN is false both ways, so a NaN
        // score would keep or skip its worker by position.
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
                    "running_estimated_tokens": report.map(|report| report.running_tokens(inputs.use_kv)),
                    "kv_pressure": report.map(|report| report.kv_pressure),
                    "resident_token_usage": report.map(|report| report.token_usage),
                    "drain_rate": report.map(|report| {
                        self.drain_rate_for(worker, report.live_rate, inputs.nominal_throughput)
                    }),
                    "since_poll_tokens": candidate.since_poll_tokens,
                    "unaccounted_requests": report.map(|report| {
                        Self::unaccounted_requests(
                            worker,
                            report.reported_requests,
                            candidate.since_poll_requests,
                        )
                    }),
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
        let best_picked = best.picked;
        let best = best.idx;

        let req_tokens = credit.map_or_else(|| self.request_tokens(info), |credit| credit(best));
        let dark_split =
            held.is_none() && resolved.iter().all(|candidate| candidate.report.is_none());
        let mut tally = match held.take() {
            Some(guard) => guard,
            None => self
                .tally
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        };
        // Decisions that read the same picks at once would all take the same worker, so one whose
        // worker was taken since decides again under one guard. A count that rose elsewhere leaves
        // this worker the least picked.
        if dark_split
            && tally
                .get(workers[best].url())
                .map_or(0, |dispatch| dispatch.picked)
                > best_picked
        {
            drop(tally);
            return self.decide(
                workers, candidates, info, policy, objective, credit, resolved, true,
            );
        }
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

    /// The hook names the worker, not the request: the end of a request this policy did not pick
    /// releases another's pick, until the next load poll sets the count right.
    fn on_request_complete(&self, worker_url: &str) {
        if let Some(dispatch) = self
            .tally
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_mut(worker_url)
        {
            dispatch.picked = dispatch.picked.saturating_sub(1);
        }
    }

    /// A worker with nothing in flight gets no entry: a poll can outlast the worker's removal, and
    /// no later poll would clear the entry.
    fn reconcile_in_flight(&self, worker_url: &str, in_flight: usize) {
        let mut tally = self
            .tally
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let dispatch = if in_flight > 0 {
            Some(tally.entry(worker_url.to_string()).or_default())
        } else {
            tally.get_mut(worker_url)
        };
        if let Some(dispatch) = dispatch {
            dispatch.reconcile(in_flight as u64);
        }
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
    use std::{collections::HashMap, time::Duration};

    use openai_protocol::worker::SchedulerLoadSnapshot;
    use smg_worker::{
        identity::basic::WorkerType,
        load::state::{one_rank_load, one_rank_load_reqs_only, TestFeed},
        test_support::no_health_check,
    };

    use super::*;
    use crate::{
        policies::test_support::{fed_pair, make_worker, make_workers},
        routers::{
            common::snapshot::test_support::worker_of, grpc::backend_client::BasicWorkerBuilder,
        },
    };

    #[test]
    fn prefill_work_changes_prefill_selection_and_preserves_decode_selection() {
        for role in [WorkerType::Prefill, WorkerType::Decode] {
            let policy = LeastLoadPolicy::new();
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            let workers: Vec<_> = ["http://a:8000", "http://b:8000"]
                .into_iter()
                .map(|url| worker_of(url, role))
                .collect();
            let loads = workers
                .iter()
                .enumerate()
                .map(|(i, worker)| {
                    (
                        worker.url().to_string(),
                        WorkerLoadResponse {
                            dp_rank_count: 1,
                            loads: vec![SchedulerLoadSnapshot {
                                num_running_reqs: if i == 0 { 9 } else { 1 },
                                estimated_running_prefill_tokens: Some(if i == 0 {
                                    100.
                                } else {
                                    32000.
                                }),
                                estimated_prefill_token_rate: Some(8000.),
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                    )
                })
                .collect();
            feed.publish(&loads);
            let expected = if role == WorkerType::Prefill { 0 } else { 1 };
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(expected)
            );
        }
    }

    #[test]
    fn running_prefill_work_ages_without_changing_waiting_work() {
        let policy = LeastLoadPolicy::new();
        let mut report = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 9,
                num_waiting_uncached_tokens: 45000,
                estimated_running_prefill_tokens: Some(32000.),
                estimated_prefill_token_rate: Some(8000.),
                ..Default::default()
            }],
            ..Default::default()
        };
        let start = Instant::now();
        let later = start + Duration::from_secs(1);
        assert_eq!(
            policy.running_estimated_tokens(&report, start, later),
            Some(24000.)
        );
        assert_eq!(
            policy.running_estimated_tokens(&report, start, start + Duration::from_secs(5)),
            Some(0.)
        );
        assert_eq!(policy.queued_tokens(&report), 45000.);
        report.loads[0].estimated_running_prefill_tokens = None;
        report.loads[0].estimated_prefill_token_rate = None;
        assert_eq!(
            policy.running_estimated_tokens(&report, start, start),
            Some(9216.)
        );
        report.loads[0].estimated_prefill_token_rate = Some(8000.);
        assert_eq!(policy.running_estimated_tokens(&report, start, start), None);
    }

    #[test]
    fn a_partial_prefill_estimate_preserves_resident_tokens() {
        let policy = LeastLoadPolicy::new();
        let worker = worker_of("http://a:8000", WorkerType::Prefill);
        let mut report = one_rank_load(0, 0.5, 100.0);
        report.loads[0].num_resident_tokens = Some(4000);
        report.loads[0].estimated_running_prefill_tokens = Some(100.);
        let now = Instant::now();
        assert!(policy.report_facts(&worker, &report, true, now).is_none());
        let facts = policy.report_facts(&worker, &report, false, now).unwrap();
        assert_eq!(facts.resident_tokens, Some(4000.));
    }

    #[test]
    fn each_rank_ages_from_its_own_sample() {
        let first = Instant::now();
        let last = first + Duration::from_millis(100);
        let report = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    sampled_at: Some(first),
                    estimated_running_prefill_tokens: Some(32_000.),
                    estimated_prefill_token_rate: Some(80_000.),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    sampled_at: Some(last),
                    estimated_running_prefill_tokens: Some(10_000.),
                    estimated_prefill_token_rate: Some(40_000.),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let policy = LeastLoadPolicy::new();
        for sampled_at in [first, last] {
            assert_eq!(
                policy.running_estimated_tokens(&report, sampled_at, last),
                Some(34_000.)
            );
        }
    }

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
            let prefill = (10_000.0 + 1024.0) / 4_000.0;
            assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), prefill);
            assert_eq!(
                policy.score(&workers[1], &candidates[1], &inputs),
                prefill + 1024.0 / 4_000.0
            );
        }
    }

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
            let expected = (10_000.0 + 1024.0) / 4_000.0;
            assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), expected);
            assert_eq!(
                policy.score(&workers[1], &candidates[1], &inputs),
                expected + 1024.0 / 4_000.0
            );
        }
    }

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

    #[test]
    fn busy_regular_worker_does_not_attract_traffic_through_higher_gen_throughput() {
        let regular_load = |running: i32, waiting: i32, usage: f64, gen_tp: f64| {
            let mut load = one_rank_load(0, usage, gen_tp);
            load.loads[0].num_running_reqs = running;
            load.loads[0].num_waiting_reqs = waiting;
            load
        };
        let workers: Vec<Arc<dyn Worker>> = ["http://regular-busy:1", "http://regular-light:2"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Regular))
            .collect();
        let snapshot = HashMap::from([
            (
                workers[0].url().to_string(),
                regular_load(12, 2, 0.50, 2_000.0),
            ),
            (
                workers[1].url().to_string(),
                regular_load(2, 0, 0.10, 150.0),
            ),
        ]);
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        feed.publish(&snapshot);
        let long_prompt = vec![1u32; 128_000];
        let long_info = SelectWorkerInfo {
            tokens: Some(&long_prompt),
            ..Default::default()
        };
        let long_picks: Vec<usize> = (0..4)
            .map(|_| {
                policy
                    .select_worker(&workers, &long_info)
                    .expect("a healthy regular worker")
            })
            .collect();
        assert_eq!(
            long_picks,
            vec![1, 0, 1, 0],
            "long-prompt burst must start on the light regular worker and water-fill evenly"
        );
    }

    #[test]
    fn generation_rate_still_prices_encode() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
            BasicWorkerBuilder::new("http://worker:1")
                .worker_type(WorkerType::Encode)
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
            assert_eq!(
                policy.score(&workers[0], &candidates[0], &inputs),
                (10_000.0 + 1024.0) / expected
            );
        }
    }

    fn decode_poll(running: i32, active: f64, verified: bool) -> WorkerLoadResponse {
        use smg_grpc_client::sglang_proto::{GetLoadsResponse, SchedulerLoad};

        WorkerLoadResponse::from(GetLoadsResponse {
            dp_rank_count: 1,
            dp_rank_count_verified: verified,
            loads: vec![SchedulerLoad {
                num_running_reqs: running,
                max_total_num_tokens: 128_000,
                token_usage: 0.9,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    #[test]
    fn decode_prices_active_kv_after_credit_release() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers =
            ["http://long:1", "http://short:2"].map(|url| worker_of(url, WorkerType::Decode));
        let prompt = vec![1; 28_000];
        let info = SelectWorkerInfo {
            tokens: Some(&prompt),
            ..Default::default()
        };
        for _ in 0..3 {
            assert_eq!(
                policy.select_min_expected_wait(&workers, &[0], &info, "least_load"),
                Some(0)
            );
        }
        assert_eq!(
            policy.load_state_for_test(workers[0].url()),
            (false, 84_000, 3)
        );
        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), decode_poll(3, 0.65, true)),
            (workers[1].url().to_string(), decode_poll(8, 0.03, true)),
        ]));
        assert_eq!(policy.load_state_for_test(workers[0].url()), (true, 0, 0));
        assert_eq!(policy.select_worker(&workers, &info), Some(1));
    }

    #[test]
    fn decode_transfer_counts_once_while_waiting_and_running() {
        let policy = LeastLoadPolicy::new();
        let worker = worker_of("http://decode:1", WorkerType::Decode);
        for (running, waiting) in [(1, 32_768), (2, 0)] {
            let mut load = decode_poll(running, 33_792.0 / 128_000.0, true);
            load.loads[0].num_waiting_reqs = i32::from(waiting > 0);
            load.loads[0].num_waiting_uncached_tokens = waiting;
            let facts = policy
                .report_facts(&worker, &load, true, Instant::now())
                .unwrap();
            assert_eq!(facts.queued_tokens + facts.running_tokens(true), 33_792.0);
        }
    }

    #[test]
    fn idle_legacy_peer_keeps_the_floor_between_reports() {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers =
            ["http://long:1", "http://idle:2"].map(|url| worker_of(url, WorkerType::Decode));
        let mut idle = decode_poll(0, 0.0, true);
        idle.loads[0].active_token_usage = None;
        idle.loads[0].token_usage = 0.0;
        feed.publish(&HashMap::from([
            (workers[0].url().to_owned(), decode_poll(3, 0.65, true)),
            (workers[1].url().to_owned(), idle),
        ]));
        let prompt = vec![1; 8192];
        let info = SelectWorkerInfo {
            tokens: Some(&prompt),
            ..Default::default()
        };
        for _ in 0..2 {
            assert_eq!(policy.select_worker(&workers, &info), Some(1));
        }
    }

    #[test]
    fn only_reporting_decode_peers_need_comparable_kv() {
        for role in [WorkerType::Decode, WorkerType::Regular, WorkerType::Prefill] {
            let workers =
                ["http://a:1", "http://b:2", "http://dark:3"].map(|url| worker_of(url, role));
            let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
            let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
            for verified in [false, true] {
                feed.publish(&HashMap::from([
                    (workers[0].url().to_owned(), decode_poll(3, 0.65, true)),
                    (workers[1].url().to_owned(), decode_poll(8, 0.03, verified)),
                ]));
                let rows = policy.resolve_for_test(&workers, &[0, 1, 2]);
                let inputs = policy.score_inputs(&workers, &rows);
                let score = |i: usize| policy.score(&workers[i], &rows[i], &inputs);
                let long = if verified && role == WorkerType::Decode {
                    83_200.0
                } else {
                    3072.0
                };
                assert_eq!(score(0), long / 2000.0);
                assert_eq!(score(1), 8192.0 / 2000.0);
                assert_eq!(score(2), score(0).min(score(1)));
            }
        }
    }

    #[test]
    fn pinned_dp_decode_ranks_price_active_kv_and_fallback_with_grouped_peer() {
        use smg_grpc_client::sglang_proto::{GetLoadsResponse, SchedulerLoad};

        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let dp_workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new("grpc://decode:50051")
                        .worker_type(WorkerType::Decode)
                        .health_config(no_health_check())
                        .dp_config(rank, 4)
                        .build(),
                )
            })
            .collect();
        let whole = WorkerLoadResponse::from(GetLoadsResponse {
            dp_rank_count: 4,
            dp_rank_count_verified: true,
            loads: vec![
                SchedulerLoad {
                    dp_rank: 0,
                    num_running_reqs: 3,
                    max_total_num_tokens: 128_000,
                    token_usage: 0.70,
                    active_token_usage: Some(0.65),
                    ..Default::default()
                },
                SchedulerLoad {
                    dp_rank: 1,
                    num_running_reqs: 8,
                    max_total_num_tokens: 128_000,
                    token_usage: 0.10,
                    active_token_usage: Some(0.03),
                    ..Default::default()
                },
                SchedulerLoad {
                    dp_rank: 2,
                    num_running_reqs: 8,
                    max_total_num_tokens: 128_000,
                    token_usage: 0.10,
                    active_token_usage: Some(0.03),
                    ..Default::default()
                },
                SchedulerLoad {
                    dp_rank: 3,
                    num_running_reqs: 8,
                    max_total_num_tokens: 128_000,
                    token_usage: 0.10,
                    active_token_usage: Some(0.03),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let mut loads: HashMap<String, WorkerLoadResponse> = dp_workers
            .iter()
            .enumerate()
            .map(|(rank, worker)| {
                (
                    worker.url().to_owned(),
                    whole.clone().for_dp_rank(Some(rank)).unwrap(),
                )
            })
            .collect();
        feed.publish(&loads);

        let rows = policy.resolve_for_test(&dp_workers, &[0, 1, 2, 3]);
        let inputs = policy.score_inputs(&dp_workers, &rows);
        assert!(inputs.use_kv);
        assert_eq!(
            policy.score(&dp_workers[0], &rows[0], &inputs),
            83_200.0 / 2000.0
        );
        assert_eq!(
            policy.score(&dp_workers[1], &rows[1], &inputs),
            8_192.0 / 2000.0
        );
        let picked = policy
            .select_worker(&dp_workers, &SelectWorkerInfo::default())
            .expect("a pinned decode rank");
        assert_ne!(picked, 0, "must steer away from the heavy-KV rank 0");

        // Mixing in a grouped DP decode peer disables active KV pricing for the pool.
        let mut grouped_spec = openai_protocol::worker::WorkerSpec::new("grpc://grouped:50051");
        grouped_spec.worker_type = WorkerType::Decode;
        grouped_spec.dp_size = Some(4);
        let grouped: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(grouped_spec)
                .health_config(no_health_check())
                .build(),
        );
        loads.insert(grouped.url().to_owned(), whole);
        feed.publish(&loads);
        let mut mixed = dp_workers;
        mixed.push(grouped);
        let mixed_rows = policy.resolve_for_test(&mixed, &[0, 1, 2, 3, 4]);
        let mixed_inputs = policy.score_inputs(&mixed, &mixed_rows);
        assert!(!mixed_inputs.use_kv);
        assert_eq!(
            policy.score(&mixed[0], &mixed_rows[0], &mixed_inputs),
            3_072.0 / 2000.0
        );
    }

    #[test]
    fn pinned_dp_decode_ranks_preserve_order_with_unequal_capacities() {
        use smg_grpc_client::sglang_proto::{GetLoadsResponse, SchedulerLoad};

        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new("grpc://decode-unequal:50051")
                        .worker_type(WorkerType::Decode)
                        .health_config(no_health_check())
                        .dp_config(rank, 2)
                        .build(),
                )
            })
            .collect();
        let whole = WorkerLoadResponse::from(GetLoadsResponse {
            dp_rank_count: 2,
            dp_rank_count_verified: true,
            loads: vec![
                SchedulerLoad {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    max_total_num_tokens: 64_000,
                    token_usage: 0.50,
                    ..Default::default()
                },
                SchedulerLoad {
                    dp_rank: 1,
                    num_running_reqs: 1,
                    max_total_num_tokens: 128_000,
                    token_usage: 0.40,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let loads: HashMap<String, WorkerLoadResponse> = workers
            .iter()
            .enumerate()
            .map(|(rank, w)| {
                (
                    w.url().to_owned(),
                    whole.clone().for_dp_rank(Some(rank)).unwrap(),
                )
            })
            .collect();
        feed.publish(&loads);

        let rows = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &rows);
        assert!(inputs.use_kv);
        assert_eq!(
            policy.score(&workers[0], &rows[0], &inputs),
            32_000.0 / 2000.0
        );
        assert_eq!(
            policy.score(&workers[1], &rows[1], &inputs),
            51_200.0 / 2000.0
        );
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    fn decode_load(running: i32, active: f64, capacity: i32, verified: bool) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: !verified,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: running,
                max_total_num_tokens: capacity,
                token_usage: 0.9,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn decode_unaccounted_requests_price_at_pool_mean_and_absorb_pre_enqueue_transfers() {
        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers = ["http://d0:1", "http://d1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..5 {
            workers[0].increment_load();
        }
        for _ in 0..4 {
            workers[1].increment_load();
        }
        feed.publish_with_workers(
            &workers,
            &HashMap::from([
                (
                    workers[0].url().to_owned(),
                    decode_load(3, 0.45, 1_000_000, true),
                ),
                (
                    workers[1].url().to_owned(),
                    decode_load(4, 0.60, 1_000_000, true),
                ),
            ]),
        );
        let rows = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &rows);
        assert!(inputs.use_kv, "verified decode reports enable active kv");
        assert_eq!(inputs.decode_unaccounted_tokens, 150_000.0);
        assert_eq!(
            policy.score(&workers[0], &rows[0], &inputs),
            750_000.0 / 2000.0,
            "3 reported (450k) plus 2 unallocated unaccounted (300k)"
        );
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1),
            "600k peer beats 450k reported plus 300k unaccounted"
        );

        // Pre-enqueue transfer already in active KV: t0 has 2 running + 1 allocated transfer (450k, 3 in flight).
        let transfer = ["http://t0:1", "http://t1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..3 {
            transfer[0].increment_load();
        }
        for _ in 0..4 {
            transfer[1].increment_load();
        }
        feed.publish_with_workers(
            &transfer,
            &HashMap::from([
                (
                    transfer[0].url().to_owned(),
                    decode_load(2, 0.45, 1_000_000, true),
                ),
                (
                    transfer[1].url().to_owned(),
                    decode_load(4, 0.60, 1_000_000, true),
                ),
            ]),
        );
        let rows = policy.resolve_for_test(&transfer, &[0, 1]);
        let inputs = policy.score_inputs(&transfer, &rows);
        assert_eq!(
            inputs.decode_unaccounted_tokens, 150_000.0,
            "clean peer keeps pool mean at 150k despite pre-enqueue transfer on t0"
        );
        assert_eq!(
            policy.score(&transfer[0], &rows[0], &inputs),
            451_024.0 / 2000.0,
            "allocated transfer in active KV is not double-counted at full context"
        );
        assert_eq!(
            policy.select_worker(&transfer, &SelectWorkerInfo::default()),
            Some(0),
            "worker holding 450k active beats peer holding 600k"
        );

        // Known waiting queue tokens must not be discounted as pre-enqueue transfer excess.
        let waiting = ["http://w0:1", "http://w1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..2 {
            waiting[0].increment_load();
        }
        waiting[1].increment_load();
        let make_waiter = |active: f64| WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: false,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 0,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 35_000,
                max_total_num_tokens: 1_000_000,
                token_usage: 0.9,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        };
        let score_at = |active: f64| {
            feed.publish_with_workers(
                &waiting,
                &HashMap::from([
                    (waiting[0].url().to_owned(), make_waiter(active)),
                    (
                        waiting[1].url().to_owned(),
                        decode_load(1, 0.01, 1_000_000, true),
                    ),
                ]),
            );
            let rows = policy.resolve_for_test(&waiting, &[0, 1]);
            let inputs = policy.score_inputs(&waiting, &rows);
            assert_eq!(inputs.decode_unaccounted_tokens, 10_000.0);
            policy.score(&waiting[0], &rows[0], &inputs)
        };
        assert_eq!(score_at(0.0), 45_000.0 / 2000.0);
        assert_eq!(score_at(0.035), 45_000.0 / 2000.0);
        assert_eq!(score_at(0.040), 45_000.0 / 2000.0);
        assert_eq!(score_at(0.060), 61_024.0 / 2000.0);

        // Only the compared decoders (B-only and A+B) contribute to the mean, excluding model C.
        let make_models_decode = |url: &str, models: &[&str]| -> Arc<dyn Worker> {
            use smg_worker::{model_card::ModelCard, test_support::no_health_check};

            use crate::routers::grpc::backend_client::BasicWorkerBuilder;
            let w = BasicWorkerBuilder::new(url)
                .models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(*m))
                        .collect::<Vec<_>>(),
                )
                .worker_type(WorkerType::Decode)
                .health_config(no_health_check())
                .build();
            w.set_status(smg_worker::worker::WorkerStatus::Ready);
            Arc::new(w)
        };
        let b_only = make_models_decode("http://mb0:1", &["model-b"]);
        let ab = make_models_decode("http://mab:2", &["model-a", "model-b"]);
        let c_only = make_models_decode("http://mc0:3", &["model-c"]);
        for _ in 0..4 {
            b_only.increment_load();
            c_only.increment_load();
        }
        for _ in 0..5 {
            ab.increment_load();
        }
        let all_models = [Arc::clone(&b_only), Arc::clone(&ab), Arc::clone(&c_only)];
        feed.publish_with_workers(
            &all_models,
            &HashMap::from([
                (
                    b_only.url().to_owned(),
                    decode_load(4, 0.60, 1_000_000, true),
                ),
                (ab.url().to_owned(), decode_load(0, 0.0, 1_000_000, true)),
                (
                    c_only.url().to_owned(),
                    decode_load(4, 0.04, 1_000_000, true),
                ),
            ]),
        );
        let b_pool = [Arc::clone(&b_only), Arc::clone(&ab)];
        assert_eq!(
            policy.select_worker(&b_pool, &SelectWorkerInfo::default()),
            Some(0),
            "compared model-b pool folds only its own 150k mean (isolated from model-c) so 600k beats 5*150k"
        );
    }

    #[test]
    fn drained_decode_worker_and_fallback_cases_price_unaccounted_requests_consistently() {
        let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));

        let drained = ["http://d0:1", "http://d1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..5 {
            drained[0].increment_load();
        }
        for _ in 0..4 {
            drained[1].increment_load();
        }
        feed.publish_with_workers(
            &drained,
            &HashMap::from([
                (
                    drained[0].url().to_owned(),
                    decode_load(0, 0.0, 1_000_000, true),
                ),
                (
                    drained[1].url().to_owned(),
                    decode_load(4, 0.60, 1_000_000, true),
                ),
            ]),
        );
        assert_eq!(
            policy.select_worker(&drained, &SelectWorkerInfo::default()),
            Some(1),
            "drained worker with 5 unaccounted (750k) yields to 600k peer"
        );

        let cold = ["http://c0:1", "http://c1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..2 {
            cold[0].increment_load();
        }
        cold[1].increment_load();
        feed.publish_with_workers(
            &cold,
            &HashMap::from([
                (
                    cold[0].url().to_owned(),
                    decode_load(0, 0.0, 1_000_000, true),
                ),
                (
                    cold[1].url().to_owned(),
                    decode_load(0, 0.0, 1_000_000, true),
                ),
            ]),
        );
        let rows = policy.resolve_for_test(&cold, &[0, 1]);
        let inputs = policy.score_inputs(&cold, &rows);
        assert_eq!(inputs.decode_unaccounted_tokens, 1024.0);
        assert_eq!(policy.score(&cold[0], &rows[0], &inputs), 2048.0 / 2000.0);

        let short = ["http://s0:1", "http://s1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..6 {
            short[0].increment_load();
        }
        for _ in 0..5 {
            short[1].increment_load();
        }
        feed.publish_with_workers(
            &short,
            &HashMap::from([
                (
                    short[0].url().to_owned(),
                    decode_load(4, 0.08, 10_000, true),
                ),
                (
                    short[1].url().to_owned(),
                    decode_load(5, 0.10, 10_000, true),
                ),
            ]),
        );
        let rows = policy.resolve_for_test(&short, &[0, 1]);
        let inputs = policy.score_inputs(&short, &rows);
        assert_eq!(inputs.decode_unaccounted_tokens, 1024.0);
        assert_eq!(policy.score(&short[0], &rows[0], &inputs), 6144.0 / 2000.0);

        let fallback = ["http://f0:1", "http://f1:2"].map(|url| worker_of(url, WorkerType::Decode));
        for _ in 0..5 {
            fallback[0].increment_load();
        }
        for _ in 0..4 {
            fallback[1].increment_load();
        }
        feed.publish_with_workers(
            &fallback,
            &HashMap::from([
                (
                    fallback[0].url().to_owned(),
                    decode_load(3, 0.45, 1_000_000, true),
                ),
                (
                    fallback[1].url().to_owned(),
                    decode_load(4, 0.60, 1_000_000, false),
                ),
            ]),
        );
        let rows = policy.resolve_for_test(&fallback, &[0, 1]);
        let inputs = policy.score_inputs(&fallback, &rows);
        assert!(!inputs.use_kv, "unverified peer disables active kv");
        assert_eq!(
            policy.score(&fallback[0], &rows[0], &inputs),
            5120.0 / 2000.0
        );

        for role in [WorkerType::Regular, WorkerType::Prefill] {
            let workers = ["http://r0:1", "http://r1:2"].map(|url| worker_of(url, role));
            for _ in 0..5 {
                workers[0].increment_load();
            }
            for _ in 0..4 {
                workers[1].increment_load();
            }
            feed.publish_with_workers(
                &workers,
                &HashMap::from([
                    (
                        workers[0].url().to_owned(),
                        decode_load(3, 0.45, 1_000_000, true),
                    ),
                    (
                        workers[1].url().to_owned(),
                        decode_load(4, 0.60, 1_000_000, true),
                    ),
                ]),
            );
            let rows = policy.resolve_for_test(&workers, &[0, 1]);
            let inputs = policy.score_inputs(&workers, &rows);
            assert_eq!(inputs.decode_unaccounted_tokens, 1024.0);
            assert_eq!(
                policy.score(&workers[0], &rows[0], &inputs),
                5120.0 / 2000.0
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
        let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
        let workers: Vec<Arc<dyn Worker>> = (0..128)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        let info = SelectWorkerInfo::default();
        let mut hits = vec![0usize; workers.len()];
        for _ in 0..1000 {
            let picked = policy.select_worker(&workers, &info).unwrap();
            hits[picked] += 1;
            policy.on_request_complete(workers[picked].url());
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
    fn a_dark_burst_splits_evenly_before_the_router_takes_its_guards() {
        for seed in 0..30 {
            let policy = LeastLoadPolicy::new().with_tie_break_seed(seed);
            let workers = make_workers(&[
                "http://a:8000",
                "http://b:8000",
                "http://c:8000",
                "http://d:8000",
            ]);
            let mut hits = [0usize; 4];
            for _ in 0..8 {
                hits[policy
                    .select_worker(&workers, &SelectWorkerInfo::default())
                    .unwrap()] += 1;
            }
            assert_eq!(hits, [2, 2, 2, 2], "burst {seed}");
        }
    }

    #[test]
    fn a_dark_burst_splits_evenly_under_both_guard_shapes() {
        for fleet in [HELD_GUARD_CANDIDATES, HELD_GUARD_CANDIDATES + 1] {
            for seed in 0..30 {
                let policy = LeastLoadPolicy::new().with_tie_break_seed(seed);
                let workers: Vec<Arc<dyn Worker>> = (0..fleet)
                    .map(|i| make_worker(&format!("http://w{i}:8000")))
                    .collect();
                let mut hits = vec![0usize; fleet];
                for _ in 0..fleet * 2 {
                    hits[policy
                        .select_worker(&workers, &SelectWorkerInfo::default())
                        .unwrap()] += 1;
                }
                assert_eq!(hits, vec![2; fleet], "{fleet} workers, burst {seed}");
            }
        }
    }

    #[test]
    fn a_read_under_the_read_guard_answers_the_picks() {
        let policy = LeastLoadPolicy::new();
        let workers = make_workers(&["http://a:8000"]);
        policy.reconcile_in_flight(workers[0].url(), 2);
        assert_eq!(policy.resolve_for_test(&workers, &[0])[0].picked, 2);
    }

    #[test]
    fn a_dark_decision_whose_worker_is_taken_meanwhile_decides_again_under_one_guard() {
        let policy = LeastLoadPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = (0..=HELD_GUARD_CANDIDATES)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        let candidates: Vec<usize> = (0..workers.len()).collect();
        let first = std::cell::Cell::new(None);
        let credit = |best: usize| {
            if first.get().is_none() {
                first.set(Some(best));
                assert!(policy.tally.try_write().is_ok(), "no guard while scoring");
                policy.reconcile_in_flight(workers[best].url(), 1);
            } else {
                assert!(policy.tally.try_read().is_err(), "one guard, second pass");
            }
            1
        };
        let picked = policy.select_min_expected_wait_credited(
            &workers,
            &candidates,
            &SelectWorkerInfo::default(),
            "test",
            Some(&credit),
        );
        assert_ne!(picked, first.get());
    }

    /// The router's overload re-check drops a pick before its guard, so no end is ever reported.
    #[test]
    fn the_load_poll_releases_a_pick_the_router_never_dispatched() {
        let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
        let workers = make_workers(&["http://a:8000", "http://b:8000"]);
        workers[1].increment_load();
        let info = SelectWorkerInfo::default();
        for _ in 0..50 {
            assert_eq!(policy.select_worker(&workers, &info), Some(0));
            for _ in 0..2 {
                policy.reconcile_in_flight(workers[0].url(), workers[0].load());
            }
        }
    }

    #[test]
    fn a_poll_inside_a_dark_burst_keeps_the_picks_waiting_for_their_guards() {
        for picks_before_the_poll in 1..8 {
            for seed in 0..30 {
                let policy = LeastLoadPolicy::new().with_tie_break_seed(seed);
                let workers = make_workers(&[
                    "http://a:8000",
                    "http://b:8000",
                    "http://c:8000",
                    "http://d:8000",
                ]);
                let mut hits = [0usize; 4];
                for pick in 0..8 {
                    if pick == picks_before_the_poll {
                        for worker in &workers {
                            policy.reconcile_in_flight(worker.url(), worker.load());
                        }
                    }
                    hits[policy
                        .select_worker(&workers, &SelectWorkerInfo::default())
                        .unwrap()] += 1;
                }
                assert_eq!(
                    hits,
                    [2, 2, 2, 2],
                    "poll after {picks_before_the_poll} picks, burst {seed}"
                );
            }
        }
    }

    #[test]
    fn a_pick_that_never_gets_a_guard_leaves_at_the_second_poll() {
        let policy = LeastLoadPolicy::new();
        let workers = make_workers(&["http://a:8000", "http://b:8000"]);
        let best = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        for picked in [1, 0, 0] {
            policy.reconcile_in_flight(workers[best].url(), 0);
            assert_eq!(policy.resolve_for_test(&workers, &[best])[0].picked, picked);
        }
    }

    #[test]
    fn a_kept_pick_that_gets_its_guard_counts_once() {
        let policy = LeastLoadPolicy::new();
        let workers = make_workers(&["http://a:8000", "http://b:8000"]);
        let best = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        policy.reconcile_in_flight(workers[best].url(), 0);
        assert_eq!(policy.resolve_for_test(&workers, &[best])[0].picked, 1);
        workers[best].increment_load();
        for _ in 0..2 {
            policy.reconcile_in_flight(workers[best].url(), workers[best].load());
            assert_eq!(policy.resolve_for_test(&workers, &[best])[0].picked, 1);
        }
    }

    /// A sticky key or the single-worker shortcut places a request without this policy.
    #[test]
    fn the_load_poll_counts_the_requests_the_policy_never_picked() {
        for seed in 0..30 {
            let policy = LeastLoadPolicy::new().with_tie_break_seed(seed);
            let workers = make_workers(&["http://a:8000", "http://b:8000"]);
            let info = SelectWorkerInfo::default();
            policy.select_worker(&workers, &info);
            policy.select_worker(&workers, &info);
            for worker in &workers {
                policy.on_request_complete(worker.url());
                worker.increment_load();
                policy.reconcile_in_flight(worker.url(), worker.load());
            }
            let first = policy.select_worker(&workers, &info);
            let second = policy.select_worker(&workers, &info);
            assert_ne!(first, second, "burst {seed}");
        }
    }

    #[test]
    fn the_load_poll_counts_the_requests_on_a_worker_not_picked_yet() {
        for seed in 0..30 {
            let policy = LeastLoadPolicy::new().with_tie_break_seed(seed);
            let workers = make_workers(&["http://a:8000", "http://b:8000"]);
            for _ in 0..3 {
                workers[0].increment_load();
            }
            for worker in &workers {
                policy.reconcile_in_flight(worker.url(), worker.load());
            }
            let info = SelectWorkerInfo::default();
            let mut hits = [0usize; 2];
            for _ in 0..7 {
                hits[policy.select_worker(&workers, &info).unwrap()] += 1;
            }
            assert_eq!(hits, [2, 5], "burst {seed}");
        }
    }

    #[test]
    fn a_load_poll_that_outlasts_a_removal_leaves_no_entry() {
        let policy = LeastLoadPolicy::new();
        policy.reconcile_in_flight("http://a:8000", 1);
        policy.remove_worker("http://a:8000");
        policy.reconcile_in_flight("http://a:8000", 0);
        assert!(policy.tally.read().unwrap().is_empty());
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
            policy.on_request_complete(workers[77].url());
        }
    }

    #[test]
    fn scores_within_epsilon_of_the_minimum_tie() {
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
        // Fresh policy per draw: selection credits the winner, which breaks the tie for later draws
        // on one instance.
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
        assert!(
            seen[2] < 120,
            "the unreported worker must share, not take, the traffic: {seen:?}"
        );
    }

    #[test]
    fn cold_start_picks_lowest_in_flight() {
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
            .report_facts(&w, &load, true, Instant::now())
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
            use_kv: false,
            decode_unaccounted_tokens: f64::from(DEFAULT_MEAN_PREFILL_TOKENS),
            nominal_throughput: 2000.0,
            fleet_has_loads: true,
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

        policy.select_min_expected_wait(&workers, &[0], &info, "test");
        policy.select_min_expected_wait(&workers, &[0], &info, "test");
        std::thread::sleep(Duration::from_millis(2));
        let sampled_at = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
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

        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));

        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
    }

    #[test]
    fn the_tally_keeps_a_bounded_history_for_a_worker_that_never_reports() {
        let mut dispatch = SincePollDispatch::default();
        let at = Instant::now();
        let later = at + Duration::from_millis(1);
        let kept = SINCE_POLL_DISPATCHES_KEPT as u64;
        for _ in 0..kept {
            dispatch.record(at, 7);
        }
        for _ in 0..100 {
            dispatch.record(later, 7);
        }
        assert_eq!(dispatch.dispatches.len(), SINCE_POLL_DISPATCHES_KEPT);
        assert_eq!(
            (dispatch.tokens, dispatch.requests),
            (7 * (kept + 100), kept + 100)
        );
        assert_eq!(dispatch.credit_after(Some(at)), (7 * 100, 100, true));
        dispatch.release_through(at);
        assert_eq!((dispatch.tokens, dispatch.requests), (7 * 100, 100));

        let mut steady = SincePollDispatch::default();
        let (mut now, mut asked) = (later, Vec::new());
        for charged in [10_000, 18_191, 18_190, 18_190] {
            let mut sampled_at = now;
            for dispatched in 1..=10_000 {
                now += Duration::from_nanos(1);
                steady.record(now, 1);
                if dispatched == 1_000 {
                    sampled_at = now;
                }
            }
            asked.push(steady.credit_after(Some(sampled_at)).2);
            assert_eq!(
                steady.credit_after(Some(sampled_at)),
                (charged, charged, true)
            );
            assert_eq!(steady.credit_after(Some(now)), (0, 0, true));
            steady.release_through(sampled_at);
            assert_eq!((steady.tokens, steady.requests), (charged, charged));
            assert!(!steady.credit_after(Some(sampled_at)).2);
        }
        assert_eq!(asked, [true; 4]);
    }

    #[test]
    fn waiting_queue_cap_zero_disables_veto() {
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
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn queue_depth_without_token_count_still_ranks_workers() {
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
        for _ in 0..20 {
            assert_eq!(
                policy.select_worker(&workers, &SelectWorkerInfo::default()),
                Some(1)
            );
        }
    }

    #[test]
    fn reported_queue_tokens_win_over_the_estimate() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
        let mut a = one_rank_load(500, 0.2, 100.0);
        a.loads[0].num_waiting_reqs = 200;
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), a);
        loads.insert("http://b:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn empty_queue_is_not_penalized() {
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
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = ["http://a:8000", "http://b:8000"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Encode))
            .collect();
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(5000, 0.2, 50.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(5000, 0.2, 500.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn idle_rank_rate_is_not_a_live_throughput() {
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
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new()); // default_throughput = 2000
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(10000, 0.2, 0.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 0.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

    #[test]
    fn missing_snapshot_estimated_in_time_units() {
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
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(0)
        );
    }

    #[test]
    fn kv_barrier_avoids_full_worker() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(
            2.0,
            DEFAULT_MEAN_PREFILL_TOKENS,
            DEFAULT_THROUGHPUT,
        ));
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.98, 100.0));
        loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.0, 100.0));
        feed.publish(&loads);
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }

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

    #[test]
    fn a_usage_that_is_not_a_number_in_first_position_does_not_keep_every_request() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        let mut loads = HashMap::new();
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

    #[test]
    fn a_report_whose_pressure_is_nan_has_no_reading_for_the_expected_wait() {
        let policy = LeastLoadPolicy::new();
        let worker = make_worker("http://a:8000");
        let facts =
            |load: &WorkerLoadResponse| policy.report_facts(&worker, load, true, Instant::now());
        let usage = one_rank_load(0, f64::NAN, 100.0);
        assert!(facts(&usage).is_none(), "the usage");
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
        let mut stated = one_rank_load(0, f64::NAN, 100.0);
        stated.loads[0].active_token_usage = Some(0.2);
        let read = facts(&stated).expect("the pressure is the stated active usage");
        assert_eq!(read.kv_pressure, 0.2, "the usage beside an active usage");

        for value in [f64::NEG_INFINITY, f64::INFINITY, 0.5] {
            let plain = one_rank_load(0, value, 100.0);
            let read = facts(&plain).expect("a pressure that is a number is a reading");
            assert_eq!(read.kv_pressure, value);
        }
        assert!(
            policy
                .report_facts(&worker, &usage, false, Instant::now())
                .is_some(),
            "a NaN pressure under the resident-work score keeps its report"
        );
    }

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

    #[test]
    fn only_a_nan_pressure_under_the_expected_wait_changes_its_answer() {
        let table = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
            .map(|usage| (picks_of_cell(usage, false), picks_of_cell(usage, true)));
        assert_eq!(
            table,
            [
                ([0, 20], [20, 0]),
                ([0, 20], [20, 0]),
                // An empty cache.
                ([20, 0], [20, 0]),
            ],
            "the expected wait, then the resident work; NaN, +inf, -inf"
        );
    }

    #[test]
    fn an_infinite_generation_rate_does_not_empty_its_workers_queue() {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        let mut loads = HashMap::new();
        loads.insert(
            "http://a:8000".to_string(),
            one_rank_load(4000, 0.1, f64::INFINITY),
        );
        loads.insert("http://b:8000".to_string(), one_rank_load(400, 0.1, 100.0));

        let picks = twenty_picks(&policy, &feed, &workers, &loads);

        assert_eq!(picks, [0, 20], "the shorter queue is taken");
    }

    #[test]
    fn a_usage_that_is_not_a_number_beside_a_stated_active_usage_is_scored_by_its_queue() {
        for busy_first in [true, false] {
            let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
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

            let idle_at = usize::from(busy_first);
            assert_eq!(
                picks[idle_at], 20,
                "the busy worker's queue keeps it out, whichever comes first: {picks:?}"
            );
        }
    }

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

        feed.publish(&loads);
        for worker in &workers {
            assert_eq!(policy.load_state_for_test(worker.url()), (true, 0, 0));
        }
    }

    #[test]
    fn a_credited_selection_books_the_work_the_caller_gives() {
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

        policy.remove_worker("http://a:8000");
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
        assert_eq!(policy.load_state_for_test("http://b:8000"), (true, 1024, 1));
    }

    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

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

    fn instant_before_the_next_dispatch() -> Instant {
        let at = Instant::now();
        while Instant::now() <= at {}
        at
    }

    #[test]
    fn the_replayed_fleet_picks_the_recorded_sequence() {
        const WORKERS: usize = 12;
        const PREFILL: usize = 3;
        const DARK: usize = 11;
        const ROUNDS: u64 = 8;
        const PICKS_PER_ROUND: usize = 12;
        const RECORDED: [usize; 96] = [
            11, 10, 10, 10, 11, 8, 10, 2, 8, 10, 9, 8, 1, 4, 4, 1, 11, 4, 1, 4, 8, 11, 5, 8, 5, 5,
            2, 5, 2, 2, 5, 1, 2, 5, 7, 2, 4, 0, 8, 0, 7, 8, 2, 0, 4, 1, 7, 4, 4, 2, 2, 2, 4, 2, 10,
            2, 4, 4, 10, 10, 10, 10, 4, 7, 10, 10, 5, 4, 4, 5, 7, 10, 7, 7, 2, 7, 7, 2, 7, 3, 2, 2,
            5, 2, 0, 0, 8, 0, 8, 8, 1, 9, 8, 1, 0, 0,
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
                    let ended = picks[picks.len() - 4];
                    workers[ended].decrement_load();
                    policy.on_request_complete(workers[ended].url());
                }
            }
        }
        assert_eq!(
            picks, RECORDED,
            "the replay picked {picks:?}; the recorded sequence is the decision"
        );
    }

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

        feed.publish(&loads);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
        assert_eq!(
            policy.held_dispatches_for_test("http://a:8000"),
            3,
            "a read releases nothing"
        );
        assert_eq!(
            policy.select_min_expected_wait(&workers, &[1], &info, "test"),
            Some(1)
        );
        assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 3);
        assert_eq!(policy.held_dispatches_for_test("http://b:8000"), 1);
        assert_eq!(
            policy.select_min_expected_wait(&workers, &[0, 1], &info, "test"),
            Some(0)
        );
        assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 1);
        assert_eq!(policy.held_dispatches_for_test("http://b:8000"), 1);
        assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));
    }

    #[test]
    fn decisions_on_several_threads_all_land_their_credit() {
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
