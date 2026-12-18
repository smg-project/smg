//! Single-read veto miss evaluation for a candidate pool after normal selection
//! finds no worker (`evaluate_veto_miss`).
//!
//! When every routable worker is vetoed by overload thresholds or the liveness
//! tracker, selection steers to the least-loaded of them by default
//! (`VetoOutcome::Steered`); under `--worker-overload-shed`, an
//! all-overloaded pool is refused with a distinct 503 (`VetoOutcome::AllOverloaded`)
//! while a liveness veto still steers. If a veto cleared between selection and
//! miss evaluation, `VetoOutcome::AvailableNow` reports an eligible worker
//! from the same read (or `VetoOutcome::TargetMissed` when a strict target
//! misses the available set). [`fallback_if_all_vetoed`] delegates here;
//! [`shed_if_all_overloaded`] remains for direct callers.
//!
//! The verdict is taken from the candidate pool the caller selected over, never
//! from the model index: selection narrows by worker type and transport first,
//! and a whole-model predicate would miss a saturated PD side, a mixed-transport
//! model, or the model-less wildcard.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use axum::{
    http::{header::RETRY_AFTER, HeaderValue},
    response::Response,
};
use rand::RngExt;
use smg_worker::{
    health::overload::{
        BRANCH_ALL_OVERLOADED_FALLBACK, BRANCH_ALL_OVERLOADED_SHED, BRANCH_ALL_STALLED_FALLBACK,
        BRANCH_OVERLOADED_AT_DISPATCH, BRANCH_PD_ADMISSION_SHED, STAGE_DISPATCH,
        STAGE_PD_ADMISSION, STAGE_SELECTION,
    },
    identity::basic::Worker,
};
use tracing::debug;

use crate::{
    observability::metrics::Metrics,
    routers::{common::retry::mark_non_retryable, error},
};

/// Retry-After seconds advertised on every shed: the load-monitor poll
/// interval, since the veto provably cannot clear faster. Process-wide because
/// the shed helpers are free functions called from every router; the value is
/// a client hint, not a correctness input. Default matches the config default.
static SHED_RETRY_AFTER_SECS: AtomicU64 = AtomicU64::new(10);

/// Client-visible, gateway-owned code for a worker-overload-protection shed.
///
/// This deliberately covers both an all-overloaded candidate pool and the
/// selection-to-dispatch re-check, where another worker may still be eligible.
pub(crate) const WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE: &str =
    "worker_overload_protection_shed";

/// Latch the poll interval the shed responses advertise. Called once at
/// startup when the load monitor is built.
pub fn set_shed_retry_after_secs(secs: u64) {
    SHED_RETRY_AFTER_SECS.store(secs.max(1), Ordering::Relaxed);
}

/// Ready and permitted by the circuit breaker, before overload/liveness vetoes.
pub(crate) fn routable_but_for_veto(worker: &dyn Worker) -> bool {
    worker.is_healthy() && worker.circuit_breaker_can_execute()
}

/// Whether every otherwise-routable worker in a non-empty pool is overloaded.
///
/// `candidates` is the pool *before* the `is_available()` filter, narrowed by
/// exactly the worker-type / connection-mode filter selection used. Unhealthy
/// or circuit-blocked workers must not suppress the verdict on the ready pool.
pub fn all_overloaded(candidates: &[Arc<dyn Worker>]) -> bool {
    selection_overloaded(candidates, false)
}

/// A binding may restrict the pool or replace worker flags with a load limit.
pub(crate) fn selection_overloaded(
    candidates: &[Arc<dyn Worker>],
    saturated_by_policy: bool,
) -> bool {
    let mut ready = candidates
        .iter()
        .filter(|w| routable_but_for_veto(w.as_ref()))
        .peekable();
    ready.peek().is_some() && (saturated_by_policy || ready.all(|w| w.is_overloaded()))
}

/// Shed when every worker selection could have used is flagged overloaded
/// and shedding is on (`--worker-overload-shed`, `shedding`).
///
/// `None` means the pool is not all-overloaded, or shedding is off and the
/// caller steers through [`fallback_if_all_vetoed`] instead; either way
/// the caller's existing not-found / unavailable answer stands when nothing
/// is routable.
pub fn shed_if_all_overloaded(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> Option<Response> {
    (shedding && all_overloaded(candidates)).then(|| selection_shed(model_id))
}

pub(crate) fn selection_shed(model_id: &str) -> Response {
    shed(
        BRANCH_ALL_OVERLOADED_SHED,
        STAGE_SELECTION,
        "none",
        format!("All workers for model '{model_id}' are overloaded"),
    )
}

/// Whether every otherwise-routable worker in a non-empty pool is vetoed, by
/// the overload flag or by the liveness tracker (`Worker::stall_reason`).
///
/// `candidates` is the pool *before* the `is_available()` filter, narrowed by
/// exactly the worker-type / connection-mode filter selection used. A dead
/// worker without either veto must not prevent fallback to the ready pool.
pub fn all_vetoed(candidates: &[Arc<dyn Worker>]) -> bool {
    let mut ready = candidates
        .iter()
        .filter(|w| routable_but_for_veto(w.as_ref()))
        .peekable();
    ready.peek().is_some() && ready.all(|w| w.is_overloaded() || w.stall_reason().is_some())
}

/// Whether `worker` is kept out of selection by the overload thresholds
/// alone: over them, and otherwise routable (ready, circuit closed, not
/// vetoed by the liveness tracker).
pub fn vetoed_by_overload_alone(worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    state.overloaded && state.eligible_ignoring_overload()
}

/// Verdict on a candidate pool after normal selection returned no worker,
/// decided from one [`Worker::routing_state`] read per candidate.
#[derive(Debug)]
pub(crate) enum VetoOutcome {
    Steered(Arc<dyn Worker>),
    AllOverloaded,
    AvailableNow(Arc<dyn Worker>),
    /// At least one candidate was available, so the pool is not all-vetoed,
    /// but the caller's strict target did not match any available candidate.
    TargetMissed,
    Unavailable,
}

/// How [`evaluate_veto_miss_with`] picks among routable, unvetoed candidates
/// when at least one comes free between selection and veto evaluation.
#[derive(Clone, Copy)]
pub(crate) enum AvailablePick<'a> {
    /// Return the first available candidate immediately.
    First,
    /// Return the least-loaded available candidate (uniform tie-break).
    LeastLoaded,
    /// Return the `idx`-th available candidate, or [`VetoOutcome::TargetMissed`]
    /// when at least one candidate is available and `idx` is `None` or out of bounds.
    Target(Option<usize>),
    /// Prefer the first available candidate satisfying `predicate`, falling back
    /// to the first available candidate otherwise.
    Prefer(&'a dyn Fn(&dyn Worker) -> bool),
}

/// Judge a selection miss and pick a steering fallback when every routable
/// worker is vetoed, reading each candidate's [`Worker::routing_state`] once.
pub(crate) fn evaluate_veto_miss(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
) -> VetoOutcome {
    evaluate_veto_miss_with(candidates, model_id, stage, shedding, AvailablePick::First)
}

/// [`evaluate_veto_miss`] with caller-controlled selection when one or more
/// candidates came free between selection and miss evaluation.
pub(crate) fn evaluate_veto_miss_with(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
    pick: AvailablePick<'_>,
) -> VetoOutcome {
    let mut any_routable = false;
    let mut all_overloaded = true;
    let mut available_seen = 0usize;
    let mut fallback_available: Option<&Arc<dyn Worker>> = None;
    let mut best_available: Option<(&Arc<dyn Worker>, usize)> = None;
    let mut tied_available = 0u32;
    let mut best_overloaded: Option<(&Arc<dyn Worker>, usize)> = None;
    let mut tied_overloaded = 0u32;
    let mut best_stalled: Option<(&Arc<dyn Worker>, usize)> = None;
    let mut tied_stalled = 0u32;
    let mut rng = rand::rng();

    for worker in candidates {
        let state = worker.routing_state();
        if !(state.healthy && state.can_execute) {
            continue;
        }
        any_routable = true;
        if !state.overloaded && !state.stalled {
            match pick {
                AvailablePick::First => return VetoOutcome::AvailableNow(Arc::clone(worker)),
                AvailablePick::LeastLoaded => update_least_loaded(
                    &mut best_available,
                    &mut tied_available,
                    worker,
                    state.load,
                    &mut rng,
                ),
                AvailablePick::Target(Some(target)) => {
                    if available_seen == target {
                        return VetoOutcome::AvailableNow(Arc::clone(worker));
                    }
                    available_seen += 1;
                }
                AvailablePick::Target(None) => return VetoOutcome::TargetMissed,
                AvailablePick::Prefer(predicate) => {
                    if predicate(worker.as_ref()) {
                        return VetoOutcome::AvailableNow(Arc::clone(worker));
                    }
                    fallback_available.get_or_insert(worker);
                }
            }
            continue;
        }
        if available_seen > 0 || fallback_available.is_some() || best_available.is_some() {
            continue;
        }
        if !state.overloaded {
            all_overloaded = false;
        }
        if !shedding && !state.stalled {
            update_least_loaded(
                &mut best_overloaded,
                &mut tied_overloaded,
                worker,
                state.load,
                &mut rng,
            );
        }
        if !(shedding && state.overloaded) {
            update_least_loaded(
                &mut best_stalled,
                &mut tied_stalled,
                worker,
                state.load,
                &mut rng,
            );
        }
    }

    if let Some((worker, _)) = best_available {
        return VetoOutcome::AvailableNow(Arc::clone(worker));
    }
    if let Some(worker) = fallback_available {
        return VetoOutcome::AvailableNow(Arc::clone(worker));
    }
    if available_seen > 0 {
        return VetoOutcome::TargetMissed;
    }
    if !any_routable {
        return VetoOutcome::Unavailable;
    }
    if shedding && all_overloaded {
        return VetoOutcome::AllOverloaded;
    }
    let (worker, branch) = match best_overloaded {
        Some((worker, _)) => (worker, BRANCH_ALL_OVERLOADED_FALLBACK),
        None => {
            let Some((worker, _)) = best_stalled else {
                return VetoOutcome::Unavailable;
            };
            (worker, BRANCH_ALL_STALLED_FALLBACK)
        }
    };
    if branch == BRANCH_ALL_OVERLOADED_FALLBACK {
        Metrics::record_worker_overload_fallback(stage);
    } else {
        Metrics::record_worker_liveness_fallback(stage);
    }
    debug!(
        branch,
        stage,
        worker = worker.redacted_url(),
        model_id,
        "Veto fallback"
    );
    VetoOutcome::Steered(Arc::clone(worker))
}

fn update_least_loaded<'a, R: RngExt>(
    best: &mut Option<(&'a Arc<dyn Worker>, usize)>,
    tied: &mut u32,
    worker: &'a Arc<dyn Worker>,
    load: usize,
    rng: &mut R,
) {
    match *best {
        Some((_, best_load)) if load > best_load => {}
        Some((_, best_load)) if load == best_load => {
            // The k-th tied worker replaces the pick with probability 1/k.
            *tied += 1;
            if rng.random_range(0..=*tied) == 0 {
                *best = Some((worker, load));
            }
        }
        _ => {
            *best = Some((worker, load));
            *tied = 0;
        }
    }
}

/// The steering answer to a pool whose every worker is vetoed: the
/// least-loaded worker that is routable but for its veto (ready, circuit
/// closed). A fleet that is uniformly over the thresholds, or whose last
/// worker the liveness tracker doubts, is still a fleet; refusing the request
/// would turn a load signal or a suspicion into an outage, and a worker that
/// really is gone fails the request as fast as a refusal would.
///
/// Workers vetoed by overload alone are taken first, so a liveness veto still
/// steers while any other worker can take the request. Under
/// `--worker-overload-shed` (`shedding`) an overloaded worker is never taken:
/// the shed is that flag's answer to overload, and the callers shed an
/// all-overloaded pool before asking here. `None` when the pool is not
/// all-vetoed, or when no worker in it is routable at all (then the caller's
/// unavailable answer stands).
pub fn fallback_if_all_vetoed(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
) -> Option<Arc<dyn Worker>> {
    match evaluate_veto_miss(candidates, model_id, stage, shedding) {
        VetoOutcome::Steered(worker) => Some(worker),
        VetoOutcome::AllOverloaded
        | VetoOutcome::AvailableNow(_)
        | VetoOutcome::TargetMissed
        | VetoOutcome::Unavailable => None,
    }
}

/// With shedding on, check the chosen worker's flag once for a change since
/// selection. Only that worker is known to be overloaded, so refuse its
/// dispatch without claiming the whole pool is full. Otherwise the pick stands.
/// Under Grand Central local registration drops worker thresholds. Dispatch
/// never evaluates the role's load limits a second time.
pub fn shed_if_worker_overloaded(
    worker: &dyn Worker,
    model_id: &str,
    shedding: bool,
) -> Option<Response> {
    if !shedding || !worker.is_overloaded() {
        return None;
    }
    let url = worker.redacted_url();
    Some(shed(
        BRANCH_OVERLOADED_AT_DISPATCH,
        STAGE_DISPATCH,
        url,
        format!("Worker '{url}' for model '{model_id}' became overloaded before dispatch"),
    ))
}

/// Shed a disaggregated dispatch the selected decode cannot admit: the `rooms`
/// bootstrap rooms it needs do not fit in the engine's running `window`, now
/// or within the admission wait, while a decode the request can pair with
/// could hold them.
///
/// Same client-visible answer as the two vetoes above — the request was never
/// sent, and the wait already outlived any backoff a retry would add — under
/// its own decision branch, because here the *pair* is full rather than a
/// threshold being crossed. The counts are in the message because the two
/// causes need different operator responses: a transient full window versus a
/// batched request wider than this pair.
pub(crate) fn shed_pd_admission(
    worker: &str,
    model_id: &str,
    window: usize,
    rooms: usize,
) -> Response {
    Metrics::record_pd_admission_shed();
    shed(
        BRANCH_PD_ADMISSION_SHED,
        STAGE_PD_ADMISSION,
        worker,
        format!(
            "Decode worker '{worker}' for model '{model_id}' could not admit {rooms} \
             request(s) within its running window of {window}"
        ),
    )
}

const PD_REQUEST_WIDER_THAN_DECODE_WINDOW_ERROR_CODE: &str = "pd_request_wider_than_decode_window";

/// Refuse a plan that no decode the request can pair with could ever hold:
/// `widest` is the widest of their windows and `rooms` what the plan needs on
/// that decode.
pub(crate) fn refuse_wider_than_decode_window(
    model_id: &str,
    widest: usize,
    rooms: usize,
) -> Response {
    error::bad_request(
        PD_REQUEST_WIDER_THAN_DECODE_WINDOW_ERROR_CODE,
        format!(
            "This request to model '{model_id}' needs {rooms} concurrent requests \
             on the widest decode that can serve it, which holds at most {widest} concurrent requests. \
             Split it into smaller requests."
        ),
    )
}

/// One decision line, one counter, one response — marked non-retryable: the
/// veto clears at the poll interval, which no backoff window outlives, and a
/// terminal shed is what keeps the counter per-request rather than per-attempt.
/// Retry-After carries that interval so clients and proxies pace themselves;
/// internal retries stay off regardless.
fn shed(branch: &'static str, stage: &'static str, worker: &str, message: String) -> Response {
    Metrics::record_worker_overload_shed(stage);
    debug!(branch, stage, worker, "Overload shed");
    let mut response =
        error::service_unavailable(WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, message);
    response.headers_mut().insert(
        RETRY_AFTER,
        HeaderValue::from(SHED_RETRY_AFTER_SECS.load(Ordering::Relaxed)),
    );
    mark_non_retryable(&mut response);
    response
}

/// The least-loaded of `candidates`; one of them drawn uniformly when
/// several share the lowest load, so a fleet whose workers are all equally
/// loaded does not send every fallback to the first of them.
pub(crate) fn least_loaded_uniform<'a, R: RngExt>(
    candidates: impl Iterator<Item = &'a Arc<dyn Worker>>,
    rng: &mut R,
) -> Option<&'a Arc<dyn Worker>> {
    let mut best: Option<(&'a Arc<dyn Worker>, usize)> = None;
    let mut tied = 0u32;
    for worker in candidates {
        update_least_loaded(&mut best, &mut tied, worker, worker.load(), rng);
    }
    best.map(|(worker, _)| worker)
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/overload/tests.rs"]
mod tests;
