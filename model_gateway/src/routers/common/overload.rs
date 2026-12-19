//! Answers to a candidate pool whose every routable worker is vetoed, by the overload thresholds or
//! by the liveness tracker. By default the request steers to the least-loaded of them
//! ([`fallback_if_all_vetoed`]); under `--worker-overload-shed` an all-overloaded pool is refused
//! with a distinct 503 ([`shed_if_all_overloaded`]) while a liveness veto still steers.
//! `evaluate_veto_miss` decides every outcome.
//!
//! The verdict is taken from the candidate pool the caller selected over, never from the model
//! index: selection narrows by worker type and transport first, and a whole-model predicate would
//! miss a saturated PD side, a mixed-transport model, or the model-less wildcard.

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
    routers::{
        common::{placement, retry::mark_non_retryable},
        error,
    },
};

/// Retry-After seconds on every shed: the load-monitor poll interval, since a veto cannot clear
/// faster.
/// Process-wide because the shed helpers are free functions; a client hint, not a correctness
/// input. Default matches the config default.
static SHED_RETRY_AFTER_SECS: AtomicU64 = AtomicU64::new(10);

/// Client-visible, gateway-owned code for a worker-overload-protection shed. It covers both an
/// all-overloaded pool and the selection-to-dispatch re-check, where another worker may still be
/// eligible.
pub(crate) const WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE: &str =
    "worker_overload_protection_shed";

/// Latch the poll interval the shed responses advertise (at least 1). Called once at startup when
/// the load monitor is built.
pub fn set_shed_retry_after_secs(secs: u64) {
    SHED_RETRY_AFTER_SECS.store(secs.max(1), Ordering::Relaxed);
}

pub(crate) fn routable_but_for_veto(worker: &dyn Worker) -> bool {
    worker.is_healthy() && worker.circuit_breaker_can_execute()
}

/// Whether every otherwise-routable worker in a non-empty pool is overloaded.
///
/// `candidates` is the pool *before* the `is_available()` filter, narrowed by exactly the
/// worker-type / connection-mode filter selection used. Unhealthy or circuit-blocked workers must
/// not suppress the verdict on the ready pool.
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

/// Shed when every worker selection could have used is flagged overloaded and shedding is on
/// (`--worker-overload-shed`, `shedding`).
///
/// `None` when the pool is not all-overloaded, or shedding is off and the caller steers through
/// [`fallback_if_all_vetoed`]; with nothing routable the caller's not-found / unavailable answer
/// stands.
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

/// Whether every otherwise-routable worker in a non-empty pool is vetoed, by the overload flag or
/// by the liveness tracker (`Worker::stall_reason`). `candidates` follows the rule of
/// [`all_overloaded`]: a dead worker without either veto must not prevent fallback to the ready
/// pool.
pub fn all_vetoed(candidates: &[Arc<dyn Worker>]) -> bool {
    let mut ready = candidates
        .iter()
        .filter(|w| routable_but_for_veto(w.as_ref()))
        .peekable();
    ready.peek().is_some() && ready.all(|w| w.is_overloaded() || w.stall_reason().is_some())
}

/// Whether `worker` is kept out of selection by the overload thresholds alone: over them, and
/// otherwise routable (ready, circuit closed, not vetoed by the liveness tracker).
pub fn vetoed_by_overload_alone(worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    state.overloaded && state.eligible_ignoring_overload()
}

/// Verdict on a candidate pool after selection returned no worker.
#[derive(Debug)]
pub(crate) enum VetoOutcome {
    /// Every routable candidate was vetoed; steered to the least-loaded one.
    Steered(Arc<dyn Worker>),
    /// Every routable candidate was overloaded under `--worker-overload-shed`.
    AllOverloaded,
    /// At least one candidate was admitted (`workers`, `any_unvetoed`).
    AvailableNow(Vec<Arc<dyn Worker>>, bool),
    /// No candidate was routable (empty pool, unhealthy, or circuit-open).
    Unavailable,
}

/// Judge a selection miss and pick a steering fallback when every routable
/// worker is vetoed, reading each candidate's [`Worker::routing_state`] once.
pub(crate) fn evaluate_veto_miss(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
    overload_lifted: bool,
    collect_available: bool,
) -> VetoOutcome {
    let (mut any_routable, mut any_unvetoed, mut all_overloaded) = (false, false, true);
    let mut available = Vec::new();
    let (mut best_overloaded, mut best_stalled) = (LeastLoaded::default(), LeastLoaded::default());
    let mut rng = rand::rng();

    for worker in candidates {
        let state = worker.routing_state();
        if !(state.healthy && state.can_execute) {
            continue;
        }
        any_routable = true;
        any_unvetoed |= !state.overloaded && !state.stalled;
        if !state.stalled && (overload_lifted || !state.overloaded) {
            if !collect_available {
                return VetoOutcome::AvailableNow(Vec::new(), any_unvetoed);
            }
            available.push(Arc::clone(worker));
            continue;
        }
        if !available.is_empty() {
            continue;
        }
        all_overloaded &= state.overloaded;
        if !shedding && !state.stalled {
            best_overloaded.consider(worker, state.load, &mut rng);
        }
        if !(shedding && state.overloaded) {
            best_stalled.consider(worker, state.load, &mut rng);
        }
    }

    if !available.is_empty() {
        return VetoOutcome::AvailableNow(available, any_unvetoed);
    }
    if any_routable && shedding && all_overloaded {
        return VetoOutcome::AllOverloaded;
    }
    let (worker, branch) = if let Some((worker, _)) = best_overloaded.0 {
        Metrics::record_worker_overload_fallback(stage);
        (worker, BRANCH_ALL_OVERLOADED_FALLBACK)
    } else if let Some((worker, _)) = best_stalled.0 {
        Metrics::record_worker_liveness_fallback(stage);
        (worker, BRANCH_ALL_STALLED_FALLBACK)
    } else {
        return VetoOutcome::Unavailable;
    };
    debug!(
        branch,
        stage,
        worker = worker.redacted_url(),
        model_id,
        "Veto fallback"
    );
    VetoOutcome::Steered(Arc::clone(worker))
}

#[derive(Default)]
struct LeastLoaded<'a>(Option<(&'a Arc<dyn Worker>, usize)>, u32);

impl<'a> LeastLoaded<'a> {
    fn consider(&mut self, worker: &'a Arc<dyn Worker>, load: usize, rng: &mut impl RngExt) {
        match self.0 {
            Some((_, best)) if load > best => {}
            Some((_, best)) if load == best => {
                // The k-th tied worker replaces the pick with probability 1/k.
                self.1 += 1;
                if rng.random_range(0..=self.1) == 0 {
                    self.0 = Some((worker, load));
                }
            }
            _ => *self = Self(Some((worker, load)), 0),
        }
    }
}

/// The steering answer to a pool whose every worker is vetoed: the least-loaded worker that is
/// routable but for its veto (ready, circuit closed). Refusing would turn a load signal or a
/// suspicion into an outage, and a worker that really is gone fails the request as fast as a
/// refusal would.
///
/// Workers vetoed by overload alone are taken first, so a liveness veto still steers while any
/// other worker can take the request. Under `--worker-overload-shed` (`shedding`) an overloaded
/// worker is never taken: the shed is that flag's answer to overload, and callers shed an
/// all-overloaded pool before asking here. `None` when the pool is not all-vetoed, or when no
/// worker in it is routable (then the caller's unavailable answer stands).
pub fn fallback_if_all_vetoed(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
) -> Option<Arc<dyn Worker>> {
    match evaluate_veto_miss(candidates, model_id, stage, shedding, false, false) {
        VetoOutcome::Steered(worker) => Some(worker),
        VetoOutcome::AllOverloaded | VetoOutcome::AvailableNow(..) | VetoOutcome::Unavailable => {
            None
        }
    }
}

/// With shedding on, check the chosen worker's flag once for a change since selection. Only that
/// worker is known to be overloaded, so refuse its dispatch without claiming the whole pool is
/// full. Otherwise the pick stands. Under Grand Central, local registration drops worker
/// thresholds. Dispatch never evaluates the role's load limits a second time.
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

/// Shed a disaggregated dispatch the selected decode cannot admit: the `rooms` bootstrap rooms it
/// needs do not fit in the engine's running `window`, now or within the admission wait, while a
/// decode the request can pair with could hold them.
///
/// Same client-visible answer as the two overload sheds above (the request was never sent, and the
/// wait already outlived any retry backoff), under its own branch because the *pair* is full rather
/// than a threshold crossed. The counts are in the message because a transient full window and a
/// batched request wider than this pair need different operator responses.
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

/// One decision line, one counter, one response, marked non-retryable: the veto clears at the poll
/// interval, which no backoff window outlives, and a terminal shed keeps the counter per-request
/// rather than per-attempt. Retry-After carries that interval so clients and proxies pace
/// themselves.
fn shed(branch: &'static str, stage: &'static str, worker: &str, message: String) -> Response {
    Metrics::record_worker_overload_shed(stage);
    debug!(branch, stage, worker, "Overload shed");
    let reason = message.clone();
    let mut response =
        error::service_unavailable(WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, message);
    placement::attach_refusal_reason(&mut response, reason);
    response.headers_mut().insert(
        RETRY_AFTER,
        HeaderValue::from(SHED_RETRY_AFTER_SECS.load(Ordering::Relaxed)),
    );
    mark_non_retryable(&mut response);
    response
}

/// The least-loaded of `candidates`; one of them drawn uniformly when several share the lowest
/// load, so an equally loaded pool does not send every fallback to its first worker.
pub(crate) fn least_loaded_uniform<'a, R: RngExt>(
    candidates: impl Iterator<Item = &'a Arc<dyn Worker>>,
    rng: &mut R,
) -> Option<&'a Arc<dyn Worker>> {
    let mut best = LeastLoaded::default();
    for worker in candidates {
        best.consider(worker, worker.load(), rng);
    }
    best.0.map(|(worker, _)| worker)
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/overload/tests.rs"]
mod tests;
