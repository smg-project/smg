//! The verdict comes from the candidate pool the caller selected over, never the model index: a
//! whole-model predicate misses a saturated PD side, mixed transport, or the wildcard.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use axum::{
    http::{header::RETRY_AFTER, HeaderValue, StatusCode},
    response::Response,
};
use rand::RngExt;
use smg_grand_central::engine::RefusalBlock;
use smg_worker::{
    health::overload::{
        BRANCH_ALL_OVERLOADED_FALLBACK, BRANCH_ALL_OVERLOADED_SHED, BRANCH_ALL_STALLED_FALLBACK,
        BRANCH_OVERLOADED_AT_DISPATCH, BRANCH_PD_ADMISSION_SHED, STAGE_DISPATCH,
        STAGE_PD_ADMISSION, STAGE_SELECTION,
    },
    identity::basic::{BasicWorker, Worker},
    runtime::{PoolRoutingSnapshot, PoolRoutingSummary, RoutingState},
};
use tracing::debug;

use crate::{
    config::policy_document::extend_refusal_headers,
    observability::metrics::Metrics,
    routers::{
        common::{placement, retry::mark_non_retryable},
        error,
    },
};

/// Retry-After seconds on every shed: the load-monitor poll interval, since a veto cannot clear
/// faster.
static SHED_RETRY_AFTER_SECS: AtomicU64 = AtomicU64::new(10);

/// Client-visible, gateway-owned code for a worker-overload-protection shed.
pub(crate) use smg_external_router::error::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE;

/// Sets the Retry-After seconds that shed responses advertise, raised to at least 1.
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
    selection_overloaded(candidates, None, false)
}

#[inline(always)]
pub(crate) fn scan_step() {
    #[cfg(test)]
    tests::note_selection_scan_step();
}

pub(crate) fn selection_overloaded(
    candidates: &[Arc<dyn Worker>],
    summary: Option<&PoolRoutingSummary>,
    saturated_by_policy: bool,
) -> bool {
    debug_assert!(summary.is_none_or(|s| s.len() == candidates.len()));
    if let Some(verdict) = summary
        .and_then(PoolRoutingSummary::try_snapshot)
        .and_then(|snap| snap.selection_overloaded(saturated_by_policy))
    {
        return verdict;
    }
    let mut ready = candidates
        .iter()
        .inspect(|_| scan_step())
        .filter(|w| routable_but_for_veto(w.as_ref()))
        .peekable();
    ready.peek().is_some() && (saturated_by_policy || ready.all(|w| w.is_overloaded()))
}

pub(crate) fn any_available_with(
    candidates: &[Arc<dyn Worker>],
    summary: Option<&PoolRoutingSummary>,
) -> bool {
    debug_assert!(summary.is_none_or(|s| s.len() == candidates.len()));
    summary
        .and_then(PoolRoutingSummary::try_snapshot)
        .and_then(PoolRoutingSnapshot::has_available)
        .unwrap_or_else(|| {
            candidates
                .iter()
                .inspect(|_| scan_step())
                .any(|w| w.is_available())
        })
}

/// `None` when not all-overloaded or shedding is off; the caller then steers through
/// [`fallback_if_all_vetoed`], or with nothing routable its not-found answer stands.
pub fn shed_if_all_overloaded(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> Option<Response> {
    (shedding && all_overloaded(candidates)).then(|| selection_shed(model_id))
}

pub(crate) fn selection_shed(model_id: &str) -> Response {
    selection_shed_with(model_id, None)
}

pub(crate) fn selection_shed_with(model_id: &str, block: Option<&RefusalBlock>) -> Response {
    shed(
        BRANCH_ALL_OVERLOADED_SHED,
        STAGE_SELECTION,
        "none",
        format!("All workers for model '{model_id}' are overloaded"),
        block,
    )
}

/// Whether `candidates` hold a healthy, circuit-closed worker and every such worker is vetoed, by
/// the overload flag or by the liveness tracker (`Worker::stall_reason`).
pub fn all_vetoed(candidates: &[Arc<dyn Worker>]) -> bool {
    let mut ready = candidates
        .iter()
        .map(|w| live_routing_state(w.as_ref()))
        .filter(|state| state.healthy && state.can_execute)
        .peekable();
    ready.peek().is_some() && ready.all(|state| state.overloaded || state.stalled)
}

/// Whether `worker` is kept out of selection by the overload thresholds alone: over them, and
/// otherwise routable (ready, circuit closed, not vetoed by the liveness tracker).
pub fn vetoed_by_overload_alone(worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    state.overloaded && state.eligible_ignoring_overload()
}

#[derive(Debug)]
pub(crate) enum VetoOutcome {
    Steered(Arc<dyn Worker>),
    AllOverloaded,
    AvailableNow(Vec<Arc<dyn Worker>>, bool),
    Unavailable,
}

#[derive(Clone, Copy)]
pub(crate) enum VetoRead {
    Published,
    Live,
}

pub(crate) fn live_routing_state(worker: &dyn Worker) -> RoutingState {
    // Not `as_any`: a wrapper answers for itself, not for the worker in it.
    let object: &dyn std::any::Any = worker;
    if let Some(basic) = object.downcast_ref::<BasicWorker>() {
        return basic.live_routing_state();
    }
    if !(worker.is_healthy() && worker.circuit_breaker_can_execute()) {
        return RoutingState {
            healthy: false,
            can_execute: false,
            load: 0,
            processed: 0,
            overloaded: false,
            stalled: false,
        };
    }
    RoutingState {
        healthy: true,
        can_execute: true,
        load: worker.load(),
        processed: 0,
        overloaded: worker.is_overloaded(),
        stalled: worker.stall_reason().is_some(),
    }
}

pub(crate) fn evaluate_veto_miss(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
    overload_lifted: bool,
    collect_available: bool,
    read: VetoRead,
) -> VetoOutcome {
    let (mut any_routable, mut any_unvetoed, mut all_overloaded) = (false, false, true);
    let mut available = Vec::new();
    let (mut best_overloaded, mut best_stalled) = (LeastLoaded::default(), LeastLoaded::default());
    let mut rng = rand::rng();

    for worker in candidates {
        let state = match read {
            VetoRead::Published => worker.routing_state(),
            VetoRead::Live => live_routing_state(worker.as_ref()),
        };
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

/// Overload-only vetoes are taken first; under `shedding` an overloaded worker is never taken, so
/// callers shed an all-overloaded pool before asking here.
pub fn fallback_if_all_vetoed(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    stage: &'static str,
    shedding: bool,
) -> Option<Arc<dyn Worker>> {
    match evaluate_veto_miss(
        candidates,
        model_id,
        stage,
        shedding,
        false,
        false,
        VetoRead::Published,
    ) {
        VetoOutcome::Steered(worker) => Some(worker),
        VetoOutcome::AllOverloaded | VetoOutcome::AvailableNow(..) | VetoOutcome::Unavailable => {
            None
        }
    }
}

/// Only the chosen worker is known to be overloaded, so refuse its dispatch without claiming the
/// whole pool is full.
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
        None,
    ))
}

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
        None,
    )
}

const PD_REQUEST_WIDER_THAN_DECODE_WINDOW_ERROR_CODE: &str = "pd_request_wider_than_decode_window";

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

/// Marked non-retryable: no backoff window outlives the poll interval a veto needs to clear, nor
/// the admission wait a PD admission shed has already spent.
fn shed(
    branch: &'static str,
    stage: &'static str,
    worker: &str,
    message: String,
    block: Option<&RefusalBlock>,
) -> Response {
    Metrics::record_worker_overload_shed(stage);
    debug!(branch, stage, worker, "Overload shed");
    let reason = message.clone();
    let status = block.map_or(StatusCode::SERVICE_UNAVAILABLE, RefusalBlock::status);
    let mut response =
        error::create_error(status, WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE, message);
    if let Some(block) = block {
        extend_refusal_headers(response.headers_mut(), block);
    }
    placement::attach_refusal_reason(&mut response, reason);
    response.headers_mut().insert(
        RETRY_AFTER,
        HeaderValue::from(SHED_RETRY_AFTER_SECS.load(Ordering::Relaxed)),
    );
    mark_non_retryable(&mut response);
    response
}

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

#[cfg(test)]
pub(crate) use tests::take_selection_overloaded_scan_steps;
