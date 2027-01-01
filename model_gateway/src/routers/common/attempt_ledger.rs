//! A worker is charged at most one breaker failure per request; a worker's own answer (upstream
//! 500, gRPC INTERNAL) is not replayed on the same worker.

use std::sync::{Arc, OnceLock};

use axum::{http::StatusCode, response::Response};
use parking_lot::Mutex;
use smg_worker::identity::basic::{Worker, WorkerType};

use crate::routers::common::{placement::CandidateFilter, retry::mark_non_retryable};

#[derive(Debug, Clone, Copy)]
pub(crate) struct UpstreamAnswer;

pub(crate) fn mark_upstream_answer(response: &mut Response) {
    response.extensions_mut().insert(UpstreamAnswer);
}

pub(crate) fn is_upstream_answer(response: &Response) -> bool {
    response.extensions().get::<UpstreamAnswer>().is_some()
}

/// Marks a disaggregated failure on the prefill side before decode was contacted.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UncontactedDecode;

pub(crate) fn mark_uncontacted_decode(response: &mut Response) {
    response.extensions_mut().insert(UncontactedDecode);
}

pub(crate) fn is_uncontacted_decode(response: &Response) -> bool {
    response.extensions().get::<UncontactedDecode>().is_some()
}

/// The route's 502 for an over-limit worker body bears no [`UpstreamAnswer`] mark and is known by
/// this code.
pub(crate) const WORKER_BODY_TOO_LARGE: &str = "upstream_response_too_large";

#[derive(Debug, Clone)]
pub(crate) struct FailedSide {
    engine: String,
    worker_type: WorkerType,
}

pub(crate) fn mark_failed_side(response: &mut Response, worker: &dyn Worker) {
    response.extensions_mut().insert(FailedSide {
        engine: worker.base_url().to_string(),
        worker_type: *worker.worker_type(),
    });
}

#[derive(Clone, Copy)]
enum Charge {
    Status(u16),
    Failure,
}

#[derive(Clone)]
pub(crate) struct PendingCharge {
    worker: Arc<dyn Worker>,
    charge: Charge,
}

pub(crate) fn mark_pending_charge(
    response: &mut Response,
    worker: &Arc<dyn Worker>,
    status_code: u16,
) {
    response.extensions_mut().insert(PendingCharge {
        worker: Arc::clone(worker),
        charge: Charge::Status(status_code),
    });
}

pub(crate) fn mark_pending_failure(response: &mut Response, worker: &Arc<dyn Worker>) {
    response.extensions_mut().insert(PendingCharge {
        worker: Arc::clone(worker),
        charge: Charge::Failure,
    });
}

pub(crate) fn charge_pending(response: &Response) {
    if let Some(charge) = response.extensions().get::<PendingCharge>() {
        match charge.charge {
            Charge::Status(code) => charge.worker.record_outcome(code),
            Charge::Failure => charge.worker.record_circuit_breaker_outcome(false),
        }
    }
}

pub(crate) fn failed_side_type(response: &Response) -> Option<WorkerType> {
    let side = response.extensions().get::<FailedSide>();
    side.map(|side| side.worker_type)
}

pub(crate) fn is_definitive_failure(response: &Response) -> bool {
    response.status() == StatusCode::INTERNAL_SERVER_ERROR && is_upstream_answer(response)
}

pub(crate) fn closes_retry_window(response: &Response) -> bool {
    failed_side_type(response).is_some() || is_definitive_failure(response)
}

#[derive(Debug, Default)]
pub(crate) struct AttemptLedger {
    inner: Mutex<Ledger>,
    charges: OnceLock<Charges>,
}

/// A task that outlives its attempt holds a clone, so the outcome it meets late is counted by the
/// request's rule.
#[derive(Clone, Debug, Default)]
pub(crate) struct Charges(Arc<Mutex<Vec<String>>>);

impl Charges {
    pub(crate) fn record_failure(&self, worker: &dyn Worker) {
        self.record(worker, Charge::Failure);
    }

    pub(crate) fn record_outcome(&self, worker: &dyn Worker, status_code: u16) {
        self.record(worker, Charge::Status(status_code));
    }

    fn record(&self, worker: &dyn Worker, charge: Charge) {
        if matches!(charge, Charge::Failure)
            || matches!(charge, Charge::Status(code) if worker.is_breaker_failure(code))
        {
            let mut charged = self.0.lock();
            if charged.iter().any(|url| url == worker.url()) {
                return;
            }
            charged.push(worker.url().to_string());
        }
        match charge {
            Charge::Status(code) => worker.record_outcome(code),
            Charge::Failure => worker.record_circuit_breaker_outcome(false),
        }
    }
}

#[derive(Debug, Default)]
struct Ledger {
    /// Keyed by base URL so one DP rank's answer stands for its siblings.
    answered: Vec<String>,
}

impl AttemptLedger {
    pub(crate) fn record_outcome(&self, worker: &dyn Worker, status_code: u16) {
        if worker.is_breaker_failure(status_code) {
            self.charges().record_outcome(worker, status_code);
        } else {
            worker.record_outcome(status_code);
        }
    }

    pub(crate) fn charges(&self) -> &Charges {
        self.charges.get_or_init(Charges::default)
    }

    pub(crate) fn charge_pending(&self, response: &Response) {
        if let Some(charge) = response.extensions().get::<PendingCharge>() {
            match charge.charge {
                Charge::Status(code) => self.record_outcome(charge.worker.as_ref(), code),
                Charge::Failure => self.charges().record_failure(charge.worker.as_ref()),
            }
        }
    }

    pub(crate) fn admits(&self, worker: &dyn Worker) -> bool {
        !self
            .inner
            .lock()
            .answered
            .iter()
            .any(|url| url == worker.base_url())
    }

    /// The check and the selection are two critical sections; this relies on a request's attempts
    /// running one after another.
    pub(crate) fn with_candidate_filter<R>(
        &self,
        select: impl FnOnce(Option<CandidateFilter<'_>>) -> R,
    ) -> R {
        let nobody_answered = self.inner.lock().answered.is_empty();
        if nobody_answered {
            return select(None);
        }
        let admits = |worker: &dyn Worker| self.admits(worker);
        select(Some(&admits))
    }

    pub(crate) fn settle<'a>(
        &self,
        response: &mut Response,
        answered_by: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
        pool: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
    ) {
        if !closes_retry_window(response) {
            return;
        }
        let side = response.extensions().get::<FailedSide>().cloned();
        {
            let mut ledger = self.inner.lock();
            for worker in answered_by {
                let engine = worker.base_url();
                if side.as_ref().is_some_and(|side| side.engine != engine) {
                    continue;
                }
                if !ledger.answered.iter().any(|url| url == engine) {
                    ledger.answered.push(engine.to_string());
                }
            }
        }
        let alternative = pool.into_iter().any(|worker| {
            side.as_ref()
                .is_none_or(|side| *worker.worker_type() == side.worker_type)
                && worker.is_available()
                && self.admits(worker.as_ref())
        });
        if !alternative {
            mark_non_retryable(response);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/attempt_ledger/tests.rs"]
mod tests;
