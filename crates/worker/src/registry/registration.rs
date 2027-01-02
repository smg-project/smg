use std::sync::Arc;

use uuid::Uuid;

#[cfg(any(feature = "workflow", test, feature = "test-util"))]
use super::WorkerStatus;
use super::{
    dispatch::{http::HttpDispatch, DispatchGate},
    Generation, RegistrationTarget, Worker, WorkerId, WorkerOrigin, WorkerRegistry,
};
use crate::labels::DISCOVERY_PROVIDER_LABEL;

/// The URL schedules the job; only the target authorizes removal.
pub struct HttpDrainObservation {
    target: RegistrationTarget,
    url: String,
    gate: Arc<DispatchGate>,
    drain_settle_secs: u64,
}

impl HttpDrainObservation {
    /// The exact registration to validate at each removal step.
    pub fn target(&self) -> &RegistrationTarget {
        &self.target
    }

    /// The scheduling key observed with this registration. May contain credentials.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The gate to observe even if the registry later replaces the worker.
    pub fn gate(&self) -> &Arc<DispatchGate> {
        &self.gate
    }

    /// Settle time configured on the observed registration, independent of readiness.
    pub fn drain_settle_secs(&self) -> u64 {
        self.drain_settle_secs
    }

    /// Move the target and queue key to the removal job and the gate to its receipt.
    pub fn into_parts(self) -> (RegistrationTarget, String, Arc<DispatchGate>) {
        (self.target, self.url, self.gate)
    }
}

/// Why a registry could not issue a strict HTTP removal target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum HttpDrainObservationError {
    /// Neither a live registration nor a reservation has this ID.
    #[error("worker not found")]
    NotFound,
    /// The ID is reserved or the registration is outside the strict drain contract.
    #[error("worker does not support HTTP drain reporting")]
    Unsupported,
}

impl<G: Generation> WorkerRegistry<G> {
    /// Recheck eligibility at each write: a tracked worker need not be locally managed.
    fn removal_gate(&self, id: &WorkerId, worker: &Arc<dyn Worker>) -> Option<Arc<DispatchGate>> {
        if self.origin_of(id) != Some(WorkerOrigin::Local)
            || worker.is_dp_aware()
            || worker.is_realtime_capable()
            || worker
                .metadata()
                .spec
                .labels
                .contains_key(DISCOVERY_PROVIDER_LABEL)
        {
            return None;
        }
        self.dispatch_for(worker)
    }

    // Callers that mutate hold the ID lock. Release the fleet lock before
    // touching the gate or invoking any callback.
    pub(super) fn dispatch_for(&self, worker: &Arc<dyn Worker>) -> Option<Arc<DispatchGate>> {
        self.empty_generation.routing_snapshot()?;
        self.global_routing_update
            .lock()
            .gates
            .get(&super::snapshot::worker_address(worker))
            .cloned()
    }

    /// Identifies the registry that issued the HTTP dispatch gate's registration revision.
    pub fn http_dispatch_instance_id(&self) -> Uuid {
        self.registration_instance_id
    }

    /// Whether the selected worker handle and its dispatch binding are still current.
    /// Tracked workers keep their gate across in-place refreshes but get a new one
    /// when the same handle is removed and re-registered. Exempt workers match by
    /// handle alone.
    pub fn is_current_http_dispatch(
        &self,
        worker: &Arc<dyn Worker>,
        binding: &HttpDispatch,
    ) -> bool {
        self.is_current_handle(worker) && binding.matches(self.dispatch_for(worker).as_ref())
    }

    /// Like [`Self::with_current_worker`], but require the selected binding too.
    /// The same mutation lock covers the identity check and the conditional write.
    pub fn with_current_http_dispatch<R>(
        &self,
        worker: &Arc<dyn Worker>,
        binding: &HttpDispatch,
        f: impl FnOnce() -> R,
    ) -> Option<R> {
        self.with_current_worker(worker, || {
            binding.matches(self.dispatch_for(worker).as_ref()).then(f)
        })
        .flatten()
    }

    /// Whether a strict removal has permanently fenced this live registration.
    /// This early admin check is repeated by the metadata writer under the ID lock.
    pub fn http_registration_fenced(&self, id: &WorkerId) -> bool {
        let lock = self.mutation_lock_for(id);
        let _guard = lock.lock();
        self.get(id)
            .and_then(|worker| self.dispatch_for(&worker))
            .is_some_and(|gate| !gate.is_accepting())
    }

    /// Capture the gate and queue key together, without closing admission.
    pub fn observe_http_drain(
        &self,
        id: &WorkerId,
    ) -> Result<HttpDrainObservation, HttpDrainObservationError> {
        let lock = self.mutation_lock_for(id);
        let _guard = lock.lock();
        // Removal holds this lock from detaching the row through unbinding its URL.
        // A remaining binding without a row is a reservation, not a drain target.
        let Some(worker) = self.get(id) else {
            return Err(if self.url_to_id.iter().any(|entry| entry.value() == id) {
                HttpDrainObservationError::Unsupported
            } else {
                HttpDrainObservationError::NotFound
            });
        };
        let gate = self
            .removal_gate(id, &worker)
            .ok_or(HttpDrainObservationError::Unsupported)?;
        Ok(HttpDrainObservation {
            target: RegistrationTarget {
                worker_id: id.clone(),
                registration_revision: gate.registration_revision(),
                registry_instance_id: self.http_dispatch_instance_id(),
            },
            url: worker.url().to_string(),
            drain_settle_secs: worker.metadata().health_config.drain_settle_secs,
            gate,
        })
    }
}

#[cfg(any(feature = "workflow", test, feature = "test-util"))]
impl<G: Generation> WorkerRegistry<G> {
    /// Caller holds the ID's mutation lock through the conditional write.
    fn matching_registration_locked(
        &self,
        target: &RegistrationTarget,
        worker: &Arc<dyn Worker>,
    ) -> Option<Arc<DispatchGate>> {
        if target.registry_instance_id != self.registration_instance_id {
            return None;
        }
        let gate = self.removal_gate(&target.worker_id, worker)?;
        (gate.registration_revision() == target.registration_revision).then_some(gate)
    }

    #[cfg(any(feature = "workflow", test))]
    pub(crate) fn current_registration(
        &self,
        target: &RegistrationTarget,
    ) -> Option<Arc<dyn Worker>> {
        let lock = self.mutation_lock_for(&target.worker_id);
        let _guard = lock.lock();
        let worker = self.get(&target.worker_id)?;
        self.matching_registration_locked(target, &worker)?;
        Some(worker)
    }

    pub(crate) fn fence_registration(
        &self,
        target: &RegistrationTarget,
    ) -> Option<(Arc<dyn Worker>, WorkerStatus)> {
        self.transition_under_lock(&target.worker_id, None, |worker| {
            let Some(gate) = self.matching_registration_locked(target, worker) else {
                return (None, None);
            };
            // Even an already Draining worker needs the fence.
            gate.fence();
            (
                Some((Arc::clone(worker), worker.status())),
                Some(WorkerStatus::Draining),
            )
        })?
        .0
    }

    #[cfg(any(feature = "workflow", test))]
    pub(crate) fn remove_registration(
        &self,
        target: &RegistrationTarget,
    ) -> Option<Arc<dyn Worker>> {
        self.remove_if(&target.worker_id, |worker| {
            self.matching_registration_locked(target, worker).is_some()
        })
    }
}

/// Fence the live registration without detaching it. Fixtures for tracked
/// workers outside the reporting contract can still exercise transport refusal.
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "a fixture must name a live tracked registration"
)]
pub fn fence_http<G: Generation>(registry: &WorkerRegistry<G>, url: &str) {
    let id = registry.get_id_by_url(url).expect("registered worker");
    if let Ok(observed) = registry.observe_http_drain(&id) {
        registry
            .fence_registration(observed.target())
            .expect("current registration");
    } else {
        registry
            .transition_under_lock(&id, None, |worker| {
                registry
                    .dispatch_for(worker)
                    .expect("tracked worker")
                    .fence();
                ((), Some(WorkerStatus::Draining))
            })
            .expect("current worker");
    }
}
