//! Tracks new sends and unfinished HTTP requests for one worker registration.

use std::sync::Arc;

use parking_lot::Mutex;
use uuid::Uuid;

mod column;

pub(in crate::registry) use column::HttpDispatchColumn;
pub(super) use column::HttpDispatchSlots;

use super::Dispatch;
use crate::{
    identity::basic::Worker,
    labels::DISCOVERY_PROVIDER_LABEL,
    registry::{Generation, RoutingPool, WorkerId, WorkerOrigin, WorkerRegistry},
    worker::WorkerStatus,
};

impl<G: Generation> WorkerRegistry<G> {
    /// Identifies the registry that issued the HTTP dispatch gate's registration revision.
    pub fn http_dispatch_instance_id(&self) -> Uuid {
        self.registration_instance_id
    }

    /// Whether a strict removal has permanently fenced this live registration.
    /// This early admin check is repeated by the metadata writer under the ID lock.
    pub fn http_registration_fenced(&self, id: &WorkerId) -> bool {
        let lock = self.mutation_lock_for(id);
        let _guard = lock.lock();
        self.registration(id)
            .is_some_and(|row| row.dispatch.http_fenced())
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
        let (worker, gate) = self.drainable_http_registration(id).map_err(|error| {
            if error == HttpDrainObservationError::NotFound
                && self.url_to_id.iter().any(|entry| entry.value() == id)
            {
                HttpDrainObservationError::Unsupported
            } else {
                error
            }
        })?;
        Ok(HttpDrainObservation {
            target: HttpDrainTarget {
                worker_id: id.clone(),
                registration_revision: gate.registration_revision(),
                registry_instance_id: self.http_dispatch_instance_id(),
            },
            url: worker.url().to_string(),
            gate,
        })
    }

    /// Caller holds the ID's mutation lock. Tracked dispatch alone does not imply local ownership.
    fn drainable_http_registration(
        &self,
        id: &WorkerId,
    ) -> Result<HttpRegistration, HttpDrainObservationError> {
        let row = self
            .registration(id)
            .ok_or(HttpDrainObservationError::NotFound)?;
        let Dispatch::Http(gate) = row.dispatch else {
            return Err(HttpDrainObservationError::Unsupported);
        };
        let worker = row.worker;
        if self.origin_of(id) != Some(WorkerOrigin::Local)
            || worker.is_dp_aware()
            || worker.is_realtime_capable()
            || worker
                .metadata()
                .spec
                .labels
                .contains_key(DISCOVERY_PROVIDER_LABEL)
        {
            return Err(HttpDrainObservationError::Unsupported);
        }
        Ok((worker, gate))
    }

    #[cfg(feature = "workflow")]
    fn matching_http_registration_locked(
        &self,
        target: &HttpDrainTarget,
    ) -> Option<HttpRegistration> {
        if target.registry_instance_id != self.http_dispatch_instance_id() {
            return None;
        }
        let row = self.drainable_http_registration(&target.worker_id).ok()?;
        (row.1.registration_revision() == target.registration_revision).then_some(row)
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn current_http_registration(
        &self,
        target: &HttpDrainTarget,
    ) -> Option<Arc<dyn Worker>> {
        let lock = self.mutation_lock_for(&target.worker_id);
        let _guard = lock.lock();
        self.matching_http_registration_locked(target)
            .map(|(worker, _)| worker)
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn fence_http_registration(
        &self,
        target: &HttpDrainTarget,
    ) -> Option<(Arc<dyn Worker>, WorkerStatus)> {
        self.transition_under_lock(&target.worker_id, None, |_| {
            let Some((worker, gate)) = self.matching_http_registration_locked(target) else {
                return (None, None);
            };
            let previous = worker.status();
            // Upgrade an ordinary pause even when the status write would be a no-op.
            gate.fence();
            (Some((worker, previous)), Some(WorkerStatus::Draining))
        })?
        .0
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn remove_http_registration(
        &self,
        target: &HttpDrainTarget,
    ) -> Option<Arc<dyn Worker>> {
        self.remove_if(&target.worker_id, |_| {
            self.matching_http_registration_locked(target).is_some()
        })
    }
}

type HttpRegistration = (Arc<dyn Worker>, Arc<HttpDispatchGate>);

/// The admission rule for one position in a published regular HTTP pool.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum HttpDispatch {
    /// Each send must reserve on the gate issued to this registration.
    Tracked(Arc<HttpDispatchGate>),
    /// An external provider in the regular HTTP pool is not tracked.
    Exempt,
}

/// A missing binding does not authorize a send.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("missing HTTP dispatch binding")]
pub struct MissingHttpDispatch;

/// A registration revision is unique only within the registry that issued it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HttpDrainTarget {
    worker_id: WorkerId,
    registration_revision: u64,
    registry_instance_id: Uuid,
}

impl HttpDrainTarget {
    /// The registry row named by the request.
    pub fn worker_id(&self) -> &WorkerId {
        &self.worker_id
    }

    /// The gate's immutable registration revision, not the mutable worker revision.
    pub fn registration_revision(&self) -> u64 {
        self.registration_revision
    }

    /// The instance that issued this revision.
    pub fn registry_instance_id(&self) -> Uuid {
        self.registry_instance_id
    }
}

/// The URL schedules the job; only the target authorizes removal.
pub struct HttpDrainObservation {
    target: HttpDrainTarget,
    url: String,
    gate: Arc<HttpDispatchGate>,
}

impl HttpDrainObservation {
    /// The exact registration to validate at each removal step.
    pub fn target(&self) -> &HttpDrainTarget {
        &self.target
    }

    /// The scheduling key observed with this registration. May contain credentials.
    pub fn url(&self) -> &str {
        &self.url
    }

    /// The gate to observe even if the registry later replaces the worker.
    pub fn gate(&self) -> &Arc<HttpDispatchGate> {
        &self.gate
    }

    /// Move the target and queue key to the removal job and the gate to its receipt.
    pub fn into_parts(self) -> (HttpDrainTarget, String, Arc<HttpDispatchGate>) {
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

/// Evidence about gateway handoffs and unfinished owners for one HTTP registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HttpDrainState {
    /// Admission is open or temporarily paused, or a send hasn't finished its first poll.
    Pending,
    /// No new sends can start, but at least one request is still in progress.
    Stopped,
    /// No new sends can start. All sends, uploads and response bodies have ended.
    Drained,
    /// The worker was replaced before a permanent fence. The gateway can't confirm completion.
    Superseded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdmissionState {
    /// The router can reserve a send to this registration.
    Open,
    /// An ordinary drain blocks new sends until the same registration recovers.
    Paused,
    /// Only sends reserved before the permanent fence may proceed.
    Fenced,
    /// A replacement closed this gate before the drain could.
    Superseded,
}

/// Stores the admission state and in-flight counts used to determine a worker's drain status.
#[derive(Debug)]
struct DispatchState {
    admission: AdmissionState,
    pre_handoff: usize,
    active: usize,
}

#[expect(
    clippy::expect_used,
    reason = "overflow or an unpaired release invalidates drain evidence"
)]
impl DispatchState {
    fn add_owner(&mut self) {
        self.active = self.active.checked_add(1).expect("HTTP owner overflow");
    }

    fn release_owner(&mut self) {
        self.active = self.active.checked_sub(1).expect("HTTP owner underflow");
        debug_assert!(self.pre_handoff <= self.active);
    }

    fn reserve(&mut self) -> bool {
        if self.admission != AdmissionState::Open {
            return false;
        }
        self.add_owner();
        self.pre_handoff = self
            .pre_handoff
            .checked_add(1)
            .expect("HTTP handoff overflow");
        true
    }

    fn finish_handoff(&mut self) {
        self.pre_handoff = self
            .pre_handoff
            .checked_sub(1)
            .expect("HTTP handoff underflow");
    }

    fn drain_state(&self) -> HttpDrainState {
        match self.admission {
            AdmissionState::Open | AdmissionState::Paused => HttpDrainState::Pending,
            AdmissionState::Superseded => HttpDrainState::Superseded,
            AdmissionState::Fenced => match (self.pre_handoff, self.active) {
                (0, 0) => HttpDrainState::Drained,
                (0, _) => HttpDrainState::Stopped,
                _ => HttpDrainState::Pending,
            },
        }
    }
}

/// Admits and counts each HTTP send in one operation so a drain cannot miss an accepted request.
#[derive(Debug)]
pub struct HttpDispatchGate {
    registration_revision: u64,
    inner: Mutex<DispatchState>,
}

impl HttpDispatchGate {
    #[cfg(test)]
    pub(super) fn new(registration_revision: u64) -> Arc<Self> {
        Self::with_admission(registration_revision, AdmissionState::Open)
    }

    fn with_admission(registration_revision: u64, admission: AdmissionState) -> Arc<Self> {
        Arc::new(Self {
            registration_revision,
            inner: Mutex::new(DispatchState {
                admission,
                pre_handoff: 0,
                active: 0,
            }),
        })
    }

    /// Creates a gate only for non-external workers in the regular HTTP pool.
    pub(super) fn for_regular_worker(
        worker: &dyn Worker,
        next_revision: impl FnOnce() -> u64,
    ) -> Option<Arc<Self>> {
        if !RoutingPool::HttpRegular.matches(worker) || RoutingPool::External.matches(worker) {
            return None;
        }
        let admission = if worker.status() == WorkerStatus::Draining {
            AdmissionState::Paused
        } else {
            AdmissionState::Open
        };
        Some(Self::with_admission(next_revision(), admission))
    }

    /// Identifies this registration within its issuing registry, independently of the
    /// worker's mutable runtime revision.
    pub fn registration_revision(&self) -> u64 {
        self.registration_revision
    }

    /// Reserve at logical dispatch. Preparation remains pending until the first transport
    /// poll returns or the handoff is abandoned. Each retry needs its own reservation.
    pub fn try_reserve(self: Arc<Self>) -> Option<HttpDispatchHandoff> {
        if !self.inner.lock().reserve() {
            return None;
        }
        Some(HttpDispatchHandoff { gate: Some(self) })
    }

    /// Registry lifecycle writes hold the worker ID's mutation lock, including across
    /// `resume_after`'s status write. Snapshot readers only reserve and observe the gate.
    pub(super) fn pause(&self) {
        self.set_admission(AdmissionState::Paused);
    }

    /// Keep the worker ID's mutation lock, but release the gate lock before publishing
    /// status. Admission stays paused until the write completes.
    pub(super) fn resume_after(&self, publish: impl FnOnce()) -> bool {
        let admission = self.inner.lock().admission;
        if matches!(
            admission,
            AdmissionState::Fenced | AdmissionState::Superseded
        ) {
            return false;
        }
        publish();
        if admission == AdmissionState::Paused {
            self.set_admission(AdmissionState::Open);
        }
        true
    }

    // A fenced gate with an outstanding first poll still reports Pending.
    pub(super) fn is_fenced(&self) -> bool {
        self.inner.lock().admission == AdmissionState::Fenced
    }

    /// Permanently stop new reservations under the worker ID's mutation lock.
    pub(super) fn fence(&self) {
        self.set_admission(AdmissionState::Fenced);
    }

    /// Retire this registration under the worker ID's mutation lock on replacement.
    /// An existing permanent fence stays in effect as outstanding requests finish.
    pub(super) fn supersede(&self) {
        self.set_admission(AdmissionState::Superseded);
    }

    fn set_admission(&self, admission: AdmissionState) {
        let mut state = self.inner.lock();
        if matches!(
            state.admission,
            AdmissionState::Open | AdmissionState::Paused
        ) {
            state.admission = admission;
        }
    }

    /// Sample admission and both owner counts together, independently of registry membership.
    pub fn state(&self) -> HttpDrainState {
        self.inner.lock().drain_state()
    }
}

/// Reserves one send. Drop it to cancel, or call `first_polled` to keep tracking the request.
#[derive(Debug)]
#[must_use = "dropping the handoff abandons this send"]
pub struct HttpDispatchHandoff {
    gate: Option<Arc<HttpDispatchGate>>,
}

#[expect(
    clippy::expect_used,
    reason = "only first_polled takes the gate and it consumes the handoff"
)]
impl HttpDispatchHandoff {
    /// Keep this attempt active until the transport releases the upload, even after a reply.
    pub fn fork_upload(&self) -> HttpDispatchPermit {
        HttpDispatchPermit::fork_from(self.gate.as_ref().expect("live HTTP handoff"))
    }

    /// Call as soon as the send future's first poll returns, even if it returns `Poll::Pending`.
    pub fn first_polled(mut self) -> HttpDispatchPermit {
        let gate = self.gate.take().expect("live HTTP handoff");
        gate.inner.lock().finish_handoff();
        HttpDispatchPermit { gate }
    }
}

impl Drop for HttpDispatchHandoff {
    fn drop(&mut self) {
        if let Some(gate) = &self.gate {
            let mut state = gate.inner.lock();
            state.finish_handoff();
            state.release_owner();
        }
    }
}

/// A send, upload or response body holds this permit until it ends. A fork cannot start a retry.
#[derive(Debug)]
#[must_use = "keep this permit until its transport or body ends"]
pub struct HttpDispatchPermit {
    gate: Arc<HttpDispatchGate>,
}

impl HttpDispatchPermit {
    /// Track another independent owner of this attempt, not a new send.
    pub fn fork(&self) -> Self {
        Self::fork_from(&self.gate)
    }

    fn fork_from(gate: &Arc<HttpDispatchGate>) -> Self {
        gate.inner.lock().add_owner();
        Self {
            gate: Arc::clone(gate),
        }
    }
}

impl Drop for HttpDispatchPermit {
    fn drop(&mut self) {
        self.gate.inner.lock().release_owner();
    }
}

#[cfg(test)]
mod tests;
