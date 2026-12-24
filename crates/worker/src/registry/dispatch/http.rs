//! Tracks new sends and unfinished HTTP requests for one worker registration.

use std::sync::Arc;

use parking_lot::Mutex;
use uuid::Uuid;

mod column;

pub(in crate::registry) use column::HttpDispatchColumn;
pub(super) use column::HttpDispatchSlots;

use crate::{
    identity::basic::Worker,
    registry::{Generation, RoutingPool, WorkerRegistry},
    worker::WorkerStatus,
};

impl<G: Generation> WorkerRegistry<G> {
    /// Identifies the registry that issued the HTTP dispatch gate's registration revision.
    pub fn http_dispatch_instance_id(&self) -> Uuid {
        {
            let this = &self;
            this.registration_instance_id
        }
    }
}

/// The admission rule for one position in a published regular HTTP pool.
#[derive(Debug, Clone)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    pub fn new(registration_revision: u64) -> Arc<Self> {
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

    /// Reserve just before polling the send future. Each retry needs its own reservation.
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
mod tests {
    use std::{future::pending, pin::pin, sync::Barrier, thread};

    use futures::poll;

    use super::{
        HttpDispatchGate,
        HttpDrainState::{Drained, Pending, Stopped, Superseded},
    };

    #[test]
    fn http_dispatch_idle_fence_is_final() {
        let gate = HttpDispatchGate::new(1);
        assert_eq!(gate.state(), Pending);
        gate.fence();
        assert_eq!(gate.state(), Drained);
        gate.fence();
        gate.supersede();
        assert!(gate.clone().try_reserve().is_none());
        assert_eq!(gate.state(), Drained);
    }

    #[test]
    fn http_dispatch_idle_pause_is_reversible_but_never_proves_a_drain() {
        let gate = HttpDispatchGate::new(1);
        gate.pause();
        assert_eq!(gate.state(), Pending);
        assert!(gate.clone().try_reserve().is_none());
        assert!(gate.resume_after(|| assert!(gate.clone().try_reserve().is_none())));
        assert!(gate.try_reserve().is_some());
    }

    #[test]
    fn http_dispatch_pause_and_recovery_preserve_existing_owners() {
        let gate = HttpDispatchGate::new(1);
        let first = gate.clone().try_reserve().unwrap();
        gate.pause();
        let upload = first.fork_upload();
        assert!(gate.clone().try_reserve().is_none());
        assert!(gate.resume_after(|| assert_eq!(gate.state(), Pending)));
        let second = gate.clone().try_reserve().unwrap().first_polled();
        gate.pause();
        gate.fence();
        assert_eq!(gate.state(), Pending);
        assert!(gate.clone().try_reserve().is_none());
        drop(first);
        assert_eq!(gate.state(), Stopped);
        drop(second);
        assert_eq!(gate.state(), Stopped);
        drop(upload);
        assert_eq!(gate.state(), Drained);
    }

    #[test]
    fn http_dispatch_neither_terminal_state_allows_recovery() {
        for terminal in [Drained, Superseded] {
            let gate = HttpDispatchGate::new(1);
            gate.pause();
            if terminal == Drained {
                gate.fence();
            } else {
                gate.supersede();
            }
            gate.pause();
            assert!(!gate.resume_after(|| panic!("published a terminal gate's recovery")));
            assert_eq!(gate.state(), terminal);
            assert!(gate.try_reserve().is_none());
        }
    }

    #[test]
    fn http_dispatch_waits_for_every_first_poll_or_abandonment() {
        let gate = HttpDispatchGate::new(1);
        let first = gate.clone().try_reserve().unwrap();
        let second = gate.clone().try_reserve().unwrap();
        gate.fence();
        assert!(gate.clone().try_reserve().is_none());
        assert_eq!(gate.state(), Pending);
        let permit = first.first_polled();
        assert_eq!(gate.state(), Pending);
        drop(second);
        assert_eq!(gate.state(), Stopped);
        drop(permit);
        assert_eq!(gate.state(), Drained);
    }

    #[test]
    fn http_dispatch_cancel_before_first_poll_preserves_upload_owner() {
        for with_upload in [false, true] {
            let gate = HttpDispatchGate::new(1);
            let handoff = gate.clone().try_reserve().unwrap();
            gate.fence();
            let upload = with_upload.then(|| handoff.fork_upload());
            drop(handoff);
            assert_eq!(gate.state(), if with_upload { Stopped } else { Drained });
            drop(upload);
            assert_eq!(gate.state(), Drained);
        }
    }

    #[tokio::test]
    async fn http_dispatch_cancellation_while_waiting_for_headers_releases_the_send() {
        let gate = HttpDispatchGate::new(1);
        let handoff = gate.clone().try_reserve().unwrap();
        gate.fence();
        {
            let mut send = pin!(async {
                let permit = handoff.first_polled();
                pending::<()>().await;
                permit
            });
            assert!(poll!(&mut send).is_pending());
            assert_eq!(gate.state(), Stopped);
        }
        assert_eq!(gate.state(), Drained);
    }

    #[test]
    fn http_dispatch_response_owners_can_finish_in_either_order_after_replacement() {
        for upstream_first in [false, true] {
            let gate = HttpDispatchGate::new(1);
            let response = gate.clone().try_reserve().unwrap().first_polled();
            assert_eq!(gate.state(), Pending);
            gate.fence();
            gate.supersede();
            let upstream = response.fork();
            let (first, last) = if upstream_first {
                (upstream, response)
            } else {
                (response, upstream)
            };
            drop(first);
            assert_eq!(gate.state(), Stopped);
            assert!(gate.clone().try_reserve().is_none());
            drop(last);
            assert_eq!(gate.state(), Drained);
        }
    }

    #[test]
    fn http_dispatch_replacement_before_fence_cannot_prove_drain() {
        let gate = HttpDispatchGate::new(1);
        let handoff = gate.clone().try_reserve().unwrap();
        gate.supersede();
        assert_eq!(gate.state(), Superseded);
        gate.fence();
        assert!(gate.clone().try_reserve().is_none());
        drop(handoff.first_polled());
        assert_eq!(gate.state(), Superseded);
    }

    #[test]
    fn http_dispatch_concurrent_fence_cannot_miss_an_admitted_handoff() {
        let gate = HttpDispatchGate::new(1);
        let start = Barrier::new(2);
        let (at_close, handoff) = thread::scope(|scope| {
            let send = scope.spawn(|| {
                start.wait();
                gate.clone().try_reserve()
            });
            start.wait();
            gate.fence();
            (gate.state(), send.join().unwrap())
        });
        assert_eq!(at_close, if handoff.is_some() { Pending } else { Drained });
        drop(handoff);
        assert_eq!(gate.state(), Drained);
    }
}
