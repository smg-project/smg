//! Tracks new sends and unfinished HTTP requests for one worker registration.

use std::sync::Arc;

use parking_lot::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpDrainState {
    /// The gate is still open or a reserved send hasn't finished its first poll.
    Pending,
    /// No new sends can start, but at least one request is still in progress.
    Stopped,
    /// No new sends can start. All sends, uploads and response bodies have ended.
    Drained,
    /// The worker was replaced before draining began. The gateway can't confirm completion.
    Superseded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdmissionState {
    /// The router can reserve a send to this registration.
    Open,
    /// Only sends reserved before the drain or removal may proceed.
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
            AdmissionState::Open => HttpDrainState::Pending,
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
        Arc::new(Self {
            registration_revision,
            inner: Mutex::new(DispatchState {
                admission: AdmissionState::Open,
                pre_handoff: 0,
                active: 0,
            }),
        })
    }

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

    pub fn fence(&self) {
        self.close(AdmissionState::Fenced);
    }

    /// If draining already began, keep tracking the old registration until its work ends.
    pub fn supersede(&self) {
        self.close(AdmissionState::Superseded);
    }

    fn close(&self, admission: AdmissionState) {
        let mut state = self.inner.lock();
        if state.admission == AdmissionState::Open {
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
