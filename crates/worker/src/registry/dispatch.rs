//! Admission and ownership for a single registration, independent of worker status.

use std::sync::Arc;

use parking_lot::Mutex;

pub(crate) mod http;

/// Evidence for the registration that issued this binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DrainState {
    /// No fence yet, or an admitted handoff has not returned from its first poll.
    Pending,
    /// No more sends can start, but some admitted work remains.
    Stopped,
    /// All handoffs and outstanding owners have finished after a fence.
    Drained,
    /// The registration left before fencing. Its completion cannot be proven.
    Superseded,
}

#[derive(Debug, PartialEq, Eq)]
enum Registration {
    Live,
    Fenced,
    Superseded,
}

#[derive(Debug)]
struct State {
    registration: Registration,
    preparing: usize,
    owners: usize,
}

/// Serializes reservations and drain evidence on one immutable registration revision.
#[derive(Debug)]
pub struct DispatchGate {
    revision: u64,
    inner: Mutex<State>,
}

impl DispatchGate {
    pub(super) fn new(revision: u64) -> Arc<Self> {
        Arc::new(Self {
            revision,
            inner: Mutex::new(State {
                registration: Registration::Live,
                preparing: 0,
                owners: 0,
            }),
        })
    }

    /// Identifies the registration within its issuing registry.
    pub fn registration_revision(&self) -> u64 {
        self.revision
    }

    /// Only a strict fence refuses a send. This observation does not reserve one.
    pub fn is_accepting(&self) -> bool {
        self.inner.lock().registration != Registration::Fenced
    }

    /// Reserve one attempt before preparation. Every resend needs a new reservation.
    pub fn try_reserve(self: Arc<Self>) -> Option<DispatchHandoff> {
        let mut state = self.inner.lock();
        if state.registration == Registration::Fenced {
            return None;
        }
        // Each owner holds a strong reference; both counts are bounded by Arc's count.
        state.owners += 1;
        state.preparing += 1;
        drop(state);
        Some(DispatchHandoff { gate: Some(self) })
    }

    // Only the exact removal can fence a live registration, under its ID lock.
    #[cfg(any(feature = "workflow", test, feature = "test-util"))]
    pub(super) fn fence(&self) {
        let mut state = self.inner.lock();
        if state.registration == Registration::Live {
            state.registration = Registration::Fenced;
        }
    }

    // Ordinary departure invalidates evidence, not previously selected bindings.
    pub(super) fn retire(&self) {
        let mut state = self.inner.lock();
        if state.registration == Registration::Live {
            state.registration = Registration::Superseded;
        }
    }

    /// Sample the fence and all outstanding obligations together.
    pub fn state(&self) -> DrainState {
        let state = self.inner.lock();
        match state.registration {
            Registration::Live => DrainState::Pending,
            Registration::Superseded => DrainState::Superseded,
            Registration::Fenced if state.preparing != 0 => DrainState::Pending,
            Registration::Fenced if state.owners != 0 => DrainState::Stopped,
            Registration::Fenced => DrainState::Drained,
        }
    }
}

/// An admitted send that may still be abandoned before its first poll.
#[derive(Debug)]
#[must_use = "dropping the handoff abandons this send"]
pub struct DispatchHandoff {
    gate: Option<Arc<DispatchGate>>,
}

#[expect(
    clippy::expect_used,
    reason = "only first_polled takes the gate and consumes the handoff"
)]
impl DispatchHandoff {
    /// Hold independent work belonging to this attempt, not another send.
    pub fn fork(&self) -> DispatchPermit {
        DispatchPermit::fork_from(self.gate.as_ref().expect("live handoff"))
    }

    /// End preparation after the first poll returns, even if it returns `Pending`.
    pub fn first_polled(mut self) -> DispatchPermit {
        let gate = self.gate.take().expect("live handoff");
        gate.inner.lock().preparing -= 1;
        DispatchPermit { gate }
    }
}

impl Drop for DispatchHandoff {
    fn drop(&mut self) {
        if let Some(gate) = &self.gate {
            let mut state = gate.inner.lock();
            state.preparing -= 1;
            state.owners -= 1;
        }
    }
}

/// Keeps an admitted attempt outstanding until this owner finishes.
#[derive(Debug)]
#[must_use = "keep this permit until its work ends"]
pub struct DispatchPermit {
    gate: Arc<DispatchGate>,
}

impl DispatchPermit {
    /// Hold another independent part of this attempt, not another send.
    pub fn fork(&self) -> Self {
        Self::fork_from(&self.gate)
    }

    fn fork_from(gate: &Arc<DispatchGate>) -> Self {
        let gate = Arc::clone(gate);
        gate.inner.lock().owners += 1;
        Self { gate }
    }
}

impl Drop for DispatchPermit {
    fn drop(&mut self) {
        self.gate.inner.lock().owners -= 1;
    }
}

/// Delivery may transfer this owner, but cannot create additional work.
#[derive(Debug)]
#[must_use = "hold until delivery ends"]
pub struct Delivery {
    _owner: DispatchPermit,
}

impl From<DispatchPermit> for Delivery {
    fn from(permit: DispatchPermit) -> Self {
        Self { _owner: permit }
    }
}

#[cfg(test)]
mod tests;
