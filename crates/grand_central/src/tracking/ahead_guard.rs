use std::{any::Any, ptr};

use smg_worker::identity::basic::GuardKept;

use crate::engine::{framework::admission::AheadState, in_process::InProcess, view::WorkerId};

pub(super) trait InFlightDoor: Sync + 'static {
    fn guard_dropped(&'static self, worker: WorkerId, rank: u16);
}

impl InFlightDoor for InProcess {
    fn guard_dropped(&'static self, worker: WorkerId, rank: u16) {
        InProcess::in_flight_guard_dropped(self, worker, rank);
    }
}

/// Where it is the booking's last `ahead()` guard and the booking stands unsent, its release moves
/// the unit back ahead of any completion sink. Unless a `GuardHold` does it, its drop judges the
/// worker's `candidate.in_flight` members again and wakes the tickets it reopens.
pub(super) struct AheadGuard<D: InFlightDoor> {
    state: AheadState,
    target: Option<(&'static D, (WorkerId, u16), Option<u64>)>,
    has_hold: bool,
}

impl<D: InFlightDoor> AheadGuard<D> {
    pub(super) fn new(
        state: AheadState,
        target: Option<(&'static D, (WorkerId, u16), Option<u64>)>,
        has_hold: bool,
    ) -> Self {
        Self {
            state,
            target,
            has_hold,
        }
    }

    pub(super) fn state(&self) -> AheadState {
        self.state.clone()
    }

    pub(super) const fn has_hold(&self) -> bool {
        self.has_hold
    }

    pub(super) fn matches_target(
        &self,
        target: Option<(&'static D, (WorkerId, u16), Option<u64>)>,
    ) -> bool {
        match (self.target, target) {
            (Some((d1, wr1, l1)), Some((d2, wr2, l2))) => ptr::eq(d1, d2) && wr1 == wr2 && l1 == l2,
            (None, None) => true,
            _ => false,
        }
    }

    pub(super) fn matches(&self, door: &'static D, worker: WorkerId, rank: u16) -> bool {
        self.target
            .is_some_and(|(d, (w, r), _)| ptr::eq(d, door) && w == worker && r == rank)
    }
}

impl<D: InFlightDoor> GuardKept for AheadGuard<D> {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn release_with(&mut self, decrement: &mut dyn FnMut()) {
        self.state.release_guard(decrement);
    }
}

impl<D: InFlightDoor> Drop for AheadGuard<D> {
    fn drop(&mut self) {
        if let (false, Some((door, (worker, rank), _))) = (self.has_hold, self.target) {
            door.guard_dropped(worker, rank);
        }
    }
}
