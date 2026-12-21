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
/// worker's `sent.in_flight` members again and wakes the tickets it reopens.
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
        if let Some((door, (worker, rank), _)) = self.target {
            if !self.has_hold {
                door.guard_dropped(worker, rank);
            }
            let (booked, booked_rank) = self.state.booked_worker();
            if (booked, booked_rank) != (worker, rank) {
                door.guard_dropped(booked, booked_rank);
            }
        }
    }
}
