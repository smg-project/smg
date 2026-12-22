use std::{any::Any, ptr};

use smg_worker::identity::basic::GuardKept;

use crate::engine::{
    framework::admission::{AheadState, LoadCounter},
    in_process::InProcess,
    view::WorkerId,
};

pub(super) trait InFlightDoor: Sync + 'static {
    fn guard_dropped(
        &'static self,
        worker: WorkerId,
        rank: u16,
        counter: Option<&LoadCounter>,
        skip: Option<&AheadState>,
    );
}

impl InFlightDoor for InProcess {
    fn guard_dropped(
        &'static self,
        worker: WorkerId,
        rank: u16,
        counter: Option<&LoadCounter>,
        skip: Option<&AheadState>,
    ) {
        InProcess::in_flight_guard_dropped(self, worker, rank, counter, skip);
    }
}

/// Where it is the booking's last `ahead()` guard and the booking stands unsent, its release moves
/// the unit back ahead of any completion sink. Its drop judges other `candidate.in_flight` members
/// on the same counter and wakes the tickets it reopens.
pub(super) struct AheadGuard<D: InFlightDoor> {
    state: AheadState,
    counter: Option<LoadCounter>,
    restored: bool,
    target: Option<(&'static D, (WorkerId, u16), Option<u64>)>,
}

impl<D: InFlightDoor> AheadGuard<D> {
    pub(super) fn new(
        state: AheadState,
        counter: Option<LoadCounter>,
        target: Option<(&'static D, (WorkerId, u16), Option<u64>)>,
    ) -> Self {
        Self {
            state,
            counter,
            restored: false,
            target,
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
        self.restored = self.state.release_guard(decrement);
    }
}

impl<D: InFlightDoor> Drop for AheadGuard<D> {
    fn drop(&mut self) {
        if let Some((door, (worker, rank), _)) = self.target {
            let skip = self.restored.then_some(&self.state);
            door.guard_dropped(worker, rank, self.counter.as_ref(), skip);
        }
    }
}
