//! The release side kept on a guard taken ahead of a single placement's send.

use std::{any::Any, ptr};

use smg_worker::identity::basic::GuardKept;

use crate::engine::{framework::admission::AheadState, in_process::InProcess, view::WorkerId};

/// The engine door a guard's drop is told to: the guard is the lower
/// layer, so the door hears it through this and the guard names no engine.
pub(super) trait InFlightDoor: Sync + 'static {
    /// A guard of `(worker, rank)` dropped.
    fn guard_dropped(&'static self, worker: WorkerId, rank: u16);
}

impl InFlightDoor for InProcess {
    fn guard_dropped(&'static self, worker: WorkerId, rank: u16) {
        InProcess::in_flight_guard_dropped(self, worker, rank);
    }
}

/// Release-side handle kept on a [`Placed::ahead`](super::Placed::ahead) or
/// [`Placement::guard_ahead`](super::Placement::guard_ahead) guard of an
/// unsent single placement under `sent.in_flight`. Paired with
/// its booking, its release runs the guard's load decrement and, where it is
/// the booking's last `ahead()` guard and the booking still stands unsent,
/// moves the booking's unit back in the same change, ahead of any completion
/// sink. Its drop judges the worker's `sent.in_flight` members again and wakes
/// the tickets that reopens, its own admission's or a sibling's (a sibling
/// never counted the booking's unit). A listed guard's
/// [`GuardHold`](crate::engine::in_process::GuardHold) does that for it.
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
        if let (false, Some((door, (worker, rank), _))) = (self.has_hold, self.target) {
            door.guard_dropped(worker, rank);
        }
    }
}
