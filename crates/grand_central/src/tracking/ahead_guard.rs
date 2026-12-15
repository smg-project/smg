//! The release side kept on a guard taken ahead of a single placement's send.

use std::{any::Any, ptr};

use smg_worker::identity::basic::GuardKept;

use crate::engine::{framework::admission::AheadState, in_process::InProcess, view::WorkerId};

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
pub(super) struct AheadGuard {
    state: AheadState,
    target: Option<(&'static InProcess, (WorkerId, u16), Option<u64>)>,
    has_hold: bool,
}

impl AheadGuard {
    pub(super) fn new(
        state: AheadState,
        target: Option<(&'static InProcess, (WorkerId, u16), Option<u64>)>,
        has_hold: bool,
    ) -> Self {
        Self {
            state,
            target,
            has_hold,
        }
    }

    pub(super) fn matches(&self, door: &'static InProcess, worker: WorkerId, rank: u16) -> bool {
        self.target
            .is_some_and(|(d, (w, r), _)| ptr::eq(d, door) && w == worker && r == rank)
    }
}

impl GuardKept for AheadGuard {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn release_with(&mut self, decrement: &mut dyn FnMut()) {
        self.state.release_guard(decrement);
    }
}

impl Drop for AheadGuard {
    fn drop(&mut self) {
        if let (false, Some((door, (worker, rank), _))) = (self.has_hold, self.target) {
            InProcess::in_flight_guard_dropped(door, worker, rank);
        }
    }
}
