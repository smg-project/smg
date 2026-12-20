use crate::{
    engine::decision::{Decision, Target},
    tracking::lease::{EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal},
};

pub trait Lifecycle: Send + Sync {
    fn on_decision_issued(&self, _lease: &Lease, _decision: &Decision) {}

    fn on_dispatched(
        &self,
        _lease: &Lease,
        _target: &Target,
        _side: Side,
        _since_decision_micros: u32,
    ) {
    }

    fn on_completed(&self, _lease: &Lease, _outcome: &Outcome) {}

    /// On release a stage undoes what it holds by [`Lease::booked`] and reads no index, as a
    /// dispatched pair's decode side is told under index 0 whichever target it took.
    fn on_released(&self, _lease: &Lease, _reason: ReleaseReason) {}

    /// A host may call this under its own membership lock: a stage that calls from here a host door
    /// taking that lock waits on itself.
    fn on_membership(&self, _change: &Membership<'_>) {}

    fn on_signal(&self, _signal: &Signal<'_>) {}

    fn keeps_loads(&self) -> bool {
        false
    }

    fn needs_lifecycle(&self) -> bool {
        false
    }

    /// A stage that takes an event only to drop state early declares no need but still names the
    /// event; untold, it would keep that state.
    fn hears(&self) -> EventSet {
        if self.needs_lifecycle() {
            EventSet::LEASE
        } else {
            EventSet::NONE
        }
    }

    fn lasting_part(&self) -> Option<&dyn Lifecycle> {
        None
    }
}

impl<T: Lifecycle + ?Sized> Lifecycle for Box<T> {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        (**self).on_decision_issued(lease, decision);
    }

    fn on_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        (**self).on_dispatched(lease, target, side, since_decision_micros);
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        (**self).on_completed(lease, outcome);
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        (**self).on_released(lease, reason);
    }

    fn on_membership(&self, change: &Membership<'_>) {
        (**self).on_membership(change);
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        (**self).on_signal(signal);
    }

    fn keeps_loads(&self) -> bool {
        (**self).keeps_loads()
    }

    fn needs_lifecycle(&self) -> bool {
        (**self).needs_lifecycle()
    }

    fn hears(&self) -> EventSet {
        (**self).hears()
    }

    fn lasting_part(&self) -> Option<&dyn Lifecycle> {
        (**self).lasting_part()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/lifecycle/tests.rs"]
mod tests;
