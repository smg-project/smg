//! The lifecycle of a stage: the calls that tell a stateful stage what became
//! of a decision, of the membership and of a worker's signals. Every call has
//! a default, so a stateless stage writes none.
//!
//! What a call carries (the lease, the outcome, the membership change, the
//! signal) is in `tracking`.

use crate::{
    engine::decision::{Decision, Target},
    tracking::lease::{EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal},
};

/// The lifecycle a stateful stage implements. Every hook defaults to a
/// no-op, so a stateless stage implements nothing.
///
/// A stage may hear a lease's dispatch and end with no issue ahead of them (in process, after a
/// panic at the issue), or its end alone (in either host, under the untold rule below). It
/// matches such an event by [`Lease::id`] and moves no count by an end it cannot match.
///
/// # Invariants
/// - Behind a controller, the four lease hooks run under the turn of the lease's file, and the
///   release of a decode call's issue its decision takes back right after it: they are bounded.
/// - Those hooks call no door of the leases' store.
/// - Under [`RulePlaced::Untold`](crate::document::RulePlaced::Untold), stages in either host hear
///   no issue or dispatch of a single request or pair side the sessions rule placed alone.
/// - Such a request's or side's completion and release are told as any request's.
///
/// # Panics in a hook
/// - Controller: a hook's panic at a frame's dispatch, completion or release, a dispatch deadline's
///   end, or the release of a lease its decision gives up is held; the event stands as applied.
/// - Controller: a panic at the issue a dispatch or decode call brings is held, the event stands
///   as applied, and that call still hands its host the pick on file.
/// - Controller: a panic at another decision's issue, or at the release of a decode call's issue
///   its decision takes back, costs that request its decision.
/// - In process every lease event, a first decision's issue included, is told under a catch: a
///   panic is held and counted, and the request keeps its decision and its lease.
/// - In process, the stages behind the one that panicked do not hear that event.
pub trait Lifecycle: Send + Sync {
    /// The engine issued `decision` under `lease`, which its host filed as it issued it, in
    /// process as behind a controller: the lease books its first target from here. The lease
    /// bears the instant its side was filed, on the clock of every `issued_micros`.
    ///
    /// # Invariants
    /// - A pair's decode side asked for later is not issued with the pair: a decode call issues
    ///   it, and it is told here where the lease's generation is still current.
    /// - A decode side no call issued is issued by its dispatch, the lease naming the target it
    ///   took: a store that files leases tells it here just before that dispatch's event.
    /// - That decision is the pair's pick as the lease's record keeps it: every target's workers
    ///   and ranks, no trace, each target at position 0. A stage reads the worker by its id.
    /// - A later decode's instant is its decode call's or its dispatch's telling, never the pair's
    ///   first decision's nor the date a gateway gives the dispatch; in process the host states it.
    /// - A later decode's later events keep the instant of the pair's first decision.
    fn on_decision_issued(&self, _lease: &Lease, _decision: &Decision) {}

    /// The host dispatched to `target` (one of the decision's targets), on `side`,
    /// `since_decision_micros` after the decision on the host's clock: a credit dates from the
    /// dispatch, not from a decision a queue may have held. The host's commit releases the
    /// untaken targets.
    ///
    /// # Invariants
    /// - `lease.target_index` is the dispatched target's index in the pick; [`Lease::booked`] is
    ///   still the worker its issue booked.
    /// - This event and the lease's later ones keep the decision's `issued_micros`, so
    ///   `issued_micros + since_decision_micros` dates the dispatch.
    /// - A decode side no call issued was told issued just before this event, on this target,
    ///   dated at that telling ([`Self::on_decision_issued`]).
    fn on_dispatched(
        &self,
        _lease: &Lease,
        _target: &Target,
        _side: Side,
        _since_decision_micros: u32,
    ) {
    }

    /// A dispatched side finished, whatever the status.
    fn on_completed(&self, _lease: &Lease, _outcome: &Outcome) {}

    /// The host gave the lease up before completion. [`Lease::booked`] is the worker the stages
    /// last heard the side on (its issue's, or the one a dispatch sent it to): a stage undoes what
    /// it holds of the lease by it and reads no index, as a dispatched pair's decode side is told
    /// under index 0 whichever target it took. That side states its [`Lease::session_verdict`]
    /// where it stands on the worker it claimed, none if dispatched to another.
    fn on_released(&self, _lease: &Lease, _reason: ReleaseReason) {}

    /// The host's membership changed. A host may call this under its own
    /// membership lock, as the policy store does: a stage that calls from
    /// here a door of the host that takes that lock waits on itself. A read
    /// that takes no lock does not.
    fn on_membership(&self, _change: &Membership<'_>) {}

    /// A signal about one worker: a load row, a health change or a
    /// gateway's veto. A load row lends its report's named values for
    /// this call alone ([`Signal::Load`]): a stage copies out what it
    /// keeps, and a cell is `Copy`. The values it was lent end with the
    /// call.
    fn on_signal(&self, _signal: &Signal<'_>) {}

    /// Whether the stage keeps a number of each rank's report, which a host tells it
    /// ([`Signal::Load`] with the report's sample instant, and its named values where the host
    /// states them). `false` by default, for a stage that decides the same untold: a host tells
    /// no report to an engine none of whose stages keeps one.
    ///
    /// # Invariants
    /// - The engine reads the answer at its build and holds it for its life; a later engine may
    ///   ask again.
    /// - The engine over a host's worker lists tells a new report before it keeps the report's
    ///   snapshot for its decisions.
    /// - A host may tell such a stage under its own locks: a stage that calls from that call a
    ///   host door taking one of them waits on itself.
    fn keeps_loads(&self) -> bool {
        false
    }

    /// Whether the stage decides wrong under a host that makes none of these calls: `true` for
    /// one whose state the calls keep, as the workers it lists or the bookings it learns from.
    /// `false` by default: a stage that takes a call to shed state early decides the same
    /// without it. A host that embeds the engine makes every call, and under a sessions rule
    /// that says so it leaves out the two the trait's own note names.
    fn needs_lifecycle(&self) -> bool {
        false
    }

    /// The kinds of event the stage takes ([`EventSet`]): by default every event on a lease
    /// ([`EventSet::LEASE`]: issue, dispatch, completion, release) where the stage declares
    /// [`Self::needs_lifecycle`], and none otherwise. A stage that takes an event only to drop
    /// state early declares no need but still names the event; untold, it would keep that state.
    ///
    /// # Invariants
    /// - In either host the engine tells a lease event only to stages naming its kind here: one
    ///   that implements a lease hook and declares no need names that kind, or is not told.
    /// - Each kind left out is an event its requests do not pay for; in process, a spec none of
    ///   whose stages takes a lease event costs a request no lease.
    /// - The engine holds its build's answer for life; a later one keeps the stage (on its first
    ///   answers) only where its build's stage there answered here and [`Self::keeps_loads`] alike.
    /// - Membership changes and signals reach every stage whatever it names here; the engine
    ///   over a host's worker lists tells a load report only to stages that keep reports.
    /// - A plugin's stage names its fallback's kinds and those it forwards. After any plugin call,
    ///   it tells the fallback each event, even one the fallback omits; none if that call panics.
    fn hears(&self) -> EventSet {
        if self.needs_lifecycle() {
            EventSet::LEASE
        } else {
            EventSet::NONE
        }
    }

    /// The part of the stage that hands a lease's events on to something its later build hands
    /// them on to as well, as a plugin's stage does for its plugin; none by default. A stage in a
    /// profile a later spec built anew is told nothing of an earlier lease; its part is told the
    /// later events of each lease the standing stage of its name heard issued or heard on for.
    ///
    /// # Invariants
    /// - Stages are matched by name, one for one in the engine's order, over one stage table
    ///   that took no stage between the two builds; nothing is carried otherwise.
    /// - A lease's event reaches the stage whole or its part, never both; the part is told
    ///   nothing of a lease issued while no stage of that name stood.
    /// - The part is told each event of a kind [`Self::hears`] names and is asked nothing: it lets
    ///   one it does not take go by. It takes only what the stage's own hooks would hand on.
    /// - Of a build's stages that hear for one thing, one answers a part; a plugin's stage's part
    ///   holds nothing of its fallback, and a stage that only wraps another forwards this call.
    /// - A later spec that builds no stage of the name ends the hearing for leases in flight,
    ///   even if a spec after it names the stage again.
    fn lasting_part(&self) -> Option<&dyn Lifecycle> {
        None
    }
}

/// A boxed stage forwards to the stage it holds.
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
