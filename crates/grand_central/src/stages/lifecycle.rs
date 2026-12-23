use std::{any::type_name, collections::hash_map::Entry, ptr};

use rustc_hash::FxHashMap;

use crate::{
    engine::decision::{Decision, Target},
    tracking::lease::{EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal},
};

/// A lease's dispatch or end may come with no issue ahead of it: match it by [`Lease::id`] and move
/// no count by an end that matches nothing. Behind a controller the lease hooks run under the turn
/// of the lease's file, and call no door of the leases' store.
pub trait Lifecycle: Send + Sync {
    /// The engine issued `decision` under `lease`, which the host filed at its issue; called in
    /// process and behind a controller alike.
    fn on_decision_issued(&self, _lease: &Lease, _decision: &Decision) {}

    /// The host dispatched to `target` (one of the decision's targets) on `side`,
    /// `since_decision_micros` after the decision by the host's clock.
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

    /// On release a stage undoes what it holds by [`Lease::booked`] and reads no index, as a
    /// dispatched pair's decode side is told under index 0 whichever target it took.
    fn on_released(&self, _lease: &Lease, _reason: ReleaseReason) {}

    /// A host may call this under its own membership lock: a stage that calls from here a host door
    /// taking that lock waits on itself.
    fn on_membership(&self, _change: &Membership<'_>) {}

    /// A signal about one worker: a load row, a health change or a gateway's veto.
    fn on_signal(&self, _signal: &Signal<'_>) {}

    /// Read once at the engine's build; a host tells no load report to an engine none of whose
    /// stages answers true.
    fn keeps_loads(&self) -> bool {
        false
    }

    /// Whether the stage decides wrong under a host that makes no lifecycle calls: `true` for one
    /// whose state those calls keep, such as the workers it lists or the bookings it learns.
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

    /// A part later builds share, as a plugin's stage shares its plugin: it hears the rest of a
    /// lease issued under an earlier build, of which a stage built anew hears nothing.
    fn lasting_part(&self) -> Option<&dyn Lifecycle> {
        None
    }

    /// Visits each inner stage this stage forwards current-build lifecycle events to and the
    /// events passed through. The default visits the lasting part with [`EventSet::ALL`]: a host
    /// wrapping a plugin's scorer or picker must visit that stage here with its forwarded events,
    /// or the engine misses fallback sizing and narrower forwarding on reload.
    ///
    /// ```compile_fail,E0597
    /// use smg_grand_central::{stages::Lifecycle, tracking::EventSet};
    /// struct R<'a>(&'a dyn Lifecycle); impl Lifecycle for R<'_> {}
    /// struct H; impl Lifecycle for H { fn forwards_to<'a>(&'a self, v: &mut dyn FnMut(&'a dyn Lifecycle, EventSet)) { let r = R(self); v(&r, EventSet::ALL); } }
    /// ```
    fn forwards_to<'a>(&'a self, visit: &mut dyn FnMut(&'a dyn Lifecycle, EventSet)) {
        if let Some(part) = self.lasting_part() {
            visit(part, EventSet::ALL);
        }
    }

    #[doc(hidden)]
    fn plugins_of(&self, mask: EventSet, walk: &mut PluginWalk) {
        if let Some((_, fresh, _)) = walk.visit(self, mask) {
            self.forwards_to(&mut |part, events| part.plugins_of(fresh.intersection(events), walk));
        }
    }
}

type NodeKey = (usize, &'static str);

#[doc(hidden)]
pub struct PluginWalk(
    FxHashMap<NodeKey, EventSet>,
    Vec<(NodeKey, usize, EventSet, EventSet)>,
    bool,
);

impl PluginWalk {
    fn visit<T: ?Sized>(&mut self, stage: &T, mask: EventSet) -> Option<(NodeKey, EventSet, bool)> {
        if mask.is_empty() && !self.2 {
            return None;
        }
        let key = (ptr::from_ref(stage).cast::<()>() as usize, type_name::<T>());
        let entry = self.0.entry(key);
        let first = matches!(entry, Entry::Vacant(_));
        let slot = entry.or_insert(EventSet::NONE);
        let fresh = mask.without(*slot);
        *slot = slot.union(fresh);
        (!fresh.is_empty() || (first && self.2)).then_some((key, fresh, first))
    }

    #[cfg(any(feature = "wasm", feature = "controller"))]
    pub(crate) fn record<T: ?Sized>(
        &mut self,
        stage: &T,
        mask: EventSet,
        id: usize,
        observes: EventSet,
        sized: EventSet,
    ) {
        if let Some((key, _, true)) = self.visit(stage, mask) {
            self.1.push((key, id, observes, sized));
        }
    }
}

pub(crate) fn plugins_of(
    s: &dyn Lifecycle,
    all: bool,
    f: &mut dyn FnMut(usize, [EventSet; 2], bool),
) {
    let extra = [EventSet::NONE, EventSet::ALL.without(EventSet::LEASE)][usize::from(all)];
    let mask = s.hears().intersection(EventSet::LEASE).union(extra);
    if mask.is_empty() {
        return;
    }
    let mut walk = PluginWalk(FxHashMap::default(), Vec::new(), all);
    s.plugins_of(mask, &mut walk);
    for (key, id, observes, sized) in walk.1 {
        if let Some(&reached) = walk.0.get(&key) {
            let observed = reached.intersection(observes);
            if !observed.is_empty() || all {
                f(id, [observed, reached], observed.intersects(sized));
            }
        }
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

    fn forwards_to<'a>(&'a self, visit: &mut dyn FnMut(&'a dyn Lifecycle, EventSet)) {
        (**self).forwards_to(visit);
    }

    fn plugins_of(&self, mask: EventSet, walk: &mut PluginWalk) {
        (**self).plugins_of(mask, walk);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/lifecycle/tests.rs"]
mod tests;
