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
        if let Some((idx, fresh)) = walk.enter(self, mask, None) {
            self.forwards_to(&mut |part, events| {
                walk.step(idx, 0, fresh.intersection(events), part);
            });
        }
    }
}

type NodeKey = (usize, &'static str);

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NodeLabel(bool, &'static str, Option<usize>, u8, bool, bool, u8);

#[cfg(feature = "in-process")]
type GraphNode = (NodeLabel, Vec<(usize, u8, EventSet)>);

#[cfg(feature = "in-process")]
type NodeSig = (usize, usize, Vec<(u8, u8, usize)>);

#[cfg(feature = "in-process")]
#[derive(Default)]
struct Graph {
    nodes: Vec<GraphNode>,
    pending: Option<(usize, u8, EventSet)>,
}

#[cfg(feature = "in-process")]
#[derive(PartialEq, Eq)]
pub(crate) struct ForwardingGraph(Vec<NodeLabel>, Vec<NodeSig>);

#[doc(hidden)]
#[derive(Default)]
pub struct PluginWalk {
    seen: FxHashMap<NodeKey, (usize, EventSet)>,
    sized: Vec<usize>,
    #[cfg(feature = "in-process")]
    graph: Option<Graph>,
}

impl PluginWalk {
    fn enter<T: Lifecycle + ?Sized>(
        &mut self,
        stage: &T,
        mask: EventSet,
        plugin_id: Option<usize>,
    ) -> Option<(usize, EventSet)> {
        #[cfg(feature = "in-process")]
        let all = self.graph.is_some();
        #[cfg(not(feature = "in-process"))]
        let all = false;
        #[cfg(not(feature = "in-process"))]
        let _ = plugin_id;
        if mask.is_empty() && !all {
            return None;
        }
        let key = (ptr::from_ref(stage).cast::<()>() as usize, type_name::<T>());
        let (idx, first, fresh) = match self.seen.entry(key) {
            Entry::Vacant(slot) => {
                #[cfg(feature = "in-process")]
                let idx = if let Some(g) = &mut self.graph {
                    let idx = g.nodes.len();
                    let label = NodeLabel(
                        idx == 0,
                        key.1,
                        plugin_id,
                        stage.hears().bits(),
                        stage.keeps_loads(),
                        stage.needs_lifecycle(),
                        mask.bits(),
                    );
                    g.nodes.push((label, Vec::new()));
                    idx
                } else {
                    0
                };
                #[cfg(not(feature = "in-process"))]
                let idx = 0;
                slot.insert((idx, mask));
                (idx, true, mask)
            }
            Entry::Occupied(mut slot) => {
                let (idx, reached) = *slot.get();
                let fresh = mask.without(reached);
                let next = reached.union(fresh);
                slot.insert((idx, next));
                #[cfg(feature = "in-process")]
                if let Some(g) = &mut self.graph {
                    g.nodes[idx].0 .6 = next.bits();
                }
                (idx, false, fresh)
            }
        };
        #[cfg(feature = "in-process")]
        if let Some(g) = &mut self.graph {
            if let Some((parent, role, edge)) = g.pending.take() {
                let edges = &mut g.nodes[parent].1;
                match edges.iter_mut().find(|e| e.0 == idx && e.1 == role) {
                    Some(e) => e.2 = e.2.union(edge),
                    None => edges.push((idx, role, edge)),
                }
            }
        }
        (!fresh.is_empty() || (first && all)).then_some((idx, fresh))
    }

    pub(crate) fn step(&mut self, parent: usize, role: u8, mask: EventSet, part: &dyn Lifecycle) {
        #[cfg(feature = "in-process")]
        if let Some(g) = &mut self.graph {
            g.pending = Some((parent, role, mask));
        }
        #[cfg(not(feature = "in-process"))]
        let _ = (parent, role);
        part.plugins_of(mask, self);
        #[cfg(feature = "in-process")]
        if let Some(g) = &mut self.graph {
            g.pending = None;
        }
    }

    #[cfg(any(feature = "wasm", feature = "controller"))]
    pub(crate) fn adapter<T: Lifecycle + ?Sized>(
        &mut self,
        stage: &T,
        mask: EventSet,
        id: usize,
    ) -> Option<(usize, EventSet)> {
        self.enter(stage, mask, Some(id))
    }

    #[cfg(any(feature = "wasm", feature = "controller"))]
    pub(crate) fn record<T: Lifecycle + ?Sized>(
        &mut self,
        stage: &T,
        mask: EventSet,
        id: usize,
        observes: EventSet,
        sized: EventSet,
    ) {
        if let Some((_, fresh)) = self.enter(stage, mask, Some(id)) {
            #[cfg(feature = "in-process")]
            if self.graph.is_some() {
                return;
            }
            if fresh.intersection(observes).intersects(sized) && !self.sized.contains(&id) {
                self.sized.push(id);
            }
        }
    }
}

pub(crate) fn sized_plugins_of(s: &dyn Lifecycle, f: &mut dyn FnMut(usize)) {
    let mask = s.hears().intersection(EventSet::LEASE);
    if mask.is_empty() {
        return;
    }
    let mut walk = PluginWalk::default();
    s.plugins_of(mask, &mut walk);
    for id in walk.sized {
        f(id);
    }
}

#[cfg(feature = "in-process")]
pub(crate) fn forwarding_graph(s: &dyn Lifecycle) -> ForwardingGraph {
    let mask = s
        .hears()
        .intersection(EventSet::LEASE)
        .union(EventSet::ALL.without(EventSet::LEASE));
    let mut walk = PluginWalk {
        graph: Some(Graph::default()),
        ..Default::default()
    };
    s.plugins_of(mask, &mut walk);
    let nodes = walk.graph.map_or_else(Vec::new, |g| g.nodes);
    let mut palette: Vec<NodeLabel> = nodes.iter().map(|n| n.0).collect();
    palette.sort_unstable();
    palette.dedup();
    let init: Vec<usize> = nodes
        .iter()
        .map(|n| palette.binary_search(&n.0).unwrap_or(0))
        .collect();
    let (mut ranks, mut classes) = (init.clone(), palette.len());
    let mut records: Vec<NodeSig>;
    loop {
        records = nodes
            .iter()
            .enumerate()
            .map(|(u, (_, es))| {
                let mut out: Vec<_> = es
                    .iter()
                    .map(|&(v, r, m)| (r, m.bits(), ranks[v]))
                    .collect();
                out.sort_unstable();
                (init[u], ranks[u], out)
            })
            .collect();
        let mut next = records.clone();
        next.sort_unstable();
        next.dedup();
        if next.len() == classes {
            break;
        }
        classes = next.len();
        for (u, rec) in records.iter().enumerate() {
            ranks[u] = next.binary_search(rec).unwrap_or(0);
        }
    }
    records.sort_unstable();
    ForwardingGraph(palette, records)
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
