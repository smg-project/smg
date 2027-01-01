use std::sync::Arc;

use super::{
    dispatch::DispatchProjection, shadow_set, Generation, PublishedModelAlias, RegisteredWorker,
    RoutingSnapshot, Worker, WorkerRegistry,
};

type Workers = Arc<[Arc<dyn Worker>]>;

mod sealed {
    pub trait Sealed<G> {}
}

/// Controls generation construction under the lock rules of [`Generation::of`].
/// Routing hosts implement [`RoutedGeneration`] and return [`Routed`] from [`Generation::publication`].
pub trait Publication<G: Generation>: sealed::Sealed<G> {
    /// Whether the registry publishes routing pools alongside membership.
    fn is_routed(&self) -> bool;

    /// Refresh a model over its existing membership and registration bindings.
    fn default_again_model(self, previous: &G, model_id: &str) -> Option<G>;

    /// Refresh the fleet without replacing its members or their dispatch gates.
    fn default_again_fleet(
        self,
        previous: &G,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<G>;

    /// Borrow the published routing snapshot, absent for membership-only hosts.
    fn routing(self, generation: &G) -> Option<&RoutingSnapshot>;

    /// Construct a model generation, invoking `build` only for routing hosts.
    fn model(
        self,
        model_id: &str,
        members: Workers,
        build: impl FnOnce(Workers) -> RoutingSnapshot,
    ) -> G;

    /// Construct a fleet generation with its aliases and optional routing snapshot.
    fn fleet(
        self,
        members: Workers,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
        build: impl FnOnce(Workers) -> RoutingSnapshot,
    ) -> G;
}

pub(super) struct Membership;

impl<G: Generation> sealed::Sealed<G> for Membership {}

impl<G: Generation> Publication<G> for Membership {
    fn is_routed(&self) -> bool {
        false
    }

    fn default_again_model(self, previous: &G, model_id: &str) -> Option<G> {
        G::of_model(model_id, previous.members())
    }

    fn default_again_fleet(
        self,
        previous: &G,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<G> {
        G::of_fleet(previous.members(), aliases)
    }

    fn routing(self, _: &G) -> Option<&RoutingSnapshot> {
        None
    }

    fn model(
        self,
        model_id: &str,
        members: Workers,
        _: impl FnOnce(Workers) -> RoutingSnapshot,
    ) -> G {
        G::of_model(model_id, &members).unwrap_or_else(|| G::of(members))
    }

    fn fleet(
        self,
        members: Workers,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
        _: impl FnOnce(Workers) -> RoutingSnapshot,
    ) -> G {
        G::of_fleet(&members, aliases).unwrap_or_else(|| G::of(members))
    }
}

/// A routing host owns the completed snapshot. Overrides of [`Generation`]'s refresh
/// methods must preserve the snapshot's registration bindings.
pub trait RoutedGeneration: Generation {
    /// Borrow this generation's immutable routing state.
    fn routing(&self) -> &RoutingSnapshot;

    /// Wrap the completed model snapshot without rebuilding its dispatch column.
    fn from_model(model_id: &str, routing: RoutingSnapshot) -> Self;

    /// Wrap the complete fleet snapshot and materialize aliases only if needed.
    fn from_fleet(
        routing: RoutingSnapshot,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Self;
}

/// Selects registry-built routing snapshots for a [`RoutedGeneration`] host.
pub struct Routed;

impl<G: RoutedGeneration> sealed::Sealed<G> for Routed {}

impl<G: RoutedGeneration> Publication<G> for Routed {
    fn is_routed(&self) -> bool {
        true
    }

    fn default_again_model(self, previous: &G, model_id: &str) -> Option<G> {
        Some(G::from_model(
            model_id,
            previous.routing().refreshed_model(),
        ))
    }

    fn default_again_fleet(
        self,
        previous: &G,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<G> {
        Some(G::from_fleet(previous.routing().refreshed_fleet(), aliases))
    }

    fn routing(self, generation: &G) -> Option<&RoutingSnapshot> {
        Some(generation.routing())
    }

    fn model(
        self,
        model_id: &str,
        members: Workers,
        build: impl FnOnce(Workers) -> RoutingSnapshot,
    ) -> G {
        G::from_model(model_id, build(members))
    }

    fn fleet(
        self,
        members: Workers,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
        build: impl FnOnce(Workers) -> RoutingSnapshot,
    ) -> G {
        G::from_fleet(build(members), aliases)
    }
}

/// Membership and its registration bindings always come from the same rows.
/// Only the publication boundary edits the two columns.
#[derive(Debug)]
pub(super) struct Projection<M> {
    members: M,
    dispatch: DispatchProjection,
}

pub(super) type PendingModel = Projection<Vec<Arc<dyn Worker>>>;

impl PendingModel {
    pub(super) fn empty<G: Generation>() -> Self {
        Self {
            members: Vec::new(),
            dispatch: DispatchProjection::new::<G>(),
        }
    }

    pub(super) fn from_generation<G: Generation>(previous: &G) -> Self {
        Self {
            members: previous.members().to_vec(),
            dispatch: DispatchProjection::from_generation(previous),
        }
    }

    pub(super) fn members(&self) -> &[Arc<dyn Worker>] {
        &self.members
    }

    pub(super) fn upsert(&mut self, registered: &RegisteredWorker) {
        self.remove(|member| member.url() == registered.worker.url());
        self.push(registered);
    }

    /// Append a registration known to be unique in this generation.
    pub(super) fn push(&mut self, registered: &RegisteredWorker) {
        self.dispatch.push_member(registered);
        self.members.push(Arc::clone(&registered.worker));
    }

    pub(super) fn remove(&mut self, matches: impl Fn(&Arc<dyn Worker>) -> bool) {
        if let Some(index) = self.members.iter().position(matches) {
            self.dispatch.remove_member(&self.members, index);
            self.members.remove(index);
        }
    }

    /// Retain staged edits until all builds succeed, including on unwind.
    pub(super) fn build<G: Generation>(&mut self, model_id: &str) -> Arc<G> {
        build_model(
            model_id,
            Arc::from(self.members.as_slice()),
            &mut self.dispatch,
        )
    }
}

impl Projection<Workers> {
    pub(super) fn unchanged<G: Generation>(previous: &G) -> Self {
        Self {
            members: Arc::clone(previous.members()),
            dispatch: DispatchProjection::from_generation(previous),
        }
    }

    pub(super) fn first<G: Generation>(row: &RegisteredWorker) -> Self {
        let mut dispatch = DispatchProjection::new::<G>();
        dispatch.push_member(row);
        Self {
            members: Arc::from([Arc::clone(&row.worker)]),
            dispatch,
        }
    }

    /// A model has at most one member per URL. Copy survivors once, in pool
    /// order, without first cloning the member being replaced or removed.
    pub(super) fn edit<'a, G: Generation>(
        previous: &'a G,
        remove: impl Fn(&Arc<dyn Worker>) -> bool,
        append: Option<&RegisteredWorker>,
    ) -> (Self, Option<&'a Arc<dyn Worker>>) {
        let old = previous.members();
        let at = old.iter().position(remove);
        if at.is_none() && append.is_none() {
            return (Self::unchanged(previous), None);
        }
        let mut dispatch = DispatchProjection::from_generation(previous);
        if let Some(index) = at {
            dispatch.remove_member(old, index);
        }
        if let Some(row) = append {
            dispatch.push_member(row);
        }
        let (before, tail) = old.split_at(at.unwrap_or(old.len()));
        let members = before
            .iter()
            .chain(tail.iter().skip(1))
            .chain(append.map(|row| &row.worker))
            .cloned()
            .collect();
        (Self { members, dispatch }, tail.first())
    }

    pub(super) fn members(&self) -> &[Arc<dyn Worker>] {
        &self.members
    }

    pub(super) fn fleet<G: Generation>(
        mut self,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> G {
        G::publication().fleet(self.members, aliases, |members| {
            RoutingSnapshot::of_fleet(members).with_dispatch(&mut self.dispatch)
        })
    }
}

impl<M: Into<Workers>> Projection<M> {
    pub(super) fn model<G: Generation>(mut self, id: &str) -> Arc<G> {
        build_model(id, self.members.into(), &mut self.dispatch)
    }
}

fn build_model<G: Generation>(
    id: &str,
    members: Workers,
    dispatch: &mut DispatchProjection,
) -> Arc<G> {
    Arc::new(G::publication().model(id, members, |members| {
        RoutingSnapshot::of(members).with_dispatch(dispatch)
    }))
}

impl<G: Generation> WorkerRegistry<G> {
    pub(super) fn fleet_members(&self) -> Projection<Workers> {
        let mut dispatch = DispatchProjection::new::<G>();
        let members = self
            .workers
            .iter()
            .filter(|entry| shadow_set(entry.worker.as_ref()).is_none())
            .map(|entry| {
                dispatch.push_member(entry.value());
                Arc::clone(&entry.worker)
            })
            .collect();
        Projection { members, dispatch }
    }
}
