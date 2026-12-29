use std::sync::Arc;

use super::{
    dispatch::DispatchProjection, Generation, PublishedModelAlias, RegisteredWorker,
    RoutingSnapshot, Worker, WorkerRegistry,
};

type Workers = Arc<[Arc<dyn Worker>]>;

mod sealed {
    pub trait Sealed<G> {}
}

/// Controls generation construction under the lock rules of [`Generation::of`].
/// Routing hosts implement [`RoutedGeneration`] and return [`Routed`] from [`Generation::publication`].
pub trait Publication<G: Generation>: sealed::Sealed<G> {
    /// Initialize registration and projection state only for hosts that publish routing pools.
    fn on_routed<T: Default>(self, init: impl FnOnce() -> T) -> T;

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
    fn on_routed<T: Default>(self, _: impl FnOnce() -> T) -> T {
        T::default()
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
    fn on_routed<T: Default>(self, init: impl FnOnce() -> T) -> T {
        init()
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

/// Staged edits must survive a failed generation build. The members and their bindings are
/// seeded from one generation and are only discarded after every pending model has built.
#[derive(Debug)]
pub(super) struct PendingModel {
    members: Vec<Arc<dyn Worker>>,
    dispatch: DispatchProjection,
}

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
        let worker = &registered.worker;
        self.remove(|member| member.url() == worker.url());
        self.dispatch.push_member(registered);
        self.members.push(Arc::clone(worker));
    }

    pub(super) fn build<G: Generation>(&mut self, model_id: &str) -> Arc<G> {
        WorkerRegistry::<G>::model_value(
            model_id,
            Arc::from(self.members.as_slice()),
            &mut self.dispatch,
        )
    }

    pub(super) fn remove(&mut self, matches: impl Fn(&Arc<dyn Worker>) -> bool) {
        // The model index has at most one worker per URL.
        if let Some(index) = self.members.iter().position(matches) {
            self.dispatch.remove_member(&self.members, index);
            self.members.remove(index);
        }
    }
}
