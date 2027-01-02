//! A bound plugin as the framework's stages: a filter, a scorer and a picker, each over a fallback
//! stage where its host gave it one.

use std::sync::Arc;

use super::config::Failure;
#[cfg(feature = "controller")]
use crate::document::spec::Digest;
#[cfg(feature = "in-process")]
use crate::stages::registry::MembershipClaim;
use crate::{
    document::spec::Needs,
    engine::{
        decision::{Decision, Target, Targets},
        framework::{DecisionScope, Filter, Picker, Scorer, TieBand},
        view::{Candidate, Constraints, Phase, RequestFacts, WorkerId},
    },
    stages::{
        lifecycle::{EdgeRole, Forwarding, Lifecycle, PluginWalk},
        pickers::Best,
        registry::{ClaimTrack, PluginHold, StageKind},
    },
    tracking::lease::{
        EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal,
    },
};

/// The three stages a profile may bind a plugin as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Filter,
    Score,
    Pick,
}

/// The plugin gave no answer the stage can use, so the stage takes its fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fallback;

/// A plugin bound to one profile, as its stage adapters read it: the decision opened through
/// [`DecisionScope`] answers all three stages.
pub trait BoundPlugin: DecisionScope + 'static {
    /// The plugin's name: the trace and a shed carry it as the stage.
    fn name(&self) -> &'static str;
    /// What a stage does when the plugin does not answer and the stage has no fallback.
    fn failure(&self) -> Failure;
    /// What the host must feed for the plugin's stages to mean anything.
    fn needs(&self) -> Needs;
    /// The kinds of lifecycle event the plugin's row lists: the adapter that forwards the lifecycle
    /// hands those and no other.
    fn observes(&self) -> EventSet;
    /// Lease events whose payload carries prompt size on this transport.
    fn sized_lease_events(&self) -> EventSet {
        EventSet::LEASE
    }
    /// Whether any lease event this plugin observes carries the lease's prompt size.
    fn sizes_leases(&self) -> bool {
        self.needs().prompt_size && self.observes().intersects(self.sized_lease_events())
    }
    /// The same for every binding of one plugin, and distinct between the plugins of one build:
    /// a filter sizes leases only where a scorer or picker forwards them to this id.
    fn plugin_id(&self) -> usize;
    /// `true` for the first scorer or picker made through one binder, so an event reaches the
    /// plugin once at most through them.
    fn take_observer(&self) -> bool;
    /// The profile binds the plugin as `stage`: an adapter says so when it is made.
    fn bound_to(&self, stage: Stage) {
        let _ = stage;
    }
    /// The filter's answer: `kept` keeps the positions the plugin kept.
    fn retain(&self, facts: &RequestFacts<'_>, kept: &mut Vec<u32>) -> Result<(), Fallback>;
    /// Whether the plugin's filter keeps the row at `position`.
    fn keep(&self, facts: &RequestFacts<'_>, position: u32) -> Result<bool, Fallback>;
    /// The result carries the plugin's tie band, or [`TieBand::NORMALIZED`] if the plugin left it
    /// unset.
    fn score(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        out: &mut [f32],
    ) -> Result<TieBand, Fallback>;
    /// The picker's answer over the survivors (`scores[i]` belongs to `kept[i]`): one surviving
    /// position.
    fn pick(&self, facts: &RequestFacts<'_>, kept: &[u32], scores: &[f32])
        -> Result<u32, Fallback>;
    fn observe_issued(&self, lease: &Lease, decision: &Decision);
    fn observe_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    );
    fn observe_completed(&self, lease: &Lease, outcome: &Outcome);
    fn observe_released(&self, lease: &Lease, reason: ReleaseReason);
    fn observe_membership(&self, change: &Membership<'_>);
    fn observe_signal(&self, signal: &Signal<'_>);
}

/// A loaded plugin as a stage catalog takes it
/// ([`StageRegistry::plugin`](crate::stages::StageRegistry::plugin)).
pub trait Loaded: Send + Sync + 'static {
    /// What the plugin binds to one place of a profile.
    type Bound: BoundPlugin;
    /// The name the plugin was loaded under: a document names the plugin by it.
    fn name(&self) -> &'static str;
    /// The kinds of lifecycle event the plugin's row lists.
    fn observes(&self) -> EventSet;
    /// One engine build's hold on the plugin: each call of it makes a bound set for one profile.
    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<Self::Bound>>;
    /// Whether the plugin said, when it was loaded, that it serves a stage of `kind`.
    fn serves(&self, kind: StageKind) -> bool {
        let _ = kind;
        true
    }
}

#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Shown {
    pub(crate) digest: Option<Digest>,
    pub(crate) instances: u32,
    pub(crate) traps: u64,
    pub(crate) budget_hits: u64,
    pub(crate) declines: u64,
    pub(crate) breaker_open: bool,
}

pub(crate) struct BuildHold<B>(
    pub(crate) Box<dyn Fn() -> Arc<B>>,
    pub(crate) bool,
    pub(crate) Box<dyn Fn(StageKind) -> bool>,
    pub(crate) Option<Arc<ClaimTrack>>,
);

impl<B: BoundPlugin> PluginHold for BuildHold<B> {
    fn listens(&self) -> bool {
        self.1
    }

    fn serves(&self, kind: StageKind) -> bool {
        (self.2)(kind)
    }

    fn filter(&self, failure: Failure) -> Box<dyn Filter> {
        Box::new(PluginFilter::new((self.0)(), None).failing(failure))
    }

    fn scorer(&self) -> Box<dyn Scorer> {
        let mut stage = PluginScorer::new((self.0)(), None);
        stage.forwards.claim(self.3.as_deref());
        Box::new(stage)
    }

    fn picker(&self, failure: Failure) -> Box<dyn Picker> {
        let mut stage = PluginPicker::new((self.0)(), None).failing(failure);
        stage.forwards.claim(self.3.as_deref());
        Box::new(stage)
    }
}

fn stage_needs<B: BoundPlugin>(bound: &B, fallback: Option<Needs>) -> Needs {
    let own = bound.needs();
    fallback.map_or(own, |fallback| own.or(fallback))
}

#[derive(Debug)]
struct Forwards<B> {
    bound: Arc<B>,
    observes: EventSet,
    #[cfg(feature = "in-process")]
    membership: Option<MembershipClaim>,
}

impl<B: BoundPlugin> Forwards<B> {
    fn claimed(bound: &Arc<B>) -> Self {
        let observes = if bound.take_observer() {
            bound.observes()
        } else {
            EventSet::NONE
        };
        Self {
            bound: Arc::clone(bound),
            observes,
            #[cfg(feature = "in-process")]
            membership: None,
        }
    }

    #[cfg_attr(not(feature = "in-process"), expect(clippy::unused_self))]
    fn claim(&mut self, claims: Option<&ClaimTrack>) {
        #[cfg(feature = "in-process")]
        if let Some(claims) = claims.filter(|_| self.observes.contains(EventKind::Membership)) {
            self.membership = Some(claims.claim(self.bound.plugin_id()));
        }
        #[cfg(not(feature = "in-process"))]
        let _ = claims;
    }
}

/// Whether the first target of `decision`'s pick names no worker.
/// A controller lends such a pick with one issue alone: a pair's decode side restored from a
/// gateway's pages, whose record names no prefill worker.
fn names_no_prefill(decision: &Decision) -> bool {
    let first = decision.pick().and_then(|pick| pick.targets.first());
    first.is_some_and(|first| first.id == WorkerId(0))
}

impl<B: BoundPlugin> Lifecycle for Forwards<B> {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        if self.observes.contains(EventKind::Issued) && !names_no_prefill(decision) {
            self.bound.observe_issued(lease, decision);
        }
    }

    fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
        if self.observes.contains(EventKind::Dispatched) {
            self.bound
                .observe_dispatched(lease, target, side, since_micros);
        }
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        if self.observes.contains(EventKind::Completed) {
            self.bound.observe_completed(lease, outcome);
        }
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        if self.observes.contains(EventKind::Released) {
            self.bound.observe_released(lease, reason);
        }
    }

    fn on_membership(&self, change: &Membership<'_>) {
        if self.hears().contains(EventKind::Membership) {
            self.bound.observe_membership(change);
        }
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        if self.observes.contains(EventKind::Signal) {
            self.bound.observe_signal(signal);
        }
    }

    fn hears(&self) -> EventSet {
        #[cfg(feature = "in-process")]
        if self.membership.as_ref().is_some_and(|c| !c.is_owner()) {
            return self.observes.without(EventSet::of([EventKind::Membership]));
        }
        self.observes
    }

    fn stable_hears(&self) -> EventSet {
        self.observes
    }

    fn plugins_of(&self, mask: EventSet, walk: &mut PluginWalk) {
        walk.record(
            self,
            mask,
            self.bound.plugin_id(),
            self.observes,
            self.bound.sized_lease_events(),
            #[cfg(feature = "in-process")]
            self.membership.is_some(),
        );
    }
}

/// A filter is not a lifecycle stage of the framework, so a filter-only binding observes nothing,
/// whatever its row lists.
#[derive(Debug)]
pub struct PluginFilter<B> {
    bound: Arc<B>,
    fallback: Option<Box<dyn Filter>>,
    soft: bool,
    failure: Option<Failure>,
}

impl<B: BoundPlugin> PluginFilter<B> {
    pub fn new(bound: Arc<B>, fallback: Option<Box<dyn Filter>>) -> Self {
        bound.bound_to(Stage::Filter);
        Self {
            bound,
            fallback,
            soft: false,
            failure: None,
        }
    }

    /// A soft filter steps aside when it would empty the pool.
    pub fn soft(mut self, soft: bool) -> Self {
        self.soft = soft;
        self
    }

    pub(crate) fn failing(mut self, failure: Failure) -> Self {
        self.failure = Some(failure);
        self
    }

    fn failure(&self) -> Failure {
        self.failure.unwrap_or_else(|| self.bound.failure())
    }
}

impl<B: BoundPlugin> Filter for PluginFilter<B> {
    fn name(&self) -> &'static str {
        self.bound.name()
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, cx: &Constraints<'_>) -> bool {
        match self.bound.keep(facts, candidate.position) {
            Ok(keep) => keep,
            Err(Fallback) => match &self.fallback {
                Some(fallback) => fallback.keep(facts, candidate, cx),
                None => self.failure() == Failure::Open,
            },
        }
    }

    fn soft(&self) -> bool {
        self.soft
    }

    fn needs(&self) -> Needs {
        stage_needs(&*self.bound, self.fallback.as_ref().map(|f| f.needs()))
    }

    fn sizes_leases(&self) -> bool {
        self.fallback.as_deref().is_some_and(Filter::sizes_leases)
    }

    fn plugins_of(&self, visit: &mut dyn FnMut(usize, bool)) {
        visit(self.bound.plugin_id(), self.bound.sizes_leases());
        self.fallback.iter().for_each(|f| f.plugins_of(visit));
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        match self.bound.retain(facts, kept) {
            Ok(()) => {}
            Err(Fallback) => match &self.fallback {
                Some(fallback) => fallback.retain(facts, candidates, cx, kept),
                None => {
                    if self.failure() == Failure::Closed {
                        kept.clear();
                    }
                }
            },
        }
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self.bound.as_ref())
    }
}

/// The plugin's `score` stage.
#[derive(Debug)]
pub struct PluginScorer<B> {
    bound: Arc<B>,
    fallback: Option<Box<dyn Scorer>>,
    forwards: Forwards<B>,
    keeps: bool,
}

impl<B: BoundPlugin> PluginScorer<B> {
    pub fn new(bound: Arc<B>, fallback: Option<Box<dyn Scorer>>) -> Self {
        // Ahead of the two words the plugin is told below: a fallback
        // whose answer panics leaves its lifecycle unclaimed.
        let keeps = fallback
            .as_ref()
            .is_some_and(|fallback| fallback.keeps_loads());
        bound.bound_to(Stage::Score);
        let forwards = Forwards::claimed(&bound);
        Self {
            bound,
            fallback,
            forwards,
            keeps,
        }
    }
}

impl<B: BoundPlugin> Scorer for PluginScorer<B> {
    fn name(&self) -> &'static str {
        self.bound.name()
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        match self.bound.score(facts, kept, out) {
            Ok(band) => band,
            Err(Fallback) => match &self.fallback {
                Some(fallback) => fallback.score(facts, candidates, kept, out),
                None => {
                    out.fill(0.0);
                    TieBand::NORMALIZED
                }
            },
        }
    }

    fn needs(&self) -> Needs {
        stage_needs(&*self.bound, self.fallback.as_ref().map(|f| f.needs()))
    }

    fn sizes_leases(&self) -> bool {
        self.bound.sizes_leases() || self.fallback.as_deref().is_some_and(Scorer::sizes_leases)
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self.bound.as_ref())
    }

    fn orders_by_its_rows(&self) -> bool {
        self.fallback
            .as_ref()
            .is_some_and(|fallback| fallback.orders_by_its_rows())
    }

    fn orders_by_its_rows_at(&self, phase: Phase) -> bool {
        self.fallback
            .as_ref()
            .is_some_and(|fallback| fallback.orders_by_its_rows_at(phase))
    }

    fn reads_session_pins(&self) -> bool {
        self.fallback
            .as_ref()
            .is_some_and(|fallback| fallback.reads_session_pins())
    }
}

/// The plugin's `pick` stage: the plugin names one surviving position, the host ranks the
/// alternates behind it by the combined scores.
#[derive(Debug)]
pub struct PluginPicker<B> {
    bound: Arc<B>,
    fallback: Option<Box<dyn Picker>>,
    forwards: Forwards<B>,
    keeps: bool,
    failure: Option<Failure>,
}

impl<B: BoundPlugin> PluginPicker<B> {
    pub fn new(bound: Arc<B>, fallback: Option<Box<dyn Picker>>) -> Self {
        // Ahead of the two words the plugin is told below: a fallback
        // whose answer panics leaves its lifecycle unclaimed.
        let keeps = fallback
            .as_ref()
            .is_some_and(|fallback| fallback.keeps_loads());
        bound.bound_to(Stage::Pick);
        let forwards = Forwards::claimed(&bound);
        Self {
            bound,
            fallback,
            forwards,
            keeps,
            failure: None,
        }
    }

    pub(crate) fn failing(mut self, failure: Failure) -> Self {
        self.failure = Some(failure);
        self
    }

    fn failure(&self) -> Failure {
        self.failure.unwrap_or_else(|| self.bound.failure())
    }
}

impl<B: BoundPlugin> Picker for PluginPicker<B> {
    fn name(&self) -> &'static str {
        self.bound.name()
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        if let Ok(position) = self.bound.pick(facts, kept, scores) {
            if let Some(c) = candidates.get(position as usize) {
                let lead = Target {
                    position: c.position,
                    id: c.id,
                    dp_rank: c.dp_rank,
                    pair: None,
                };
                let mut ranked = Targets::new();
                Best.pick(facts, candidates, kept, scores, band, &mut ranked);
                out.push(lead);
                // By position: the rows of one worker's ranks share its id.
                for alternate in ranked.iter().filter(|t| t.position != lead.position) {
                    out.push(*alternate);
                }
                return;
            }
        }
        match &self.fallback {
            Some(fallback) => fallback.pick(facts, candidates, kept, scores, band, out),
            None => {
                if self.failure() == Failure::Open {
                    Best.pick(facts, candidates, kept, scores, band, out);
                }
            }
        }
    }

    fn needs(&self) -> Needs {
        stage_needs(&*self.bound, self.fallback.as_ref().map(|f| f.needs()))
    }

    fn sizes_leases(&self) -> bool {
        self.bound.sizes_leases() || self.fallback.as_deref().is_some_and(Picker::sizes_leases)
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self.bound.as_ref())
    }
}

macro_rules! forward_lifecycle {
    ($ty:ident) => {
        impl<B: BoundPlugin> Lifecycle for $ty<B> {
            fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
                self.forwards.on_decision_issued(lease, decision);
                if let Some(fallback) = &self.fallback {
                    fallback.on_decision_issued(lease, decision);
                }
            }

            fn on_dispatched(
                &self,
                lease: &Lease,
                target: &Target,
                side: Side,
                since_decision_micros: u32,
            ) {
                self.forwards
                    .on_dispatched(lease, target, side, since_decision_micros);
                if let Some(fallback) = &self.fallback {
                    fallback.on_dispatched(lease, target, side, since_decision_micros);
                }
            }

            fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
                self.forwards.on_completed(lease, outcome);
                if let Some(fallback) = &self.fallback {
                    fallback.on_completed(lease, outcome);
                }
            }

            fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
                self.forwards.on_released(lease, reason);
                if let Some(fallback) = &self.fallback {
                    fallback.on_released(lease, reason);
                }
            }

            fn on_membership(&self, change: &Membership<'_>) {
                self.forwards.on_membership(change);
                if let Some(fallback) = &self.fallback {
                    fallback.on_membership(change);
                }
            }

            fn on_signal(&self, signal: &Signal<'_>) {
                // A load report is the fallback's alone where the fallback said it keeps reports:
                // the engine lists this stage for them on that word.
                let kept = self.keeps && matches!(signal, Signal::Load { .. });
                if !kept {
                    self.forwards.on_signal(signal);
                }
                if let Some(fallback) = &self.fallback {
                    fallback.on_signal(signal);
                }
            }

            fn keeps_loads(&self) -> bool {
                self.keeps
            }

            fn needs_lifecycle(&self) -> bool {
                !self.bound.observes().is_empty()
                    || self
                        .fallback
                        .as_ref()
                        .is_some_and(|fallback| fallback.needs_lifecycle())
            }

            fn hears(&self) -> EventSet {
                let forwards = self.forwards.hears();
                self.fallback
                    .as_ref()
                    .map_or(forwards, |fallback| forwards.union(fallback.hears()))
            }

            fn stable_hears(&self) -> EventSet {
                let forwards = self.forwards.observes;
                self.fallback
                    .as_ref()
                    .map_or(forwards, |fallback| forwards.union(fallback.stable_hears()))
            }

            fn retire_claim(&self) {
                #[cfg(feature = "in-process")]
                if let Some(claim) = &self.forwards.membership {
                    claim.retire();
                }
            }

            // The plugin outlives the stage, and a fallback does not.
            fn lasting_part(&self) -> Option<&dyn Lifecycle> {
                let part: &dyn Lifecycle = &self.forwards;
                (!self.forwards.observes.is_empty()).then_some(part)
            }

            fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
                to.stage(self, EventSet::ALL);
            }

            fn plugins_of(&self, mask: EventSet, walk: &mut PluginWalk) {
                if let Some((idx, fresh)) =
                    walk.adapter(self, mask, self.bound.plugin_id(), self.keeps)
                {
                    walk.step(idx, EdgeRole::PRIMARY, fresh, &self.forwards);
                    if let Some(fallback) = &self.fallback {
                        walk.step(idx, EdgeRole::FALLBACK, fresh, fallback);
                    }
                }
            }
        }
    };
}

forward_lifecycle!(PluginScorer);
forward_lifecycle!(PluginPicker);

#[cfg(test)]
#[path = "../../../tests/unit/plugins/shared/stages/tests.rs"]
mod tests;
