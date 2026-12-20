//! A bound plugin as the framework's stages: a filter, a scorer and a
//! picker, each over a fallback stage where its host gave it one. The three
//! adapters of one profile share the bound plugin's decision (their
//! [`DecisionScope`]).
//! Of the scorers and pickers made through one binder the first forwards
//! the lifecycle, whichever profile binds it, and the others forward
//! nothing: an event reaches the plugin once at most through them. It
//! forwards the kinds of event the plugin's row lists and no other: a row
//! lists none by default, and a plugin whose row lists any has its scorer
//! and picker say they need the lifecycle's calls, forwarding or not. One
//! word it keeps from a plugin whose row lists signals: a load report told
//! to a stage whose fallback said it keeps reports, which is the fallback's
//! alone. The plugin outlives the adapter that forwards to it, so that
//! adapter answers the part that forwards as one that hears on
//! ([`Lifecycle::lasting_part`]): behind a later document that builds the
//! adapter anew, the plugin still hears the end of a lease it heard
//! issued where the new adapter forwards too, and the new adapter's
//! fallback hears none of that lease.
//! A scorer or picker answers whether it keeps reports as its fallback
//! answered where the adapter was made, and no where it has none: a
//! fallback's panic at that question passes through the adapter's `new`. A
//! fallback is asked with no scope of its own: the engine opens the scopes
//! of a profile's own stages, not a fallback's. Each adapter declares the
//! plugin's needs and its fallback's, so the profile's needs hold them
//! whichever stage the plugin is bound as.

use std::sync::Arc;

use super::config::Failure;
#[cfg(feature = "controller")]
use crate::document::spec::Digest;
use crate::{
    document::spec::Needs,
    engine::{
        decision::{Decision, Target, Targets},
        framework::{DecisionScope, Filter, Picker, Scorer, TieBand},
        view::{Candidate, Constraints, Phase, RequestFacts, WorkerId},
    },
    stages::{
        lifecycle::Lifecycle,
        pickers::Best,
        registry::{PluginHold, StageKind},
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

/// The stage takes its fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fallback;

/// A plugin bound to one profile, as its stage adapters read it: the decision
/// opened through [`DecisionScope`] answers all three stages. Of the scorers and
/// pickers made through one binder, one forwards the lifecycle: one `observe_`
/// call per event of a kind the plugin's row lists, none for another kind, none
/// for an issue whose pick names no prefill worker, and none for a load report
/// told to a stage whose fallback said, where the stage was made, that it keeps
/// reports. This crate's plugin kinds implement it and only these adapters call
/// it; it is public for their bounds and no public path names it.
pub trait BoundPlugin: DecisionScope + 'static {
    /// The plugin's name: the trace and a shed carry it as the stage.
    fn name(&self) -> &'static str;
    /// What a stage does when the plugin does not answer and the stage has
    /// no fallback.
    fn failure(&self) -> Failure;
    /// What the host must feed for the plugin's stages to mean anything.
    fn needs(&self) -> Needs;
    /// The kinds of lifecycle event the plugin's row lists: the adapter
    /// that forwards the lifecycle hands those and no other.
    fn observes(&self) -> EventSet;
    /// Claims the lifecycle for the adapter that asks, a scorer or a picker:
    /// `true` for the first of those made through one binder, so an event
    /// reaches the plugin once at most through them.
    fn take_observer(&self) -> bool;
    /// The profile binds the plugin as `stage`: an adapter says so when it
    /// is made. A kind asked stage by stage ignores it; a kind asked once
    /// per decision names its frame's stages from it.
    fn bound_to(&self, stage: Stage) {
        let _ = stage;
    }
    /// The filter's answer: `kept` keeps the positions the plugin kept.
    fn retain(&self, facts: &RequestFacts<'_>, kept: &mut Vec<u32>) -> Result<(), Fallback>;
    /// One row of the filter's answer.
    fn keep(&self, facts: &RequestFacts<'_>, position: u32) -> Result<bool, Fallback>;
    /// The scorer's answer. `out[i]` is the score of `kept[i]`. The result
    /// carries the plugin's tie band, or [`TieBand::NORMALIZED`] if the
    /// plugin left it unset.
    fn score(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        out: &mut [f32],
    ) -> Result<TieBand, Fallback>;
    /// The picker's answer over the survivors (`scores[i]` belongs to
    /// `kept[i]`): one surviving position.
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
/// ([`StageRegistry::plugin`](crate::stages::StageRegistry::plugin)). This
/// crate's plugin kinds implement it. It is public for the catalog's bound
/// and no public path names it.
pub trait Loaded: Send + Sync + 'static {
    /// What the plugin binds to one place of a profile.
    type Bound: BoundPlugin;
    /// The name the plugin was loaded under: a document names the plugin
    /// by it.
    fn name(&self) -> &'static str;
    /// The kinds of lifecycle event the plugin's row lists.
    fn observes(&self) -> EventSet;
    /// One engine build's hold on the plugin. Each call binds the plugin to
    /// one more place of the build's profiles, and the places of one build
    /// share one observer of the lifecycle.
    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<Self::Bound>>;
    /// Whether the plugin said, when it was loaded, that it serves a stage
    /// of `kind`. Validation refuses a document that names the plugin at a
    /// place of a kind it does not serve. A plugin kind whose plugins serve
    /// all three keeps this answer.
    fn serves(&self, kind: StageKind) -> bool {
        let _ = kind;
        true
    }
}

/// What a loaded plugin shows an operator of itself: the controller's
/// snapshot tells it, a row a plugin
/// ([`plugins::shown`](crate::plugins::shown)). Each kind of this crate
/// answers it off its own counters, by atomic reads alone: the read takes
/// no lock and waits for no decision. The counts are of the decisions
/// this process made.
#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Shown {
    /// The digest of the bytes the host handed at the load, and none of a
    /// kind that is handed no bytes.
    pub(crate) digest: Option<Digest>,
    /// What stands of the plugin now. Each kind says what it counts.
    pub(crate) instances: u32,
    /// Calls that trapped.
    pub(crate) traps: u64,
    /// The budget hits the plugin ran out of under its own bounds: the
    /// ones its breaker counts as failures.
    pub(crate) budget_hits: u64,
    /// Stages the plugin declined.
    pub(crate) declines: u64,
    /// Whether the plugin's breaker is open at the read.
    pub(crate) breaker_open: bool,
}

/// One engine build's hold on a loaded plugin, as the validator asks it for
/// the stage of a place: the adapters of this file over a binding of the
/// place's own, with no fallback stage, under the failure word the document
/// writes. Beside the binder stand whether the plugin's row lists a
/// lifecycle event, and the plugin's word on each kind of stage it serves.
pub(crate) struct BuildHold<B>(
    pub(crate) Box<dyn Fn() -> Arc<B>>,
    pub(crate) bool,
    pub(crate) Box<dyn Fn(StageKind) -> bool>,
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
        Box::new(PluginScorer::new((self.0)(), None))
    }

    fn picker(&self, failure: Failure) -> Box<dyn Picker> {
        Box::new(PluginPicker::new((self.0)(), None).failing(failure))
    }
}

/// What one adapter needs from the host: its plugin's declared needs and
/// its fallback's, since either answers the call. The same for each stage
/// kind: a plugin that reads the affinity facts as the filter alone or as
/// the picker alone is a reader as one that scores is.
fn stage_needs<B: BoundPlugin>(bound: &B, fallback: Option<Needs>) -> Needs {
    let own = bound.needs();
    fallback.map_or(own, |fallback| own.or(fallback))
}

/// What one scorer or picker forwards of the lifecycle to its plugin: the
/// kinds the plugin's row lists where the adapter is its binder's observer,
/// none where another adapter is. It is the part of the adapter that hears
/// for the plugin alone ([`Lifecycle::lasting_part`]): the plugin outlives the
/// adapter, and the adapter's fallback does not.
#[derive(Debug)]
struct Forwards<B> {
    bound: Arc<B>,
    /// The kinds of event the adapter forwards.
    observes: EventSet,
}

impl<B: BoundPlugin> Forwards<B> {
    /// Claims the lifecycle of `bound` for the adapter that asks.
    fn claimed(bound: &Arc<B>) -> Self {
        let observes = if bound.take_observer() {
            bound.observes()
        } else {
            EventSet::NONE
        };
        Self {
            bound: Arc::clone(bound),
            observes,
        }
    }
}

/// Whether the first target of `decision`'s pick names no worker. A
/// controller lends such a pick with one issue alone: that of a pair's
/// decode side it restored from a gateway's pages with the prefill ended
/// there, whose record names no prefill worker.
fn names_no_prefill(decision: &Decision) -> bool {
    let first = decision.pick().and_then(|pick| pick.targets.first());
    first.is_some_and(|first| first.id == WorkerId(0))
}

impl<B: BoundPlugin> Lifecycle for Forwards<B> {
    /// An issue whose pick names no prefill worker is not forwarded
    /// ([`names_no_prefill`]): no word of a plugin's contract reads such a
    /// target. The plugin still hears that side's dispatch and its end.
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
        if self.observes.contains(EventKind::Membership) {
            self.bound.observe_membership(change);
        }
    }

    fn on_signal(&self, signal: &Signal<'_>) {
        if self.observes.contains(EventKind::Signal) {
            self.bound.observe_signal(signal);
        }
    }

    fn hears(&self) -> EventSet {
        self.observes
    }
}

/// The plugin's `filter` stage. Without a fallback, a failure keeps every
/// row under `failure: open` and empties the pool under `closed`. A filter
/// is not a lifecycle stage of the framework (the engine forwards the
/// lifecycle to scorers and pickers), so a filter-only binding observes
/// nothing, whatever its row lists.
#[derive(Debug)]
pub struct PluginFilter<B> {
    bound: Arc<B>,
    fallback: Option<Box<dyn Filter>>,
    soft: bool,
    /// The failure word of a document that names the plugin, where one
    /// does: the plugin's row's own otherwise.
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

    /// The stage fails as `failure` says, whatever its plugin's row says.
    pub(crate) fn failing(mut self, failure: Failure) -> Self {
        self.failure = Some(failure);
        self
    }

    /// What the stage does where its plugin does not answer and it has no
    /// fallback: the word it was given, or its plugin's row's.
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

/// The plugin's `score` stage. Without a fallback, a failure writes a flat
/// score, which weighs nothing in the combination.
#[derive(Debug)]
pub struct PluginScorer<B> {
    bound: Arc<B>,
    fallback: Option<Box<dyn Scorer>>,
    /// What this adapter forwards to its plugin.
    forwards: Forwards<B>,
    /// Whether the fallback said it keeps load reports where this adapter
    /// was made ([`Lifecycle::keeps_loads`]).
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

/// The plugin's `pick` stage: the plugin names one surviving position, the
/// host ranks the alternates behind it by the combined scores. Without a
/// fallback, a failure or a declined pick ranks by the scores under
/// `failure: open` and declines (a shed naming the plugin) under `closed`.
#[derive(Debug)]
pub struct PluginPicker<B> {
    bound: Arc<B>,
    fallback: Option<Box<dyn Picker>>,
    /// What this adapter forwards to its plugin.
    forwards: Forwards<B>,
    /// Whether the fallback said it keeps load reports where this adapter
    /// was made ([`Lifecycle::keeps_loads`]).
    keeps: bool,
    /// The failure word of a document that names the plugin, where one
    /// does: the plugin's row's own otherwise.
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

    /// The stage fails as `failure` says, whatever its plugin's row says.
    pub(crate) fn failing(mut self, failure: Failure) -> Self {
        self.failure = Some(failure);
        self
    }

    /// What the stage does where its plugin does not answer and it has no
    /// fallback: the word it was given, or its plugin's row's.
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
                // A load report is the fallback's alone where the fallback
                // said it keeps reports: the engine lists this stage for
                // them on that word.
                let kept = self.keeps && matches!(signal, Signal::Load { .. });
                if !kept {
                    self.forwards.on_signal(signal);
                }
                if let Some(fallback) = &self.fallback {
                    fallback.on_signal(signal);
                }
            }

            // The fallback's answer, read once where this stage was made,
            // and no with no fallback: the engine lists no stage for a
            // plugin.
            fn keeps_loads(&self) -> bool {
                self.keeps
            }

            // A plugin that hears any event keeps state by it, whichever
            // adapter of the build forwards. One that hears none declares
            // no such need: its fallback's word stands.
            fn needs_lifecycle(&self) -> bool {
                !self.bound.observes().is_empty()
                    || self
                        .fallback
                        .as_ref()
                        .is_some_and(|fallback| fallback.needs_lifecycle())
            }

            // The events the plugin observes, and its fallback's.
            fn hears(&self) -> EventSet {
                let forwards = self.forwards.observes;
                self.fallback
                    .as_ref()
                    .map_or(forwards, |fallback| forwards.union(fallback.hears()))
            }

            // The part that forwards to the plugin, where this stage
            // forwards any kind: the plugin outlives the stage, and a
            // fallback does not.
            fn lasting_part(&self) -> Option<&dyn Lifecycle> {
                let part: &dyn Lifecycle = &self.forwards;
                (!self.forwards.observes.is_empty()).then_some(part)
            }
        }
    };
}

forward_lifecycle!(PluginScorer);
forward_lifecycle!(PluginPicker);

#[cfg(test)]
#[path = "../../../tests/unit/plugins/shared/stages/tests.rs"]
mod tests;
