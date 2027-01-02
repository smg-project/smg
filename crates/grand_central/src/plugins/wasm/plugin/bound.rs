//! This file is a child of the plugin's module on purpose: it reads the plugin's private items. Do
//! not widen them to move it out.

use std::{
    cell::{RefCell, RefMut},
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use thread_local::ThreadLocal;
use wasmtime::component::ResourceAny;

use super::{
    super::{
        bindings::wit,
        config::{EventSet, Failure},
        view::{self as marshal, TooLong},
    },
    bump, thread_cpu_micros, Call, Exports, Fault, Frame, Instance, LoadError, OwnTime, Plugin,
    DESTRUCTOR_BOUND_MICROS, DESTRUCTOR_FRAME_MICROS, INIT_FRAME_MICROS,
};
#[cfg(feature = "controller")]
use crate::plugins::shared::Shown;
use crate::{
    document::spec::Needs,
    engine::{
        decision::{Decision, Target, MAX_TARGETS},
        framework::{self, DecisionScope, TieBand},
        view::{Candidate, Phase, PoolFacts, RequestFacts},
    },
    plugins::shared::{BoundPlugin, Budget, Fallback, HalfOpen, HeaderSet, Loaded},
    tracking::lease::{Lease, Membership, Outcome, ReleaseReason, Side, Signal},
    Draw,
};

struct Open {
    resource: Option<ResourceAny>,
    generation: u64,
    is_open: bool,
    decision: u64,
    bypass: bool,
    count: u32,
    frame_fuel: u64,
    frame_micros: u32,
    now: u64,
    draw: Draw,
    filter_declined: bool,
    score_declined: bool,
    mask: Vec<u64>,
    mask_set: bool,
    scores: Vec<f32>,
    band: Option<f32>,
    scores_set: bool,
    scores_in: Vec<f32>,
}

impl Default for Open {
    fn default() -> Self {
        Self {
            resource: None,
            is_open: false,
            decision: 0,
            bypass: false,
            count: 0,
            generation: 0,
            frame_fuel: 0,
            frame_micros: 0,
            now: 0,
            draw: Draw::new(0),
            filter_declined: false,
            score_declined: false,
            mask: Vec::new(),
            mask_set: false,
            scores: Vec::new(),
            band: None,
            scores_set: false,
            scores_in: Vec::new(),
        }
    }
}

impl Open {
    fn reset(&mut self) {
        self.resource = None;
        self.is_open = false;
        self.decision = 0;
        self.bypass = false;
        self.count = 0;
        self.generation = 0;
        self.frame_fuel = 0;
        self.frame_micros = 0;
        self.now = 0;
        self.filter_declined = false;
        self.score_declined = false;
        self.mask.clear();
        self.mask_set = false;
        self.scores.clear();
        self.band = None;
        self.scores_set = false;
    }

    fn frame<'a>(&'a mut self, budget: &'a mut Budget, fuel_per_micro: u64) -> Frame<'a> {
        Frame {
            cap: self.frame_fuel,
            budget,
            fuel_per_micro,
            frame_micros: self.frame_micros,
            now: Some(self.now),
            draw: Some(&mut self.draw),
            quiet: false,
            decision: self.decision,
        }
    }

    /// A store that made the resource may be gone; a rebuilt instance would refuse the handle.
    fn live(&self, slot: Option<&Instance>) -> Result<ResourceAny, Fallback> {
        if self.bypass || slot.is_none_or(|i| i.generation != self.generation) {
            return Err(Fallback);
        }
        self.resource.ok_or(Fallback)
    }

    fn invalid(&mut self, plugin: &Plugin, instance: &mut Option<Instance>) -> Fallback {
        plugin.fault(instance, Fault::Invalid);
        self.bypass = true;
        self.resource = None;
        Fallback
    }

    fn answered<T>(&mut self, call: Call<T>) -> Result<T, Fallback> {
        match call {
            Call::Answered(value) => Ok(value),
            Call::Declined => Err(Fallback),
            Call::BudgetGone => {
                self.bypass = true;
                Err(Fallback)
            }
            Call::Failed => {
                self.bypass = true;
                self.resource = None;
                Err(Fallback)
            }
        }
    }
}

/// One open decision per phase: the pair plan opens the prefill and decode sides of one decision,
/// and a binding may name one profile for both, so a bound set keeps them apart by phase.
#[derive(Default)]
struct Opens([Open; 4]);

/// One engine build's hold on a plugin.
#[derive(Debug)]
pub struct Binder {
    pub(super) plugin: Arc<Plugin>,
    pub(super) observer_taken: Arc<AtomicBool>,
}

impl Binder {
    pub fn bind(&self) -> Arc<PluginBinding> {
        Arc::new(PluginBinding {
            plugin: Arc::clone(&self.plugin),
            opens: ThreadLocal::new(),
            observer_taken: Arc::clone(&self.observer_taken),
        })
    }
}

impl Loaded for Plugin {
    type Bound = PluginBinding;

    fn name(&self) -> &'static str {
        self.name
    }

    fn observes(&self) -> EventSet {
        Plugin::observes(self)
    }

    fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<PluginBinding>> {
        let binder = self.binder();
        Box::new(move || binder.bind())
    }

    fn exposed_headers(&self) -> HeaderSet {
        self.exposure.headers
    }
}

#[cfg(feature = "controller")]
impl Plugin {
    pub(crate) fn shown(&self) -> Shown {
        let stats = self.stats();
        Shown {
            digest: Some(self.digest),
            instances: u32::try_from(self.standing.load(Ordering::Relaxed)).unwrap_or(u32::MAX),
            traps: stats.traps,
            budget_hits: stats.budget_gone.saturating_add(stats.fuel_exhausted),
            declines: stats.declined,
            breaker_open: self.breaker.is_open(self.runtime.now_micros()),
        }
    }
}

/// A plugin bound to one profile: the profile's three stage adapters share it, so one decision
/// constructs one `decision` resource per phase whichever stages the profile asks of the plugin.
pub struct PluginBinding {
    plugin: Arc<Plugin>,
    opens: ThreadLocal<RefCell<Opens>>,
    observer_taken: Arc<AtomicBool>,
}

impl fmt::Debug for PluginBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginBinding")
            .field("plugin", &self.plugin.name)
            .finish_non_exhaustive()
    }
}

impl PluginBinding {
    pub fn plugin(&self) -> &Arc<Plugin> {
        &self.plugin
    }

    fn state(&self, phase: Phase) -> RefMut<'_, Open> {
        RefMut::map(self.opens.get_or_default().borrow_mut(), |opens| {
            &mut opens.0[framework::slot(phase)]
        })
    }

    pub(crate) fn open(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        pool: &PoolFacts<'_>,
    ) {
        let mut open = self.state(facts.phase);
        if open.is_open {
            return;
        }
        open.reset();
        open.is_open = true;
        open.count = u32::try_from(candidates.len()).unwrap_or(u32::MAX);
        let plugin = &self.plugin;
        let frame = plugin.frame;
        open.frame_fuel = frame.fuel_for(facts.budget_micros);
        open.frame_micros = frame.frame_micros(facts.budget_micros);
        open.now = facts.now_micros;
        open.draw = Draw::new(facts.seed);
        let mut on_thread = plugin.runtime.decisions.on_this_thread();
        let decision = on_thread.open(facts.budget_micros);
        open.decision = decision;
        let budget = &mut *on_thread;
        if plugin.note_open(decision) {
            // The plugin already failed this decision (the other side of a pair, another
            // binding): its part is over, with no call, no `init` and no second count.
            open.bypass = true;
            return;
        }
        let now = plugin.runtime.now_micros();
        if plugin.breaker.is_open(now) {
            bump(&plugin.tally.bypassed);
            open.bypass = true;
            return;
        }
        if open.frame_fuel == 0 {
            bump(&plugin.tally.budget_gone);
            plugin.fail(now);
            open.bypass = true;
            return;
        }
        if budget.is_spent() {
            // An earlier open of this decision spent the remainder: the breaker is untouched.
            bump(&plugin.tally.budget_spent);
            open.bypass = true;
            return;
        }
        let working = plugin.working();
        plugin.lend(working, decision);
        let mut guard = working.slot.borrow_mut();
        if guard.is_none() {
            if plugin.emptied.get_or_default().get() {
                // An earlier open or call of this decision dropped the instance: the plugin's
                // part in the decision is over, and the slot is the close's to rebuild.
                open.bypass = true;
                return;
            }
            if let Some(instance) = plugin.adopt() {
                plugin.seat(&mut guard, instance);
            }
        }
        if guard.is_none() {
            // `init` is charged the larger of its fuel at the calibration and its elapsed time; no
            // tick watches it, so an armed thread reads its CPU clock around it.
            let fuel_per_micro = frame.fuel_per_micro.max(1);
            let init_fuel = plugin.init_fuel();
            let (granted, _) = budget.grant_call(init_fuel, INIT_FRAME_MICROS, fuel_per_micro);
            let watched = plugin.runtime.thread_clock;
            let start = if watched && plugin.armed() {
                thread_cpu_micros()
            } else {
                None
            };
            let started = Instant::now();
            let (made, used) = plugin.instantiate_metered(granted);
            let elapsed = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            let fuel_micros = used.div_ceil(fuel_per_micro);
            let charged = fuel_micros.max(elapsed);
            let own = match start.and_then(|start| Some(thread_cpu_micros()?.saturating_sub(start)))
            {
                Some(had) => OwnTime::read(fuel_micros, had, charged),
                None => OwnTime::unread(watched, fuel_micros, charged),
            };
            // Drawn before the three ends, however `init` ended: the clamp's end asks what is left.
            budget.draw(charged);
            match made {
                Ok(instance) => {
                    bump(&plugin.tally.lazy_instantiations);
                    plugin.note_init(decision, own);
                    plugin.seat(&mut guard, instance);
                }
                Err(LoadError::Trap { .. }) if granted < init_fuel && budget.is_spent() => {
                    // The clamp to the remainder ended `init`: a spent budget, not a breaker
                    // failure (the breaker judges `init` under its own frame).
                    plugin.note_init(decision, own);
                    bump(&plugin.tally.budget_spent);
                    plugin.emptied.get_or_default().set(true);
                    open.bypass = true;
                    return;
                }
                Err(_) => {
                    plugin.note_init(decision, own);
                    plugin.fail(now);
                    open.bypass = true;
                    return;
                }
            }
        }
        if plugin.feed.is_some() && plugin.heard_in.get_or_default().replace(decision) != decision {
            plugin.catch_up(&mut guard);
            if guard.is_none() {
                open.bypass = true;
                return;
            }
        }
        if let Some(inst) = guard.as_mut() {
            match &inst.exports {
                Exports::Record(_) => inst.records.fill(facts, candidates, pool),
                Exports::Packed(_) => {
                    let filled =
                        inst.packed
                            .fill(facts, candidates, pool, &plugin.exposure, plugin.needs);
                    if filled == Err(TooLong) {
                        bump(&plugin.tally.too_long);
                        open.bypass = true;
                        return;
                    }
                }
            }
        }
        let count = open.count;
        let exposure = &plugin.exposure;
        let needs = plugin.needs;
        let frame = open.frame(budget, frame.fuel_per_micro);
        let constructed = plugin.call(&mut guard, frame, |inst| {
            let result = match &inst.exports {
                Exports::Record(b) => {
                    let headers = marshal::headers(facts, exposure);
                    let request =
                        marshal::request(facts, exposure, needs, &inst.records.tried, &headers);
                    let pool = marshal::pool(pool, &inst.records.zones);
                    b.smg_policy_plugin().decision().call_constructor(
                        &mut inst.store,
                        request,
                        &inst.records.candidates,
                        pool,
                    )
                }
                Exports::Packed(b) => b.smg_policy_plugin_packed().decision().call_constructor(
                    &mut inst.store,
                    &inst.packed.request,
                    &inst.packed.candidates,
                    count,
                    &inst.packed.pool,
                ),
            };
            result.map(Ok)
        });
        match constructed {
            Call::Answered(resource) => {
                open.resource = Some(resource);
                open.generation = guard.as_ref().map_or(0, |i| i.generation);
            }
            Call::Declined | Call::Failed | Call::BudgetGone => open.bypass = true,
        }
    }

    /// The scope is closed before the first destructor runs, so the thread's next decision opens as
    /// its own whatever a destructor does under the host's code.
    pub(crate) fn close(&self) {
        /// If the walk does not return, the slot marked for rebuild is forgotten: the next decision
        /// finds a cold slot, not one its own calls emptied.
        struct Walk<'a> {
            plugin: &'a Plugin,
            returned: bool,
        }
        impl Drop for Walk<'_> {
            fn drop(&mut self) {
                if !self.returned {
                    self.plugin.emptied.get_or_default().set(false);
                }
            }
        }
        let plugin = &self.plugin;
        let mut opens = self.opens.get_or_default().borrow_mut();
        let mut on_thread = plugin.runtime.decisions.on_this_thread();
        let mut closing = 0u8;
        for (phase, open) in opens.0.iter_mut().enumerate() {
            if open.is_open {
                open.is_open = false;
                on_thread.close();
                closing |= 1 << phase;
            }
        }
        let mut walk = Walk {
            plugin: self.plugin.as_ref(),
            returned: false,
        };
        let mut decision = 0;
        let mut last = false;
        while closing != 0 {
            let open = &mut opens.0[closing.trailing_zeros() as usize];
            closing &= closing - 1;
            if let Some(resource) = open.resource.take() {
                let mut guard = plugin.slot().borrow_mut();
                let same_store = guard
                    .as_ref()
                    .is_some_and(|i| i.generation == open.generation);
                if same_store {
                    let mut alone = Budget::alone(DESTRUCTOR_BOUND_MICROS);
                    let frame = Frame {
                        cap: plugin.frame.fuel_of(DESTRUCTOR_FRAME_MICROS),
                        budget: &mut alone,
                        fuel_per_micro: plugin.frame.fuel_per_micro,
                        frame_micros: DESTRUCTOR_BOUND_MICROS,
                        now: Some(open.now),
                        draw: Some(&mut open.draw),
                        quiet: true,
                        decision: 0,
                    };
                    let _ = plugin.call(&mut guard, frame, |inst| {
                        resource.resource_drop(&mut inst.store).map(Ok)
                    });
                }
            }
            decision = open.decision;
            open.reset();
            last = plugin.note_close(decision, &on_thread);
        }
        walk.returned = true;
        let emptied = plugin.emptied.get_or_default().replace(false);
        // A shadow run's request waits behind this close, so there the rebuild runs only where
        // the decision still holds `init`'s whole frame.
        let rebuilds = emptied
            && (!framework::ShadowRun::on_this_thread() || on_thread.take_whole(INIT_FRAME_MICROS));
        drop(on_thread);
        if rebuilds {
            let now = plugin.runtime.now_micros();
            if !plugin.breaker.is_open(now) {
                let mut guard = plugin.slot().borrow_mut();
                if guard.is_none() {
                    match plugin.instantiate(plugin.init_fuel()) {
                        Ok(instance) => {
                            bump(&plugin.tally.lazy_instantiations);
                            plugin.seat(&mut guard, instance);
                        }
                        Err(error) => {
                            tracing::warn!(plugin = plugin.name, %error, "the rebuild of a dropped instance failed");
                            // One failure a decision: a rebuild failing after the fault that
                            // emptied the slot was counted is not a second one.
                            if !plugin.failed_in(decision) {
                                plugin.report(now);
                            }
                        }
                    }
                }
            }
        }
        if last {
            plugin.rest_here();
        }
    }

    fn ask<T>(
        &self,
        open: &mut Open,
        call: impl FnOnce(&mut Instance, ResourceAny) -> wasmtime::Result<Result<T, wit::Decline>>,
    ) -> Result<(Call<T>, RefMut<'_, Option<Instance>>), Fallback> {
        let plugin = &self.plugin;
        let mut guard = plugin.slot().borrow_mut();
        let resource = open.live(guard.as_ref())?;
        let mut on_thread = plugin.runtime.decisions.on_this_thread();
        let frame = open.frame(&mut on_thread, plugin.frame.fuel_per_micro);
        let answer = plugin.call(&mut guard, frame, |inst| call(inst, resource));
        Ok((answer, guard))
    }

    fn ensure_mask(&self, open: &mut Open) -> Result<(), Fallback> {
        if open.mask_set {
            return Ok(());
        }
        if open.filter_declined {
            return Err(Fallback);
        }
        let count = open.count;
        let (answer, mut guard) = self.ask(open, |inst, resource| match &inst.exports {
            Exports::Record(b) => b
                .smg_policy_plugin()
                .decision()
                .call_filter(&mut inst.store, resource),
            Exports::Packed(b) => b
                .smg_policy_plugin_packed()
                .decision()
                .call_filter(&mut inst.store, resource),
        })?;
        open.filter_declined = matches!(answer, Call::Declined);
        let positions = open.answered(answer)?;
        open.mask.clear();
        open.mask.resize((count as usize).div_ceil(64), 0);
        for &p in &positions {
            if p >= count || bit(&open.mask, p) {
                return Err(open.invalid(&self.plugin, &mut guard));
            }
            open.mask[(p / 64) as usize] |= 1 << (p % 64);
        }
        open.mask_set = true;
        Ok(())
    }
}

impl BoundPlugin for PluginBinding {
    fn name(&self) -> &'static str {
        self.plugin.name()
    }

    fn failure(&self) -> Failure {
        self.plugin.failure()
    }

    fn needs(&self) -> Needs {
        self.plugin.needs()
    }

    fn observes(&self) -> EventSet {
        self.plugin.observes()
    }

    fn plugin_id(&self) -> usize {
        Arc::as_ptr(&self.plugin) as usize
    }

    /// Only the first scorer or picker adapter made from any bound set of the binder forwards the
    /// lifecycle, so an event reaches the plugin once at most (see [`Binder`]).
    fn take_observer(&self) -> bool {
        !self.observer_taken.swap(true, Ordering::Relaxed)
    }

    fn retain(&self, facts: &RequestFacts<'_>, kept: &mut Vec<u32>) -> Result<(), Fallback> {
        let mut open = self.state(facts.phase);
        self.ensure_mask(&mut open)?;
        kept.retain(|&i| bit(&open.mask, i));
        Ok(())
    }

    fn keep(&self, facts: &RequestFacts<'_>, position: u32) -> Result<bool, Fallback> {
        let mut open = self.state(facts.phase);
        self.ensure_mask(&mut open)?;
        Ok(bit(&open.mask, position))
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        out: &mut [f32],
    ) -> Result<TieBand, Fallback> {
        let mut open = self.state(facts.phase);
        if !open.scores_set {
            if open.score_declined {
                return Err(Fallback);
            }
            let count = open.count;
            let (answer, mut guard) =
                self.ask(&mut open, |inst, resource| match &inst.exports {
                    Exports::Record(b) => b
                        .smg_policy_plugin()
                        .decision()
                        .call_score(&mut inst.store, resource),
                    Exports::Packed(b) => b
                        .smg_policy_plugin_packed()
                        .decision()
                        .call_score(&mut inst.store, resource),
                })?;
            open.score_declined = matches!(answer, Call::Declined);
            let wit::ScoreAnswer {
                mut scores,
                tie_band,
            } = open.answered(answer)?;
            if scores.len() != count as usize || scores.iter().any(|s| !s.is_finite()) {
                return Err(open.invalid(&self.plugin, &mut guard));
            }
            if let Some(band) = tie_band {
                if !(0.0..=1.0).contains(&band) {
                    return Err(open.invalid(&self.plugin, &mut guard));
                }
                open.band = Some(band);
            }
            for s in &mut scores {
                *s = s.clamp(0.0, 1.0);
            }
            open.scores = scores;
            open.scores_set = true;
        }
        for (o, &i) in out.iter_mut().zip(kept) {
            *o = open.scores.get(i as usize).copied().unwrap_or(0.0);
        }
        Ok(open.band.map_or(TieBand::NORMALIZED, TieBand))
    }

    /// The guest sees one score per candidate, `-1.0` on a row the filters dropped; a `none` is the
    /// pick's decline.
    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        kept: &[u32],
        scores: &[f32],
    ) -> Result<u32, Fallback> {
        let mut open = self.state(facts.phase);
        let count = open.count;
        if open.bypass {
            return Err(Fallback);
        }
        let mut scores_in = std::mem::take(&mut open.scores_in);
        scores_in.clear();
        scores_in.resize(count as usize, -1.0);
        for (&i, &s) in kept.iter().zip(scores) {
            if let Some(slot) = scores_in.get_mut(i as usize) {
                *slot = s.max(0.0);
            }
        }
        let asked = self.ask(&mut open, |inst, resource| {
            let picked = match &inst.exports {
                Exports::Record(b) => b.smg_policy_plugin().decision().call_pick(
                    &mut inst.store,
                    resource,
                    &scores_in,
                ),
                Exports::Packed(b) => b.smg_policy_plugin_packed().decision().call_pick(
                    &mut inst.store,
                    resource,
                    &scores_in,
                ),
            };
            picked.map(|answer| match answer {
                Ok(Some(position)) => Ok(position),
                Ok(None) => Err(wit::Decline::NotApplicable),
                Err(decline) => Err(decline),
            })
        });
        let (answer, mut guard) = match asked {
            Ok(asked) => asked,
            Err(fallback) => {
                open.scores_in = scores_in;
                return Err(fallback);
            }
        };
        let within = match &answer {
            Call::Answered(p) => scores_in.get(*p as usize).is_some_and(|s| *s >= 0.0),
            _ => true,
        };
        open.scores_in = scores_in;
        let picked = open.answered(answer)?;
        if !within {
            return Err(open.invalid(&self.plugin, &mut guard));
        }
        Ok(picked)
    }

    fn observe_issued(&self, lease: &Lease, decision: &Decision) {
        let mut targets: [wit::Target; MAX_TARGETS] = std::array::from_fn(|_| wit::Target {
            id: 0,
            dp_rank: 0,
            pair: None,
        });
        let n = marshal::targets(decision, &mut targets);
        self.plugin.observe(wit::LifecycleEvent::Issued((
            marshal::lease(lease, &self.plugin.exposure),
            &targets[..n],
        )));
    }

    fn observe_dispatched(
        &self,
        lease: &Lease,
        target: &Target,
        side: Side,
        since_decision_micros: u32,
    ) {
        self.plugin
            .observe(wit::LifecycleEvent::Dispatched(wit::Dispatched {
                lease: marshal::lease(lease, &self.plugin.exposure),
                target: marshal::target(target),
                side: marshal::side(side),
                since_decision_micros,
            }));
    }

    fn observe_completed(&self, lease: &Lease, outcome: &Outcome) {
        self.plugin
            .observe(wit::LifecycleEvent::Completed(marshal::completed(
                lease,
                outcome,
                &self.plugin.exposure,
            )));
    }

    fn observe_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.plugin.observe(wit::LifecycleEvent::Released((
            marshal::lease(lease, &self.plugin.exposure),
            marshal::release_reason(reason),
        )));
    }

    fn observe_membership(&self, change: &Membership<'_>) {
        self.plugin.hand(change);
    }

    fn observe_signal(&self, signal: &Signal<'_>) {
        let now = self.plugin.runtime.now_micros();
        self.plugin
            .observe(wit::LifecycleEvent::Signal(marshal::signal(signal, now)));
    }
}

/// This open marks its phase open and counts the decision before its instance's steps, so it
/// runs under the guard that undoes an open that stops half-way.
impl DecisionScope for PluginBinding {
    fn open(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], pool: &PoolFacts<'_>) {
        let mut half_open = HalfOpen::new(self);
        PluginBinding::open(self, facts, candidates, pool);
        half_open.returned();
    }

    fn close(&self) {
        PluginBinding::close(self);
    }

    fn frame_micros(&self) -> u32 {
        self.plugin.frame.frame_micros(u32::MAX)
    }
}

fn bit(mask: &[u64], position: u32) -> bool {
    mask.get((position / 64) as usize)
        .is_some_and(|word| word & (1 << (position % 64)) != 0)
}

#[cfg(test)]
#[path = "../../../../tests/unit/plugins/wasm/plugin/bound/tests.rs"]
mod tests;
