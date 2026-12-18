//! Shared fixtures for an in-process `PolicyPlugin` (`support::grpc_plugin`).
//! To force a miss without racing the deadline, tests can silence the plugin
//! or delay its answer by several frames.
#![expect(
    clippy::expect_used,
    reason = "the served plugin, the certificates and the loads run inside the tests; a failure there is the test's failure"
)]

#[path = "../support"]
mod support {
    pub mod grpc_plugin;
    pub mod said;
    #[cfg(feature = "wasm")]
    #[expect(
        dead_code,
        reason = "the cases over both kinds load guests of a few modes; the others are the WebAssembly binary's"
    )]
    pub mod wasm_guest;
}

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(feature = "wasm")]
use smg_grand_central::plugins::wasm;
use smg_grand_central::{
    document::Needs,
    engine::{
        Binding, Candidate, Constraints, Decision, Engine, Filter, PairPools, Picker, Plan,
        PoolFacts, Profile, RequestFacts, Scorer, Scratch, WeightedScorer, WorkerId,
    },
    plugins::{
        grpc::{
            GrpcFilter, GrpcPicker, GrpcPluginSpec, GrpcScorer, Plugin, PluginBinding, Runtime,
            Transport,
        },
        shared::OpenDecisions,
    },
    stages::{Best, Healthy, LeastRequests},
    tracking::EventSet,
};
use support::grpc_plugin::{TestPlugin, ALL, FILTER, PICK, SCORE};

#[path = "grpc_plugin_cases/budgets.rs"]
mod budgets;
#[path = "grpc_plugin_cases/connection.rs"]
mod connection;
#[path = "grpc_plugin_cases/exposure.rs"]
mod exposure;
#[path = "grpc_plugin_cases/lifecycle.rs"]
mod lifecycle;
#[path = "grpc_plugin_cases/measurement.rs"]
mod measurement;
#[path = "grpc_plugin_cases/named.rs"]
mod named;
#[path = "grpc_plugin_cases/snapshot.rs"]
mod snapshot;
#[path = "grpc_plugin_cases/stages.rs"]
mod stages;
#[path = "grpc_plugin_cases/stream.rs"]
mod stream;

/// Allow ample time for a round trip under load, both at connect and for expected answers.
const BUDGET_MICROS: u32 = 5_000_000;
/// The 20 ms decision budget for tests that deliberately miss a deadline.
const SHORT_MICROS: u32 = 20_000;

fn runtime() -> Arc<Runtime> {
    Runtime::new(&OpenDecisions::new()).expect("a runtime")
}

fn unix(served: &TestPlugin) -> Transport {
    Transport::Unix {
        path: served.socket.clone(),
        peer_uid: None,
    }
}

fn spec(served: &TestPlugin, name: &str) -> GrpcPluginSpec {
    let mut spec = GrpcPluginSpec::new(name, unix(served));
    spec.connect_micros = BUDGET_MICROS;
    // An unset plugin budget would select the default frame.
    spec.budget_micros = BUDGET_MICROS;
    // Lifecycle tests send these events. Decisions read none of them.
    spec.observes = EventSet::ALL;
    spec
}

fn load(runtime: &Arc<Runtime>, served: &TestPlugin, name: &str) -> Arc<Plugin> {
    Plugin::load(runtime, spec(served, name)).expect("the plugin loads")
}

/// Report each retry so runs affected by a possible runner delay can be counted.
#[expect(
    clippy::print_stdout,
    reason = "a try that is made again reports it on stdout under --nocapture"
)]
fn made_again(case: &str, why: &str) {
    println!("{case}: made again in this run: {why}");
}

/// A passing test can skip a count if the runner delayed it. Write directly to stderr
/// so the harness cannot capture the only record of the skipped assertion.
fn excused(case: &str, why: &str) {
    use std::io::Write as _;

    drop(writeln!(
        std::io::stderr(),
        "{case}: a count is not asserted in this run: {why}"
    ));
}

/// Match the I/O thread's sleep between timestamps while a frame is in flight.
const A_TICK: Duration = Duration::from_millis(1);

/// A wake this late matches the I/O thread's stall threshold.
const A_HOLD: Duration = Duration::from_millis(4);

/// Between rounds the deciding thread sleeps one tick, like the I/O thread, and measures
/// how late it wakes. This checks for runner delays independently of the plugin counts under
/// test. Time off CPU during a decision includes the normal wait for the plugin.
#[derive(Debug, Default)]
struct Wakes {
    slept: u32,
    /// Ticks that woke at least [`A_HOLD`] late.
    late: u32,
    latest: Duration,
}

impl Wakes {
    fn tick(&mut self) {
        let asked = Instant::now();
        std::thread::sleep(A_TICK);
        let late = asked.elapsed().saturating_sub(A_TICK);
        self.slept += 1;
        self.late += u32::from(late >= A_HOLD);
        self.latest = self.latest.max(late);
    }

    /// The 10% cutoff lies between two observations on one core. With heavier neighbours,
    /// I/O stalled on nearly every frame and at least a quarter of ticks woke late.
    /// With peers, I/O seldom stalled and fewer than one in thirty ticks woke late.
    fn of_a_held_runner(&self) -> bool {
        self.late > 0 && self.late * 10 >= self.slept
    }
}

#[cfg(feature = "wasm")]
const GUEST_LOADS: u32 = 10;

/// As in `wasm_plugin::loaded`, these tests require a successful load but do not time it.
/// The host uses wall time for `init` without watching CPU time, so a runner delay
/// can interrupt even an idle guest. The final attempt must succeed.
#[cfg(feature = "wasm")]
fn guest_loaded(runtime: &Arc<wasm::Runtime>, spec: &wasm::PluginSpec) -> Arc<wasm::Plugin> {
    use smg_grand_central::plugins::wasm;

    let mut loads = 0;
    loop {
        let load = wasm::Plugin::load(runtime, spec.clone());
        loads += 1;
        let ended = matches!(
            &load,
            Err(wasm::LoadError::Trap { reason, .. }) if reason.ends_with("wasm trap: interrupt")
        );
        if !ended || loads == GUEST_LOADS {
            return load.expect("the guest loads");
        }
        made_again(
            "a guest's load",
            "the host ended its init at the frame's deadline",
        );
    }
}

/// Use only if this is the sole profile binding the plugin in this build.
/// With `fallbacks`, selected stages fall back to the built-ins used elsewhere.
fn profile_of(plugin: &Arc<Plugin>, stages: u32, fallbacks: bool) -> Profile {
    bound_profile(plugin.bind(), stages, fallbacks)
}

fn bound_profile(bound: Arc<PluginBinding>, stages: u32, fallbacks: bool) -> Profile {
    let filter: Box<dyn Filter> = if stages & FILTER != 0 {
        let fallback: Option<Box<dyn Filter>> = fallbacks.then(|| Box::new(Healthy) as _);
        Box::new(GrpcFilter::new(Arc::clone(&bound), fallback))
    } else {
        Box::new(Healthy)
    };
    let scorer: Box<dyn Scorer> = if stages & SCORE != 0 {
        let fallback: Option<Box<dyn Scorer>> = fallbacks.then(|| Box::new(LeastRequests) as _);
        Box::new(GrpcScorer::new(Arc::clone(&bound), fallback))
    } else {
        Box::new(LeastRequests)
    };
    let picker: Box<dyn Picker> = if stages & PICK != 0 {
        let fallback: Option<Box<dyn Picker>> = fallbacks.then(|| Box::new(Best) as _);
        Box::new(GrpcPicker::new(bound, fallback))
    } else {
        Box::new(Best)
    };
    let mut profile = Profile::of("plugin".into(), picker);
    profile.filters = vec![filter];
    profile.scorers = vec![WeightedScorer::of(scorer, 1.0)];
    profile
}

fn profile(plugin: &Arc<Plugin>, stages: u32) -> Profile {
    profile_of(plugin, stages, true)
}

/// The picker sends its frame at pick time with the decision budget remaining then.
fn filter_then_picker(filter: &Arc<Plugin>, picker: &Arc<Plugin>) -> Profile {
    let healthy: Option<Box<dyn Filter>> = Some(Box::new(Healthy));
    let best: Option<Box<dyn Picker>> = Some(Box::new(Best));
    let mut profile = Profile::of(
        "two-plugins".into(),
        Box::new(GrpcPicker::new(picker.bind(), best)),
    );
    profile.filters = vec![Box::new(GrpcFilter::new(filter.bind(), healthy))];
    profile.scorers = vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)];
    profile
}

fn binding(plan: Plan, decode_profile: Option<u16>) -> Binding {
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = plan;
    binding.decode_profile = decode_profile;
    binding.shadow = None;
    binding.decode_shadow = None;
    binding.sessions = None;
    binding
}

fn single_engine(profile: Profile) -> Engine {
    Engine::new(
        vec![profile],
        vec![binding(Plan::Single, None)],
        1,
        Needs::default(),
    )
}

fn pool(n: u32) -> Vec<Candidate> {
    (0..n)
        .map(|i| {
            let mut row = Candidate::default();
            row.position = i;
            row.id = WorkerId(u64::from(i) + 100);
            row.health.healthy = true;
            row.in_flight = n - i;
            row
        })
        .collect()
}

fn facts(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.budget_micros = BUDGET_MICROS;
    facts.seed = seed;
    facts.now_micros = 777_000;
    facts
}

fn pool_facts(candidates: &[Candidate]) -> PoolFacts<'static> {
    let mut pool = PoolFacts::default();
    pool.pool_size = candidates.len() as u32;
    pool.generation = 1;
    pool
}

fn decide_with(engine: &Engine, facts: &RequestFacts<'_>, candidates: &[Candidate]) -> Decision {
    engine.decide(
        facts,
        &pool_facts(candidates),
        candidates,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

fn decide(engine: &Engine, candidates: &[Candidate], seed: u64) -> Decision {
    decide_with(engine, &facts(seed), candidates)
}

fn decide_short(engine: &Engine, candidates: &[Candidate], seed: u64) -> Decision {
    let mut short = facts(seed);
    short.budget_micros = SHORT_MICROS;
    decide_with(engine, &short, candidates)
}

/// Count answers and misses, including `unread` misses too short to tell whether I/O ran.
/// Cold streams, window refusals and I/O stalls provide no sample.
fn decide_until_judged(
    engine: &Engine,
    plugin: &Plugin,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    judged: u64,
) {
    let count = || {
        let stats = plugin.stats();
        stats.answered + stats.missed - stats.stalls
    };
    let mut tries = 0_u32;
    while count() < judged {
        tries += 1;
        assert!(
            tries <= 10_000,
            "the plugin's frames do not leave: {:?}",
            plugin.stats()
        );
        let before = count();
        assert!(matches!(
            decide_with(engine, facts, candidates),
            Decision::Pick(_)
        ));
        if count() == before {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// The lead target's id; a shed or a queue has none.
fn lead(decision: &Decision) -> Option<u64> {
    decision
        .pick()
        .and_then(|pick| pick.targets.first().map(|t| t.id.0))
}

fn decide_pair(plugin: &Arc<Plugin>, facts: &RequestFacts<'_>) -> Decision {
    let engine = Engine::new(
        vec![profile(plugin, ALL)],
        vec![binding(Plan::PdPair, Some(0))],
        1,
        Needs::default(),
    );
    let mut prefills = pool(3);
    let mut decodes = pool(4);
    for c in prefills.iter_mut().chain(decodes.iter_mut()) {
        c.pair_class = 7;
    }
    for (i, c) in decodes.iter_mut().enumerate() {
        c.id = WorkerId(200 + i as u64);
    }
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 7;
    pool_facts.generation = 1;
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    engine.decide_pair(
        facts,
        &pool_facts,
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    )
}
