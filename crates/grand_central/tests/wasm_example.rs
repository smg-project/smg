//! Run the component built by `examples/wasm/wasm-guest-policy/build.sh`.
//! If the artifact can't be read, report a skip on stderr unless `SMG_REQUIRE_POLICY_GUEST`
//! is nonempty. The CI job that builds the example sets it to make read errors fatal.
#![cfg(feature = "wasm")]
#![expect(
    clippy::expect_used,
    reason = "the load and the reads run inside the tests; a failure there is the test's failure"
)]

use std::sync::Arc;

use smg_grand_central::{
    document::Needs,
    engine::{
        Binding, Candidate, Constraints, Decision, Engine, Plan, PoolFacts, Profile, RequestFacts,
        Scratch, ShedReason, WeightedScorer, WorkerId,
    },
    plugins::{
        shared::{Failure, OpenDecisions},
        wasm::{LoadError, Plugin, PluginSpec, Runtime, WasmFilter, WasmPicker, WasmScorer, World},
    },
    stages::Lifecycle,
    tracking::{EventKind, EventSet, Lease, Outcome, ReleaseReason, Side, TransportClass},
};

const ARTIFACT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/wasm/wasm-guest-policy/target/wasm32-unknown-unknown/release/wasm_guest_policy.component.wasm"
);

const REQUIRE_POLICY_GUEST: &str = "SMG_REQUIRE_POLICY_GUEST";

#[expect(
    clippy::print_stderr,
    reason = "a skip says so; the harness shows it under --nocapture"
)]
fn example_or_skip(test: &str) -> Option<Vec<u8>> {
    match std::fs::read(ARTIFACT) {
        Ok(component) => Some(component),
        Err(error) => {
            let required =
                std::env::var_os(REQUIRE_POLICY_GUEST).is_some_and(|value| !value.is_empty());
            assert!(
                !required,
                "the example plugin is not built ({ARTIFACT}: {error}), and {REQUIRE_POLICY_GUEST} is set: {test}"
            );
            eprintln!("the example plugin is not built: skipping {test}");
            None
        }
    }
}

/// `init` accepts one byte (0–100% session bonus) or an empty config for the 20% default.
/// The example counts completions, so the spec subscribes only to those events.
fn spec_with(component: Vec<u8>, config: &[u8]) -> PluginSpec {
    let mut spec = PluginSpec::new("example", component);
    spec.config = config.to_vec();
    spec.budget_micros = 10_000;
    spec.metrics = vec!["completed".to_string()];
    spec.observes = EventSet::of([EventKind::Completed]);
    spec
}

/// Use the default failure mode.
fn engine_with(component: Vec<u8>, config: &[u8]) -> (Arc<Plugin>, Engine) {
    engine_under(spec_with(component, config))
}

/// The example supplies all three stages without a fallback.
fn engine_under(spec: PluginSpec) -> (Arc<Plugin>, Engine) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let plugin = Plugin::load(&runtime, spec).expect("the example loads");
    let bound = plugin.bind();
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> =
        vec![Box::new(WasmFilter::new(Arc::clone(&bound), None))];
    let scorers = vec![WeightedScorer::of(
        Box::new(WasmScorer::new(Arc::clone(&bound), None)),
        1.0,
    )];
    let mut profile = Profile::of("example".into(), Box::new(WasmPicker::new(bound, None)));
    profile.filters = filters;
    profile.scorers = scorers;
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = Plan::Single;
    binding.decode_profile = None;
    binding.shadow = None;
    binding.decode_shadow = None;
    binding.sessions = None;
    let engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());
    (plugin, engine)
}

fn pool(healthy: [bool; 4]) -> Vec<Candidate> {
    (0..4u32)
        .map(|i| {
            let mut row = Candidate::default();
            row.position = i;
            row.id = WorkerId(100 + u64::from(i));
            row.health.healthy = healthy[i as usize];
            row.in_flight = 4 - i;
            row.has_capacity = true;
            row
        })
        .collect()
}

fn decide(engine: &Engine, candidates: &[Candidate]) -> Decision {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.budget_micros = 10_000;
    facts.seed = 1;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = candidates.len() as u32;
    pool_facts.generation = 1;
    engine.decide(
        &facts,
        &pool_facts,
        candidates,
        &Constraints::default(),
        &mut Scratch::new(),
    )
}

fn first_pick(engine: &Engine, candidates: &[Candidate]) -> Option<u64> {
    decide(engine, candidates)
        .pick()
        .and_then(|pick| pick.targets.iter().next().map(|target| target.id.0))
}

/// The record component imports only the package's own interfaces.
#[test]
fn the_example_loads_and_picks_the_least_loaded_healthy_worker() {
    let Some(component) =
        example_or_skip("the_example_loads_and_picks_the_least_loaded_healthy_worker")
    else {
        return;
    };
    let (plugin, engine) = engine_with(component, &[20]);
    assert_eq!(plugin.world(), World::Record);
    assert_eq!(
        first_pick(&engine, &pool([true, true, true, false])),
        Some(102)
    );
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.answered,
            stats.declined,
            stats.traps,
            stats.fuel_exhausted,
            stats.invalid
        ),
        (4, 0, 0, 0, 0),
        "the constructor and the three stages answered: {stats:?}"
    );

    let mut full = pool([true, true, true, false]);
    full[2].has_capacity = false;
    assert_eq!(first_pick(&engine, &full), Some(101));

    // With no session hit, the lower position wins this tie.
    let mut tied = pool([true, true, true, false]);
    tied[1].in_flight = tied[2].in_flight;
    assert_eq!(first_pick(&engine, &tied), Some(101));
}

#[test]
fn the_examples_session_bonus_is_its_configuration() {
    let Some(component) = example_or_skip("the_examples_session_bonus_is_its_configuration") else {
        return;
    };
    let mut candidates = pool([true, true, true, false]);
    candidates[0].session_hit = true;
    let (_, with_bonus) = engine_with(component.clone(), &[20]);
    assert_eq!(
        first_pick(&with_bonus, &candidates),
        Some(100),
        "a fifth for the session's worker and a fifth of bonus pass a third"
    );
    // The bonus must survive the host's score clamp even when both workers are idle.
    let mut idle = pool([true, true, true, false]);
    idle[0].in_flight = 0;
    idle[1].in_flight = 0;
    idle[1].session_hit = true;
    assert_eq!(first_pick(&with_bonus, &idle), Some(101));
    let (_, without) = engine_with(component.clone(), &[0]);
    assert_eq!(first_pick(&without, &candidates), Some(102));
    let (_, by_default) = engine_with(component, &[]);
    assert_eq!(first_pick(&by_default, &candidates), Some(100));
}

/// Invalid bonus configs must fail loading with the plugin's own message and block the apply.
#[test]
fn the_example_refuses_a_configuration_it_cannot_read() {
    let Some(component) = example_or_skip("the_example_refuses_a_configuration_it_cannot_read")
    else {
        return;
    };
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    for (config, said) in [
        (&[101][..], "0 to 100 percent, got 101"),
        (&[20, 20][..], "one byte, got 2"),
    ] {
        let refused = Plugin::load(&runtime, spec_with(component.clone(), config))
            .map(|_| ())
            .expect_err("the load is refused");
        assert!(
            matches!(
                &refused,
                LoadError::Init { name, reason } if name == "example" && reason.contains(said)
            ),
            "{config:?}: {refused:?}"
        );
    }
}

/// With no fallback, emptying an unusable pool counts as a valid answer in both failure modes.
#[test]
fn the_example_sheds_an_unusable_pool_and_counts_completions() {
    let Some(component) =
        example_or_skip("the_example_sheds_an_unusable_pool_and_counts_completions")
    else {
        return;
    };
    let mut full = pool([true; 4]);
    for candidate in &mut full {
        candidate.has_capacity = false;
    }
    let unusable = [pool([false; 4]), full];
    for failure in [Failure::Closed, Failure::Open] {
        let mut spec = spec_with(component.clone(), &[20]);
        spec.failure = failure;
        let (plugin, engine) = engine_under(spec);
        for pool in &unusable {
            let decision = decide(&engine, pool);
            assert!(
                matches!(
                    &decision,
                    Decision::Shed(shed)
                        if shed.reason == ShedReason::NoEndpoints && shed.emptied_by == "example"
                ),
                "failure {failure:?}: {decision:?}"
            );
        }
        let stats = plugin.stats();
        assert_eq!(
            (stats.declined, stats.traps, stats.invalid),
            (0, 0, 0),
            "failure {failure:?}: the filter answered and nothing failed: {stats:?}"
        );
        assert!(plugin.is_warm(), "an emptied pool keeps the instance");
    }

    let (plugin, engine) = engine_with(component, &[20]);
    let completed = || {
        plugin
            .counters()
            .read()
            .next()
            .map(|(_, value)| value)
            .expect("the declared counter")
    };
    engine.on_released(&Lease::default(), ReleaseReason::ClientGone);
    assert_eq!(plugin.stats().observed, 0, "a release is not told");
    assert_eq!(completed(), 0);
    engine.on_completed(
        &Lease::default(),
        &Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, WorkerId(102)),
    );
    assert_eq!(completed(), 1);
    assert_eq!(plugin.stats().observed, 1, "the completion was told");
}
