#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a guest that fails to load is a bug the tests catch"
)]

#[path = "../common/column.rs"]
mod column;
#[expect(
    dead_code,
    reason = "the native floor is the guest's own shape out of built-ins, not a preset"
)]
#[path = "../common/mod.rs"]
mod common;
#[expect(
    dead_code,
    reason = "the bench assembles the honest guests; the misbehaving modes are the tests'"
)]
#[path = "../../tests/support/wasm_guest.rs"]
mod guest;

use std::{hint::black_box, sync::Arc};

use column::build_column;
use common::{build_view, fleet};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use smg_grand_central::{
    document::{Needs, MAX_BLOCK_HASHES},
    engine::{
        Binding, Constraints, DecisionSlot, Engine, Plan, PoolFacts, Profile, RequestFacts,
        Scratch, Target, WeightedScorer, WorkerId,
    },
    plugins::{
        shared::OpenDecisions,
        wasm::{Plugin, PluginSpec, Runtime, WasmFilter, WasmPicker, WasmScorer},
    },
    stages::{Best, Healthy, LeastRequests, Lifecycle},
    tracking::{EventSet, Lease, Membership, Side},
};

const SIZES: [usize; 3] = [8, 64, 512];

const FRAME_MICROS: u32 = 10_000;

fn plugin(runtime: &Arc<Runtime>, name: &str, component: Vec<u8>, config: Vec<u8>) -> Arc<Plugin> {
    Plugin::load(runtime, row(name, component, config)).expect("the guest loads")
}

fn row(name: &str, component: Vec<u8>, config: Vec<u8>) -> PluginSpec {
    let mut spec = PluginSpec::new(name, component);
    spec.config = config;
    spec.budget_micros = FRAME_MICROS;
    // A cool-down of zero: an opening then ends at its own instant, so the
    // breaker bypasses no measured decision, whatever opened it.
    spec.breaker.cooldown_micros = 0;
    spec.observes = EventSet::ALL;
    spec.metrics = vec![
        "observed".into(),
        "now".into(),
        "random".into(),
        "observe-now".into(),
        "observe-session".into(),
        "pick-random".into(),
    ];
    spec
}

fn plugin_engine(plugin: &Arc<Plugin>) -> Engine {
    let bound = plugin.bind();
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> =
        vec![Box::new(WasmFilter::new(Arc::clone(&bound), None))];
    let scorers = vec![WeightedScorer::of(
        Box::new(WasmScorer::new(Arc::clone(&bound), None)),
        1.0,
    )];
    let mut profile = Profile::of("plugin".into(), Box::new(WasmPicker::new(bound, None)));
    profile.filters = filters;
    profile.scorers = scorers;
    engine_of(profile)
}

fn native_engine() -> Engine {
    let mut profile = Profile::of("native".into(), Box::new(Best));
    profile.filters = vec![Box::new(Healthy)];
    profile.scorers = vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)];
    engine_of(profile)
}

fn engine_of(profile: Profile) -> Engine {
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = Plan::Single;
    binding.decode_profile = None;
    binding.shadow = None;
    binding.decode_shadow = None;
    binding.sessions = None;
    Engine::new(vec![profile], vec![binding], 1, Needs::default())
}

fn facts(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.prompt_tokens = 512;
    facts.budget_micros = FRAME_MICROS;
    facts.seed = seed;
    facts.now_micros = 1_000_000;
    facts
}

fn worlds() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("record", guest::record_guest()),
        ("packed", guest::packed_guest()),
    ]
}

#[expect(clippy::print_stderr, reason = "a bench says what its cells left out")]
fn answered(world: &str, plugin: &Plugin) {
    let stats = plugin.stats();
    assert_eq!(
        (stats.traps, stats.invalid, stats.declined),
        (0, 0, 0),
        "{world}: the honest guest answered every call it was asked: {stats:?}"
    );
    let fell_back = stats.fuel_exhausted + stats.budget_spent;
    assert!(
        fell_back <= 1 + stats.answered / 1_000,
        "{world}: the cells timed the fallback: {stats:?}"
    );
    if fell_back != 0 {
        eprintln!(
            "{world}: {fell_back} calls fell back among {} answered: {stats:?}",
            stats.answered
        );
    }
}

fn decide(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/decide");
    for (world, component) in worlds() {
        let plugin = plugin(
            &runtime,
            world,
            component,
            vec![guest::mode::LEAST_IN_FLIGHT],
        );
        let engine = plugin_engine(&plugin);
        for &n in &SIZES {
            let fleet = fleet(n);
            let mut view = Vec::with_capacity(n);
            build_view(&fleet, &mut view);
            let mut scratch = Scratch::new();
            let mut pool = PoolFacts::default();
            pool.pool_size = n as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            group.throughput(Throughput::Elements(n as u64));
            group.bench_with_input(BenchmarkId::new(world, n), &n, |b, _| {
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
                });
            });
        }
        answered(world, &plugin);
    }
    group.finish();
}

fn decide_held(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/decide_held");
    for (world, component) in worlds() {
        let plugin = plugin(
            &runtime,
            world,
            component,
            vec![guest::mode::LEAST_IN_FLIGHT],
        );
        let engine = plugin_engine(&plugin);
        for &n in &SIZES {
            let fleet = fleet(n);
            let mut view = Vec::with_capacity(n);
            build_view(&fleet, &mut view);
            let mut held = Vec::with_capacity(n);
            build_column(&fleet, &mut held);
            let mut scratch = Scratch::new();
            let mut pool = PoolFacts::default();
            pool.pool_size = n as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            // A column of another length is refused before the plugin is
            // called: the cell would time the refusal.
            let mut first = facts(0);
            first.affinity = &held;
            let first = engine.decide(&first, &pool, &view, &cx, &mut scratch);
            assert!(
                first.pick().is_some(),
                "{world}/{n}: the decision picks a worker"
            );
            group.throughput(Throughput::Elements(n as u64));
            group.bench_with_input(BenchmarkId::new(world, n), &n, |b, _| {
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    let mut facts = facts(seed);
                    facts.affinity = black_box(&held);
                    engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
                });
            });
        }
        let stats = plugin.stats();
        assert_eq!(
            (
                stats.traps,
                stats.fuel_exhausted,
                stats.invalid,
                stats.declined,
                stats.bypassed
            ),
            (0, 0, 0, 0, 0),
            "{world}: the honest guest answered every call of every decision: {stats:?}"
        );
    }
    group.finish();
}

fn decide_fresh(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/decide_fresh");
    for (world, component) in worlds() {
        let plugin = plugin(
            &runtime,
            world,
            component,
            vec![guest::mode::LEAST_IN_FLIGHT],
        );
        let engine = plugin_engine(&plugin);
        for &n in &SIZES {
            let fleet = fleet(n);
            let mut view = Vec::with_capacity(n);
            build_view(&fleet, &mut view);
            let mut scratch = Scratch::new();
            let mut pool = PoolFacts::default();
            pool.pool_size = n as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            group.throughput(Throughput::Elements(n as u64));
            group.bench_with_input(BenchmarkId::new(world, n), &n, |b, _| {
                let mut seed = 0u64;
                b.iter_batched(
                    || plugin.forget_instance(),
                    |()| {
                        seed += 1;
                        engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
                    },
                    BatchSize::PerIteration,
                );
            });
        }
        answered(world, &plugin);
    }
    group.finish();
}

fn fuel_exhausted(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/fuel_exhausted");
    // A cool-down of zero keeps the breaker from bypassing the guest after its threshold, since
    // every iteration is a failure. Each exhaustion drops the instance, so an iteration also pays
    // one instantiation.
    let mut spec = PluginSpec::new("spin", guest::record_guest());
    spec.config = vec![guest::mode::SPIN_IN_SCORE];
    spec.budget_micros = 100;
    spec.breaker.cooldown_micros = 0;
    spec.metrics = vec![
        "observed".into(),
        "now".into(),
        "random".into(),
        "observe-now".into(),
        "observe-session".into(),
        "pick-random".into(),
    ];
    let plugin = Plugin::load(&runtime, spec).expect("the guest loads");
    let engine = plugin_engine(&plugin);
    let n = 8usize;
    let fleet = fleet(n);
    let mut view = Vec::with_capacity(n);
    build_view(&fleet, &mut view);
    let mut scratch = Scratch::new();
    let mut pool = PoolFacts::default();
    pool.pool_size = n as u32;
    pool.generation = 1;
    let cx = Constraints::default();
    group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
        let mut seed = 0u64;
        b.iter(|| {
            seed += 1;
            engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
        });
    });
    group.finish();
}

fn prompt(c: &mut Criterion) {
    const CANDIDATES: usize = 64;
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/prompt");
    let hashes: Vec<u64> = (1..=u64::from(MAX_BLOCK_HASHES)).collect();
    let fleet = fleet(CANDIDATES);
    let mut view = Vec::with_capacity(CANDIDATES);
    build_view(&fleet, &mut view);
    let mut pool = PoolFacts::default();
    pool.pool_size = CANDIDATES as u32;
    pool.generation = 1;
    let cx = Constraints::default();
    for (world, component) in worlds() {
        for (declares, declared) in [("undeclared", false), ("declared", true)] {
            let mut row = row(world, component.clone(), vec![guest::mode::LEAST_IN_FLIGHT]);
            row.needs.token_hashes = declared;
            let plugin = Plugin::load(&runtime, row).expect("the guest loads");
            let engine = plugin_engine(&plugin);
            let mut scratch = Scratch::new();
            for carried in [4_096, hashes.len()] {
                let id = BenchmarkId::new(format!("{declares}/{world}"), carried);
                group.bench_function(id, |b| {
                    let mut seed = 0u64;
                    b.iter(|| {
                        seed += 1;
                        let mut facts = facts(seed);
                        facts.block_hashes = &hashes[..carried];
                        engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
                    });
                });
            }
            answered(world, &plugin);
        }
    }
    group.finish();
}

fn observe(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/observe");
    for (world, component) in worlds() {
        let plugin = plugin(
            &runtime,
            world,
            component,
            vec![guest::mode::LEAST_IN_FLIGHT],
        );
        let engine = plugin_engine(&plugin);
        let mut lease = Lease::default();
        lease.issued_micros = 1_000_000;
        lease.tokens = 512;
        let target = Target::default();
        group.bench_function(world, |b| {
            b.iter(|| engine.on_dispatched(black_box(&lease), &target, Side::Single, 0));
        });
    }
    group.finish();
}

fn unheard(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/unheard");
    for (world, component) in worlds() {
        let mut row = row(world, component, vec![guest::mode::LEAST_IN_FLIGHT]);
        row.observes = EventSet::NONE;
        let plugin = Plugin::load(&runtime, row).expect("the guest loads");
        let engine = plugin_engine(&plugin);
        let mut lease = Lease::default();
        lease.issued_micros = 1_000_000;
        lease.tokens = 512;
        let target = Target::default();
        group.bench_function(world, |b| {
            b.iter(|| engine.on_dispatched(black_box(&lease), &target, Side::Single, 0));
        });
        assert_eq!(plugin.stats().observed, 0, "{world}: nothing was told");
    }
    group.finish();
}

fn native(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_wasm/native");
    let engine = native_engine();
    for &n in &SIZES {
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            let mut seed = 0u64;
            b.iter(|| {
                seed += 1;
                engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
            });
        });
    }
    group.finish();
}

fn decide_named(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/decide_named");
    let n = 64;
    for (world, component) in worlds() {
        let plugin = plugin(
            &runtime,
            world,
            component,
            vec![guest::mode::LEAST_IN_FLIGHT],
        );
        let engine = plugin_engine(&plugin);
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let turn = DecisionSlot::new(0).enter();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new(world, n), &n, |b, _| {
            let mut seed = 0u64;
            b.iter(|| {
                seed += 1;
                engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
            });
        });
        drop(turn);
        answered(world, &plugin);
        assert_eq!(
            plugin.stats().instantiations,
            1,
            "{world}: the named decider decided on the apply's own instance"
        );
    }
    group.finish();
}

fn membership(c: &mut Criterion) {
    let runtime = Arc::new(Runtime::new(&OpenDecisions::new()).expect("a runtime"));
    let mut group = c.benchmark_group("policy_wasm/membership");
    let n = 64;
    let other = WorkerId(u64::MAX);
    let (comes, goes) = (Membership::Added(other), Membership::Removed(other));
    for (world, component) in worlds() {
        let plugin = plugin(
            &runtime,
            world,
            component,
            vec![guest::mode::LEAST_IN_FLIGHT],
        );
        let engine = plugin_engine(&plugin);
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let members: Vec<WorkerId> = view.iter().map(|row| row.id).collect();
        engine.on_membership(&Membership::Snapshot(&members));
        let mut came = false;
        let mut tell = || {
            came = !came;
            engine.on_membership(black_box(if came { &comes } else { &goes }));
        };
        group.bench_function(BenchmarkId::new("told", world), |b| b.iter(&mut tell));
        assert_eq!(
            plugin.stats().observed,
            0,
            "{world}: a telling calls no guest"
        );
        group.bench_function(BenchmarkId::new("heard", world), |b| {
            let mut seed = 0u64;
            b.iter(|| {
                seed += 1;
                tell();
                engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
            });
        });
        answered(world, &plugin);
    }
    group.finish();
}

criterion_group!(
    benches,
    decide,
    decide_named,
    prompt,
    decide_held,
    decide_fresh,
    fuel_exhausted,
    observe,
    unheard,
    membership,
    native
);
criterion_main!(benches);
