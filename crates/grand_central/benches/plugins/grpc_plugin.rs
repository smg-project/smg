//! Decision cost with an in-process gRPC plugin that answers immediately over a Unix socket.
//! The round trip includes building and sending the frame, waiting and reading the reply.
//! The same profile with built-in stages gives the baseline.
//! With all three stages bound, the host asks at open. With only the picker bound, it asks
//! at pick time with the combined scores.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a plugin that fails to load is a bug the tests catch"
)]

#[expect(
    dead_code,
    reason = "the native floor is the plugin's own shape out of built-ins, not a preset"
)]
#[path = "../common/mod.rs"]
mod common;
#[expect(
    dead_code,
    reason = "the bench serves the honest plugin; the misbehaving scripts are the tests'"
)]
#[path = "../../tests/support/grpc_plugin.rs"]
mod served;

use std::{hint::black_box, sync::Arc};

use common::{build_view, fleet};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use served::{Behaviour, TestPlugin, ALL, FILTER, PICK, SCORE};
use smg_grand_central::{
    document::Needs,
    engine::{
        Binding, Constraints, Engine, Filter, Picker, Plan, PoolFacts, Profile, RequestFacts,
        Scorer, Scratch, Target, WeightedScorer,
    },
    plugins::{
        grpc::{GrpcFilter, GrpcPicker, GrpcPluginSpec, GrpcScorer, Plugin, Runtime, Transport},
        shared::{BreakerSpec, OpenDecisions},
    },
    stages::{Best, Healthy, LeastRequests, Lifecycle},
    tracking::{EventSet, Lease, Side},
};

const SIZES: [usize; 3] = [8, 64, 512];

/// A prompt's block hashes: the view's default cap and the contract's most.
const HASHES: [usize; 2] = [4_096, 8_190];

/// Give both the decision and the plugin frame a second so normal round trips finish.
/// Without an explicit plugin budget, the frame defaults to 100 ms.
const BUDGET_MICROS: u32 = 1_000_000;

/// A served plugin that keeps none of the frames and events it is sent.
fn serve() -> TestPlugin {
    let served = TestPlugin::serve();
    served.script(|s| s.forget = true);
    served
}

fn spec(served: &TestPlugin, name: &str) -> GrpcPluginSpec {
    let mut spec = GrpcPluginSpec::new(
        name,
        Transport::Unix {
            path: served.socket.clone(),
            peer_uid: None,
        },
    );
    spec.connect_micros = 5_000_000;
    spec.budget_micros = BUDGET_MICROS;
    spec.max_candidates = 512;
    spec.observes = EventSet::ALL;
    spec
}

fn plugin_engine(plugin: &Arc<Plugin>, stages: u32) -> Engine {
    let bound = plugin.bind();
    let filter: Box<dyn Filter> = if stages & FILTER != 0 {
        Box::new(GrpcFilter::new(Arc::clone(&bound), None))
    } else {
        Box::new(Healthy)
    };
    let scorer: Box<dyn Scorer> = if stages & SCORE != 0 {
        Box::new(GrpcScorer::new(Arc::clone(&bound), None))
    } else {
        Box::new(LeastRequests)
    };
    let picker: Box<dyn Picker> = if stages & PICK != 0 {
        Box::new(GrpcPicker::new(bound, None))
    } else {
        Box::new(Best)
    };
    let mut profile = Profile::of("plugin".into(), picker);
    profile.filters = vec![filter];
    profile.scorers = vec![WeightedScorer::of(scorer, 1.0)];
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
    facts.budget_micros = BUDGET_MICROS;
    facts.seed = seed;
    facts.now_micros = 1_000_000;
    facts
}

fn pool_of(n: usize) -> PoolFacts<'static> {
    let mut pool = PoolFacts::default();
    pool.pool_size = n as u32;
    pool.generation = 1;
    pool
}

fn decide(c: &mut Criterion) {
    let runtime = Runtime::new(&OpenDecisions::new()).expect("a runtime");
    let mut group = c.benchmark_group("policy_grpc/decide");
    for (binding, stages) in [("all", ALL), ("pick", PICK)] {
        let served = serve();
        // A host stall can look like a slow plugin and trip the breaker. Zero cooldown
        // keeps later decisions from bypassing the plugin for that stall.
        let mut spec = spec(&served, binding);
        spec.breaker.cooldown_micros = 0;
        let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
        let engine = plugin_engine(&plugin, stages);
        let mut ran = false;
        for &n in &SIZES {
            let fleet = fleet(n);
            let mut view = Vec::with_capacity(n);
            build_view(&fleet, &mut view);
            let mut scratch = Scratch::new();
            let pool = pool_of(n);
            let cx = Constraints::default();
            group.throughput(Throughput::Elements(n as u64));
            group.bench_with_input(BenchmarkId::new(binding, n), &n, |b, _| {
                ran = true;
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
                });
            });
        }
        assert_answered(binding, &plugin, ran);
    }
    group.finish();
}

/// Every timed frame must get an answer without fallback. A filter or listing may
/// skip all cells for this plugin, in which case no answer is required.
fn assert_answered(row: &str, plugin: &Plugin, ran: bool) {
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.missed,
            stats.invalid,
            stats.declined,
            stats.cold,
            stats.refused,
            stats.bypassed
        ),
        (0, 0, 0, 0, 0, 0),
        "{row}: the plugin answered every frame and no decision was bypassed: {stats:?}"
    );
    assert!(!ran || stats.answered > 0, "{row}: {stats:?}");
}

/// The declared row receives the prompt's block hashes. The undeclared row receives
/// none, regardless of how many the request carries.
fn prompt(c: &mut Criterion) {
    let runtime = Runtime::new(&OpenDecisions::new()).expect("a runtime");
    let n = 64;
    let fleet = fleet(n);
    let mut view = Vec::with_capacity(n);
    build_view(&fleet, &mut view);
    let pool = pool_of(n);
    let cx = Constraints::default();
    let mut group = c.benchmark_group("policy_grpc/prompt");
    for (row, declared) in [("declared", true), ("undeclared", false)] {
        let served = serve();
        let mut spec = spec(&served, row);
        spec.breaker.cooldown_micros = 0;
        spec.needs.token_hashes = declared;
        let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
        let engine = plugin_engine(&plugin, ALL);
        let mut ran = false;
        for &hashes in &HASHES {
            let held: Vec<u64> = (1..).take(hashes).collect();
            let mut scratch = Scratch::new();
            group.bench_with_input(BenchmarkId::new(row, hashes), &hashes, |b, _| {
                ran = true;
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    let mut facts = facts(seed);
                    facts.block_hashes = black_box(&held);
                    engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
                });
            });
        }
        assert_answered(row, &plugin, ran);
    }
    group.finish();
}

/// An open breaker runs the fallbacks without sending a frame.
fn bypassed(c: &mut Criterion) {
    let runtime = Runtime::new(&OpenDecisions::new()).expect("a runtime");
    let served = serve();
    served.behave(Behaviour::ScoreNan);
    let mut spec = spec(&served, "bypassed");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 1;
    spec.breaker.window_micros = 3_600_000_000;
    spec.breaker.cooldown_micros = 3_600_000_000;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let bound = plugin.bind();
    let filters: Vec<Box<dyn Filter>> = vec![Box::new(GrpcFilter::new(
        Arc::clone(&bound),
        Some(Box::new(Healthy)),
    ))];
    let scorers = vec![WeightedScorer::of(
        Box::new(GrpcScorer::new(
            Arc::clone(&bound),
            Some(Box::new(LeastRequests)),
        )),
        1.0,
    )];
    let mut profile = Profile::of(
        "plugin".into(),
        Box::new(GrpcPicker::new(bound, Some(Box::new(Best)))),
    );
    profile.filters = filters;
    profile.scorers = scorers;
    let engine = engine_of(profile);
    let mut group = c.benchmark_group("policy_grpc/bypassed");
    for &n in &SIZES {
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let pool = pool_of(n);
        let cx = Constraints::default();
        // One invalid answer opens the breaker for the bench's length.
        engine.decide(&facts(0), &pool, &view, &cx, &mut scratch);
        assert_eq!(plugin.stats().breaker_opens, 1);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            let mut seed = 0u64;
            b.iter(|| {
                seed += 1;
                engine.decide(&facts(seed), &pool, black_box(&view), &cx, &mut scratch)
            });
        });
    }
    let stats = plugin.stats();
    assert_eq!(stats.invalid, 1, "one frame in all: {stats:?}");
    group.finish();
}

/// The host tries to queue a listed event. With no event kinds listed, the plugin
/// has no `Observe` stream and the host queues no event.
fn observe(c: &mut Criterion) {
    let runtime = Runtime::new(&OpenDecisions::new()).expect("a runtime");
    let served = serve();
    let lease = Lease::default();
    let target = Target::default();

    let plugin = Plugin::load(&runtime, spec(&served, "observer")).expect("the plugin loads");
    let engine = plugin_engine(&plugin, ALL);
    let mut ran = false;
    c.bench_function("policy_grpc/observe", |b| {
        ran = true;
        b.iter(|| engine.on_dispatched(black_box(&lease), &target, Side::Single, 3));
    });
    let stats = plugin.stats();
    assert!(
        !ran || stats.observed + stats.observe_dropped > 0,
        "{stats:?}"
    );

    let mut unlisted = spec(&served, "unheard");
    unlisted.observes = EventSet::NONE;
    let plugin = Plugin::load(&runtime, unlisted).expect("the plugin loads");
    let engine = plugin_engine(&plugin, ALL);
    c.bench_function("policy_grpc/unheard", |b| {
        b.iter(|| engine.on_dispatched(black_box(&lease), &target, Side::Single, 3));
    });
    let stats = plugin.stats();
    assert_eq!((stats.observed, stats.observe_dropped), (0, 0), "{stats:?}");
}

fn native(c: &mut Criterion) {
    let engine = native_engine();
    let mut group = c.benchmark_group("policy_grpc/native");
    for &n in &SIZES {
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let pool = pool_of(n);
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

criterion_group!(benches, decide, bypassed, observe, native, prompt);
criterion_main!(benches);
