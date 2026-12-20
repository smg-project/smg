#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

#[path = "../common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{build_view, engine_of, fleet};
use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
};
use smg_grand_central::engine::{
    Candidate, Constraints, Decision, Engine, Identity, LiftedVeto, PoolFacts, RequestFacts,
    Scratch,
};

const SIZES: [usize; 3] = [8, 64, 512];

const KEYS: u64 = 64;

fn facts(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.prompt_tokens = 512;
    facts.seed = seed;
    facts.session_key = Identity::hashed(1 + seed % KEYS);
    facts.now_micros = 1_000_000;
    facts
}

fn pool_of(view: &[Candidate]) -> PoolFacts<'static> {
    let mut pool = PoolFacts::default();
    pool.pool_size = view.len() as u32;
    pool.generation = 1;
    pool.reported = true;
    pool
}

fn decide_over(
    group: &mut BenchmarkGroup<'_, WallTime>,
    path: &str,
    engine: &Engine,
    view: &[Candidate],
) {
    let n = view.len();
    let mut scratch = Scratch::new();
    let pool = pool_of(view);
    let cx = Constraints::default();
    group.bench_with_input(BenchmarkId::new(path, n), &n, |b, _| {
        let mut seed = 0u64;
        b.iter(|| {
            seed += 1;
            engine.decide(&facts(seed), &pool, black_box(view), &cx, &mut scratch)
        });
    });
}

fn paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/vetoed");
    for &n in &SIZES {
        // An engine a size: the ring learns its members from the view.
        let engine = engine_of("consistent_hashing");
        let mut view = Vec::with_capacity(n);
        build_view(&fleet(n), &mut view);
        decide_over(&mut group, "kept_key", &engine, &view);
        for row in &mut view {
            row.health.overloaded = true;
        }
        // The ids stand only on an engine that keeps a key over the veto:
        // a shed is no base to time a kept pick against.
        let kept = matches!(
            engine.decide(
                &facts(1),
                &pool_of(&view),
                &view,
                &Constraints::default(),
                &mut Scratch::new(),
            ),
            Decision::Pick(pick) if pick.trace.lifted == LiftedVeto::Overload
        );
        if kept {
            decide_over(&mut group, "kept_key_over", &engine, &view);
        }
    }
    group.finish();
}

criterion_group!(benches, paths);
criterion_main!(benches);
