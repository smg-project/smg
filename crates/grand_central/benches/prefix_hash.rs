//! `engine/prefix_hash/<path>/<n>` times a decision keyed by the prompt prefix.
//! Compare `engine/decide/prefix_hash/<n>` on the same fleet with nothing to hash.
//!
//! - `owner` keeps the key. In `passed_over` the owner exceeds the load bound,
//!   so the candidate with the fewest requests in flight wins.
//! - In `levels_owner` the 256-token owner keeps the key. In `levels_passed_over` it
//!   exceeds the bound, so the 64-token owner takes the key before the least-requests fallback.
//! - `owner_after_join` measures `owner` after the lowest healthy row joins last.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

mod common;

use std::hint::black_box;

use common::{build_view, engine_of, fleet};
use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
};
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, Constraints, Engine, PoolFacts, RequestFacts, Scratch},
};

const SIZES: [usize; 3] = [8, 64, 512];

/// The 64-token boundary in blocks of 16 tokens.
const SHALLOW_BLOCKS: usize = 4;

/// The 1,024-token prompt has 64 hashes. The 256-token key folds the first 16 whole blocks.
fn prompt() -> Vec<u64> {
    (1..=64u64)
        .map(|block| block.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect()
}

fn facts(hashes: &[u64], seed: u64) -> RequestFacts<'_> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.prompt_tokens = 1_024;
    facts.block_hashes = hashes;
    facts.seed = seed;
    facts.now_micros = 1_000_000;
    facts
}

fn pool_of(view: &[Candidate]) -> PoolFacts<'static> {
    let mut pool = PoolFacts::default();
    pool.pool_size = view.len() as u32;
    pool.generation = 1;
    pool
}

fn placed(engine: &Engine, view: &[Candidate], hashes: &[u64]) -> usize {
    let decision = engine.decide(
        &facts(hashes, 1),
        &pool_of(view),
        view,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let pick = decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position as usize
}

/// Idle placement identifies the owner. The fleet's initial loads must keep it within its bound.
fn owner_of(engine: &Engine, view: &[Candidate], hashes: &[u64]) -> usize {
    let mut idle = view.to_vec();
    for row in &mut idle {
        row.in_flight = 0;
    }
    let owner = placed(engine, &idle, hashes);
    assert_eq!(
        placed(engine, view, hashes),
        owner,
        "the owner keeps its key over the fleet's loads"
    );
    owner
}

/// The gate also builds on base. Skip both `levels_` cases if the build rejects the boundaries.
fn levelled() -> Option<Engine> {
    let mut spec = PolicySpec::preset("prefix_hash").expect("a preset of this build");
    spec.view.boundaries = vec![64, 256];
    spec.validate().ok()
}

fn decide_over(
    group: &mut BenchmarkGroup<'_, WallTime>,
    path: &str,
    engine: &Engine,
    view: &[Candidate],
    hashes: &[u64],
) {
    let n = view.len();
    let mut scratch = Scratch::new();
    let pool = pool_of(view);
    let cx = Constraints::default();
    group.bench_with_input(BenchmarkId::new(path, n), &n, |b, _| {
        let mut seed = 0u64;
        b.iter(|| {
            seed += 1;
            engine.decide(
                &facts(hashes, seed),
                &pool,
                black_box(view),
                &cx,
                &mut scratch,
            )
        });
    });
}

fn paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/prefix_hash");
    let hashes = prompt();
    for &n in &SIZES {
        // Use a fresh engine per size and configuration because the ring learns from the view.
        for (engine, kept, passed, levels) in [
            (
                Some(engine_of("prefix_hash")),
                "owner",
                "passed_over",
                false,
            ),
            (levelled(), "levels_owner", "levels_passed_over", true),
        ] {
            let Some(engine) = engine else {
                continue;
            };
            let mut view = Vec::with_capacity(n);
            build_view(&fleet(n), &mut view);
            let owner = owner_of(&engine, &view, &hashes);
            let shallow = levels.then(|| owner_of(&engine, &view, &hashes[..SHALLOW_BLOCKS]));
            decide_over(&mut group, kept, &engine, &view, &hashes);
            view[owner].in_flight = 1_000;
            let landed = placed(&engine, &view, &hashes);
            assert_ne!(landed, owner, "the owner is passed over");
            if let Some(shallow) = shallow {
                assert_ne!(shallow, owner, "the two boundaries' keys have two owners");
                assert_eq!(
                    landed, shallow,
                    "the shallower boundary's owner takes the key"
                );
            }
            decide_over(&mut group, passed, &engine, &view, &hashes);
        }
        let engine = engine_of("prefix_hash");
        let mut view = Vec::with_capacity(n);
        build_view(&fleet(n), &mut view);
        let lowest = view
            .iter()
            .position(|row| row.health.healthy)
            .expect("a healthy row");
        let mut late = view.clone();
        late.remove(lowest);
        for (position, row) in late.iter_mut().enumerate() {
            row.position = position as u32;
        }
        placed(&engine, &late, &hashes);
        placed(&engine, &view, &hashes);
        decide_over(&mut group, "owner_after_join", &engine, &view, &hashes);
    }
    group.finish();
}

criterion_group!(benches, paths);
criterion_main!(benches);
