#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

#[expect(
    dead_code,
    reason = "this bench builds its engine from the epd presets; `common::engine_of` serves the decision and contention benches"
)]
#[path = "../common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{build_view, fleet};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, Constraints, PairPools, PoolFacts, RequestFacts, Role, Scratch, WorkerId},
};

const SIZES: [usize; 3] = [8, 64, 512];

fn side_view(n: usize, role: Role, first: u64) -> Vec<Candidate> {
    let mut out = Vec::with_capacity(n);
    build_view(&fleet(n), &mut out);
    for row in &mut out {
        row.id = WorkerId(first + u64::from(row.position));
        row.key = (first + u64::from(row.position)) as u32;
        row.role = role;
        row.health.healthy = true;
        row.pair_class = 1;
        row.has_capacity = true;
        row.has_room = true;
        row.vision = true;
    }
    out
}

fn decode_later(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/decode_later");
    let engine = PolicySpec::epd_presets("consistent_hashing", "least_load", "least_load")
        .expect("an epd spec of this build")
        .validate()
        .expect("the epd spec validates");
    for &n in &SIZES {
        let prefills = side_view(n / 4, Role::Prefill, 10_000);
        let decodes = side_view(n - n / 4, Role::Decode, 20_000);
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = &decodes;
        let mut pool = PoolFacts::default();
        pool.pool_size = decodes.len() as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let mut scratch = Scratch::new();
        let held = &prefills[prefills.len() / 2];
        let held = (held.id, held.position);
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            let mut seed = 0u64;
            b.iter(|| {
                seed += 1;
                let mut facts = RequestFacts::default();
                facts.model = "m";
                facts.seed = seed;
                facts.now_micros = 1_000_000;
                engine.decide_decode(
                    &facts,
                    &pool,
                    black_box(pools),
                    held,
                    None,
                    &cx,
                    &mut scratch,
                )
            });
        });
    }
    group.finish();
}

fn decode_later_round_robin(c: &mut Criterion) {
    decode_later_handed(c, "round_robin", "kept");
}

fn decode_later_passthrough(c: &mut Criterion) {
    decode_later_handed(c, "passthrough", "handed");
}

fn decode_later_handed(c: &mut Criterion, decode: &str, handed: &str) {
    let mut group = c.benchmark_group(format!("engine/decode_later_{decode}"));
    let engine = PolicySpec::pair_presets("round_robin", decode)
        .expect("a pair spec of this build")
        .validate()
        .expect("the pair spec validates");
    for &n in &SIZES {
        let prefills = side_view(n / 4, Role::Prefill, 10_000);
        let decodes = side_view(n - n / 4, Role::Decode, 20_000);
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = &decodes;
        let mut pool = PoolFacts::default();
        pool.pool_size = decodes.len() as u32;
        pool.generation = 1;
        let (cx, mut scratch) = (Constraints::default(), Scratch::new());
        let held = &prefills[prefills.len() / 2];
        let held = (held.id, held.position);
        let first = &decodes[decodes.len() / 2];
        let first = Some((first.id, first.dp_rank));
        for (name, first) in [(handed, first), ("picked", None)] {
            let mut facts = RequestFacts::default();
            facts.model = "m";
            facts.now_micros = 1_000_000;
            group.bench_with_input(BenchmarkId::new(name, n), &n, |b, _| {
                b.iter(|| {
                    engine.decide_decode(
                        &facts,
                        &pool,
                        black_box(pools),
                        held,
                        first,
                        &cx,
                        &mut scratch,
                    )
                });
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    decode_later,
    decode_later_round_robin,
    decode_later_passthrough
);
criterion_main!(benches);
