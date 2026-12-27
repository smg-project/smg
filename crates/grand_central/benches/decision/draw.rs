#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

#[path = "../common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{build_view, engine_of, fleet};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smg_grand_central::engine::{Candidate, Constraints, PoolFacts, RequestFacts, Scratch};

const SIZES: [usize; 6] = [4, 8, 16, 32, 64, 512];

const DRAWING: [&str; 4] = ["passthrough", "random", "round_robin", "power_of_two"];

type Refused = fn(usize) -> bool;

const FLEETS: [(&str, Refused); 3] = [
    ("ready", |_| false),
    ("seventeenth", |row| row % 17 == 5),
    ("half", |row| row % 2 == 1),
];

fn view_of(n: usize, refused: Refused) -> Vec<Candidate> {
    let mut view = Vec::with_capacity(n);
    build_view(&fleet(n), &mut view);
    for (row, candidate) in view.iter_mut().enumerate() {
        candidate.health.healthy = !refused(row);
    }
    view
}

fn draw(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/draw");
    for preset in DRAWING {
        let engine = engine_of(preset);
        for (name, refused) in FLEETS {
            for &n in &SIZES {
                let view = view_of(n, refused);
                let mut scratch = Scratch::new();
                let mut pool = PoolFacts::default();
                pool.pool_size = n as u32;
                pool.generation = 1;
                let cx = Constraints::default();
                let id = BenchmarkId::new(format!("{preset}/{name}"), n);
                group.bench_with_input(id, &n, |b, _| {
                    let mut seed = 0u64;
                    b.iter(|| {
                        seed += 1;
                        let mut facts = RequestFacts::default();
                        facts.model = "m";
                        facts.prompt_tokens = 512;
                        facts.seed = seed;
                        facts.now_micros = 1_000_000;
                        engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
                    });
                });
            }
        }
    }
    group.finish();
}

criterion_group!(benches, draw);
criterion_main!(benches);
