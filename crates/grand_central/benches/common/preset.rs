use std::hint::black_box;

use criterion::{measurement::WallTime, BenchmarkGroup, BenchmarkId};
use smg_grand_central::engine::{Constraints, PoolFacts, RequestFacts, Scratch};

use crate::common::{build_view, engine_of, fleet};

pub const SIZES: [usize; 3] = [8, 64, 512];

pub fn rows(group: &mut BenchmarkGroup<'_, WallTime>, preset: &str) {
    let engine = engine_of(preset);
    for &n in &SIZES {
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        pool.reported = true;
        let cx = Constraints::default();
        group.bench_with_input(BenchmarkId::new(preset, n), &n, |b, _| {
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
