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

use std::{hint::black_box, time::Instant};

use common::{build_view, fleet, WorkerState};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use smg_grand_central::{
    document::PolicySpec,
    engine::{
        Candidate, Constraints, Identity, Phase, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    },
    policies::consistent_hashing::Ring,
};

const SIZES: [usize; 3] = [8, 64, 512];

fn build_encode_view(fleet: &[WorkerState], out: &mut Vec<Candidate>) {
    build_view(fleet, out);
    for row in out.iter_mut() {
        row.role = Role::Encode;
        row.ec_compatible = true;
        row.vision = true;
    }
}

fn epd(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/epd");
    for preset in ["consistent_hashing", "least_load", "round_robin"] {
        let engine = PolicySpec::epd_presets(preset, "round_robin", "round_robin")
            .expect("an epd spec of this build")
            .validate()
            .expect("the epd spec validates");
        for &n in &SIZES {
            let fleet = fleet(n);
            let mut view = Vec::with_capacity(n);
            build_encode_view(&fleet, &mut view);
            let mut scratch = Scratch::new();
            let mut pool = PoolFacts::default();
            pool.pool_size = n as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            for items in [1u64, 4, 16] {
                group.throughput(Throughput::Elements(items));
                group.bench_with_input(
                    BenchmarkId::new(format!("{preset}/{items}"), n),
                    &n,
                    |b, _| {
                        let mut seed = 0u64;
                        b.iter(|| {
                            seed += 1;
                            let mut picked = 0u32;
                            for item in 0..items {
                                let key = (seed * 16 + item).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                                let mut facts = RequestFacts::default();
                                facts.model = "m";
                                facts.phase = Phase::Encode;
                                facts.session_key = Identity::hashed(key | 1);
                                facts.seed = seed ^ item;
                                facts.now_micros = 1_000_000;
                                let decision = engine.decide(
                                    &facts,
                                    &pool,
                                    black_box(&view),
                                    &cx,
                                    &mut scratch,
                                );
                                picked += decision.pick().map_or(0, |p| p.targets.len() as u32);
                            }
                            picked
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

fn ring(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/ring");
    for &n in &SIZES {
        let members: Vec<(WorkerId, u32)> = (0..n as u64)
            .map(|i| (WorkerId(1_000 + i), 1_000 + i as u32))
            .collect();
        let now = Instant::now();
        group.bench_with_input(BenchmarkId::new("learn", n), &n, |b, _| {
            b.iter(|| {
                let mut ring = Ring::new();
                ring.learn(black_box(&members).iter().copied(), now);
                ring.len()
            });
        });
        group.bench_with_input(BenchmarkId::new("learn_one_at_a_time", n), &n, |b, _| {
            b.iter(|| {
                let mut ring = Ring::new();
                for &(id, key) in black_box(&members) {
                    ring.add(id, key);
                }
                ring.len()
            });
        });
        let mut ring = Ring::new();
        ring.learn(members.iter().copied(), now);
        let newcomer = WorkerId(1);
        group.bench_with_input(BenchmarkId::new("add_remove", n), &n, |b, _| {
            b.iter(|| {
                ring.add(black_box(newcomer), 1);
                ring.remove(newcomer, now);
                ring.len()
            });
        });
    }
    group.finish();
}

criterion_group!(benches, epd, ring);
criterion_main!(benches);
