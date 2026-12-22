//! Linking these pair entries into `epd` would prevent whole-binary optimization from inlining the
//! profile run in its per-item decisions.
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
    engine::{
        Candidate, Constraints, EncodeItems, EncodePlaced, EncodePool, EncoderFacts, Identity,
        PairPools, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    },
    store::EncodeHandoff,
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

fn encode_pair(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/encode_pair");
    for preset in ["consistent_hashing", "least_load"] {
        let engine = PolicySpec::epd_presets(preset, "least_load", "least_load")
            .expect("an epd spec of this build")
            .validate()
            .expect("the epd spec validates");
        for &n in &SIZES {
            let prefills = side_view(n / 4, Role::Prefill, 10_000);
            let decodes = side_view(n - n / 4, Role::Decode, 20_000);
            let encoders = side_view((n / 8).max(1), Role::Encode, 30_000);
            let mut encoder = EncoderFacts::default();
            encoder.class = 1;
            encoder.handoff = EncodeHandoff::Push;
            encoder.references = false;
            let of_encoders = vec![encoder; encoders.len()];
            let prefill_classes = vec![1u32; prefills.len()];
            let mut pools = PairPools::default();
            pools.prefills = &prefills;
            pools.decodes = &decodes;
            let mut encode = EncodePool::default();
            encode.encoders = &encoders;
            encode.facts = &of_encoders;
            encode.prefill_classes = &prefill_classes;
            encode.affinity = &[];
            let mut pool = PoolFacts::default();
            pool.pool_size = prefills.len() as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            let mut scratch = Scratch::new();
            let mut placed = EncodePlaced::new();
            let facts_of = |seed: u64| {
                let mut facts = RequestFacts::default();
                facts.model = "m";
                facts.media.images = 1;
                facts.seed = seed;
                facts.now_micros = 1_000_000;
                facts
            };
            if preset == "consistent_hashing" {
                group.bench_with_input(BenchmarkId::new("pair_alone", n), &n, |b, _| {
                    let mut seed = 0u64;
                    b.iter(|| {
                        seed += 1;
                        engine.decide_pair(
                            &facts_of(seed),
                            &pool,
                            black_box(pools),
                            &cx,
                            &cx,
                            &mut scratch,
                        )
                    });
                });
            }
            for items in [0usize, 1, 4] {
                group.bench_with_input(
                    BenchmarkId::new(format!("{preset}/{items}"), n),
                    &n,
                    |b, _| {
                        let mut seed = 0u64;
                        let mut keys = vec![Identity::NONE; items];
                        b.iter(|| {
                            seed += 1;
                            for (item, key) in (0u64..).zip(keys.iter_mut()) {
                                let hash = (seed * 16 + item).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                                *key = Identity::hashed(hash | 1);
                            }
                            let mut asked = EncodeItems::default();
                            asked.keys = &keys;
                            asked.one = None;
                            asked.references = false;
                            asked.decode_images = false;
                            asked.ring = None;
                            let decision = engine.decide_encode_pair(
                                &facts_of(seed),
                                &pool,
                                black_box(pools),
                                black_box(encode),
                                asked,
                                &cx,
                                &cx,
                                &cx,
                                &mut scratch,
                                &mut placed,
                            );
                            black_box(placed.encoders().len());
                            decision
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

fn left_out(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/encode_pair");
    let engine = PolicySpec::epd_presets("consistent_hashing", "least_load", "least_load")
        .expect("an epd spec of this build")
        .validate()
        .expect("the epd spec validates");
    for &n in &SIZES {
        let prefills = side_view(n / 4, Role::Prefill, 10_000);
        let mut decodes = side_view(n - n / 4, Role::Decode, 20_000);
        let mut encoders = side_view((n / 8).max(2), Role::Encode, 30_000);
        for row in decodes.iter_mut().skip(1).step_by(2) {
            row.vision = false;
        }
        for row in encoders.iter_mut().skip(1).step_by(2) {
            row.health.healthy = false;
        }
        for (name, first) in [("left_out", 1u32), ("far", 1 << 20)] {
            let of_encoders: Vec<EncoderFacts> = (0..encoders.len() as u32)
                .map(|at| {
                    let mut encoder = EncoderFacts::default();
                    encoder.class = first + at % 2;
                    encoder.handoff = EncodeHandoff::Push;
                    encoder.references = false;
                    encoder
                })
                .collect();
            let prefill_classes: Vec<u32> = (0..prefills.len() as u32)
                .map(|at| first + at % 2)
                .collect();
            let mut pools = PairPools::default();
            pools.prefills = &prefills;
            pools.decodes = &decodes;
            let mut encode = EncodePool::default();
            encode.encoders = &encoders;
            encode.facts = &of_encoders;
            encode.prefill_classes = &prefill_classes;
            encode.affinity = &[];
            let mut pool = PoolFacts::default();
            pool.pool_size = prefills.len() as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            let mut scratch = Scratch::new();
            let mut placed = EncodePlaced::new();
            group.bench_with_input(BenchmarkId::new(format!("{name}/1"), n), &n, |b, _| {
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    let mut facts = RequestFacts::default();
                    facts.model = "m";
                    facts.media.images = 1;
                    facts.seed = seed;
                    facts.now_micros = 1_000_000;
                    let keys = [Identity::hashed(
                        (seed * 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
                    )];
                    let mut asked = EncodeItems::default();
                    asked.keys = &keys;
                    asked.one = None;
                    asked.references = false;
                    asked.decode_images = true;
                    asked.ring = None;
                    let decision = engine.decide_encode_pair(
                        &facts,
                        &pool,
                        black_box(pools),
                        black_box(encode),
                        asked,
                        &cx,
                        &cx,
                        &cx,
                        &mut scratch,
                        &mut placed,
                    );
                    black_box(placed.encoders().len());
                    decision
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, encode_pair, left_out);
criterion_main!(benches);
