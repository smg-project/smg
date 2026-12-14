//! `common/preset.rs` times `bucket` on the same fleet as the other presets at all three sizes.
//! The `decision` gate is at its time limit, so the preset and prefill bookings run
//! separately. `.github/bench-gates/grand-central-engine-bucket.toml` runs this binary
//! three times per side.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

mod common;
#[path = "common/preset.rs"]
mod preset;

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use common::{build_view, engine_of, fleet};
use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
};
use preset::SIZES;
use smg_grand_central::{
    engine::{Constraints, Phase, PoolFacts, RequestFacts, Scratch},
    stages::Lifecycle,
    tracking::{Lease, Membership},
};

/// Repeat removals well within the ten-second fence.
const RETOLD: Duration = Duration::from_secs(1);

fn decide(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/decide");
    preset::rows(&mut group, "bucket");
    bucket_prefill(&mut group);
    bucket_prefill_stale(&mut group);
    bucket_prefill_models(&mut group);
    bucket_prefill_parted(&mut group);
    group.finish();
}

/// At one booking per millisecond, the five-second window holds about 5,000 bookings.
/// Once full, one expires per decision. Each interval ends with a cut check. After the
/// first cut, this fixed fleet keeps its ranges while the token share per worker stays
/// within a factor of two of the last cut. Prompt sizes span the ranges to vary the owner.
fn bucket_prefill(group: &mut BenchmarkGroup<'_, WallTime>) {
    for &n in &SIZES {
        let engine = engine_of("bucket");
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let mut seed = 0u64;
        group.bench_with_input(BenchmarkId::new("bucket_prefill", n), &n, |b, _| {
            b.iter(|| {
                seed += 1;
                let now_micros = 1_000_000 + seed * 1_000;
                let tokens = (seed.wrapping_mul(2_654_435_761) % 4_096) as u32;
                let mut facts = RequestFacts::default();
                facts.model = "m";
                facts.phase = Phase::Prefill;
                facts.prompt_tokens = tokens;
                facts.seed = seed;
                facts.now_micros = now_micros;
                let decision = engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch);
                let mut lease = Lease::default();
                lease.tokens = tokens;
                lease.issued_micros = now_micros;
                engine.on_decision_issued(&lease, &decision);
                decision
            });
        });
    }
}

/// The first decision lists the fleet. After removal the stale view still passes that
/// worker through the filters. While fenced, it stays unlisted and only the other
/// survivors get seats.
fn bucket_prefill_stale(group: &mut BenchmarkGroup<'_, WallTime>) {
    for &n in &SIZES {
        let engine = engine_of("bucket");
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let mut listing = RequestFacts::default();
        listing.model = "m";
        listing.phase = Phase::Prefill;
        listing.now_micros = 1_000_000;
        black_box(engine.decide(&listing, &pool, &view, &cx, &mut scratch));
        // Leave about half the view after the removed row.
        let gone = view[n / 2..]
            .iter()
            .find(|row| row.health.healthy)
            .expect("a healthy row in the view's second half")
            .id;
        engine.on_membership(&Membership::Removed(gone));
        let mut told = Instant::now();
        let mut seed = 0u64;
        group.bench_with_input(BenchmarkId::new("bucket_prefill_stale", n), &n, |b, _| {
            b.iter(|| {
                seed += 1;
                if seed.is_multiple_of(256) && told.elapsed() >= RETOLD {
                    engine.on_membership(&Membership::Removed(gone));
                    told = Instant::now();
                }
                let now_micros = 1_000_000 + seed * 1_000;
                let tokens = (seed.wrapping_mul(2_654_435_761) % 4_096) as u32;
                let mut facts = RequestFacts::default();
                facts.model = "m";
                facts.phase = Phase::Prefill;
                facts.prompt_tokens = tokens;
                facts.seed = seed;
                facts.now_micros = now_micros;
                let decision = engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch);
                let mut lease = Lease::default();
                lease.tokens = tokens;
                lease.issued_micros = now_micros;
                engine.on_decision_issued(&lease, &decision);
                decision
            });
        });
    }
}

/// Separate fleets measure what more models add to placement. Decisions find partitions
/// by model name, but leases name no model. A booking takes one guard at a time for
/// every partition listing its worker, all 64 once the shared fleet is fully listed.
fn bucket_prefill_models(group: &mut BenchmarkGroup<'_, WallTime>) {
    const MODELS: usize = 64;
    let n = 8;
    for (name, shared) in [
        ("bucket_prefill_64_models", false),
        ("bucket_prefill_64_models_shared", true),
    ] {
        let engine = engine_of("bucket");
        let fleet = fleet(MODELS * n);
        let mut rows = Vec::with_capacity(MODELS * n);
        build_view(&fleet, &mut rows);
        // Positions are local to each model's view.
        let views: Vec<(String, Vec<_>)> = rows
            .chunks(n)
            .enumerate()
            .map(|(at, own)| {
                let mut view = if shared {
                    rows[..n].to_vec()
                } else {
                    own.to_vec()
                };
                for (position, row) in view.iter_mut().enumerate() {
                    row.position = position as u32;
                }
                (format!("model-{at:02}"), view)
            })
            .collect();
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let mut seed = 0u64;
        group.bench_with_input(BenchmarkId::new(name, n), &n, |b, _| {
            b.iter(|| {
                seed += 1;
                let now_micros = 1_000_000 + seed * 1_000;
                let tokens = (seed.wrapping_mul(2_654_435_761) % 4_096) as u32;
                let (model, view) = &views[seed as usize % MODELS];
                let mut facts = RequestFacts::default();
                facts.model = model.as_str();
                facts.phase = Phase::Prefill;
                facts.prompt_tokens = tokens;
                facts.seed = seed;
                facts.now_micros = now_micros;
                let decision = engine.decide(&facts, &pool, black_box(view), &cx, &mut scratch);
                let mut lease = Lease::default();
                lease.tokens = tokens;
                lease.issued_micros = now_micros;
                engine.on_decision_issued(&lease, &decision);
                decision
            });
        });
    }
}

/// A join in the middle or two ranks per worker break the listing order. After the
/// first mismatch, placement must find workers by ID without scanning the listing.
fn bucket_prefill_parted(group: &mut BenchmarkGroup<'_, WallTime>) {
    let fleet = fleet(512);
    let mut whole = Vec::with_capacity(512);
    build_view(&fleet, &mut whole);
    let mut before = whole.clone();
    before.remove(256);
    let mut twice = Vec::with_capacity(512);
    for row in &whole[..256] {
        for rank in 0..2 {
            let mut row = *row;
            row.dp_rank = rank;
            row.dp_size = 2;
            twice.push(row);
        }
    }
    for view in [&mut before, &mut twice] {
        for (position, row) in view.iter_mut().enumerate() {
            row.position = position as u32;
        }
    }
    for (name, workers, listed, view) in [
        ("bucket_prefill_joined", 512usize, &before, &whole),
        ("bucket_prefill_two_rows", 256usize, &twice, &twice),
    ] {
        let engine = engine_of("bucket");
        let mut scratch = Scratch::new();
        let cx = Constraints::default();
        let facts_of = |tokens: u32, seed: u64, now_micros: u64| {
            let mut request_facts = RequestFacts::default();
            request_facts.model = "m";
            request_facts.phase = Phase::Prefill;
            request_facts.prompt_tokens = tokens;
            request_facts.seed = seed;
            request_facts.now_micros = now_micros;
            request_facts
        };
        let pool_of = |rows: usize| {
            let mut pool_facts = PoolFacts::default();
            pool_facts.pool_size = rows as u32;
            pool_facts.generation = 1;
            pool_facts
        };
        // One decision lists the model's workers in the order of `listed`.
        black_box(engine.decide(
            &facts_of(0, 0, 1_000_000),
            &pool_of(listed.len()),
            listed,
            &cx,
            &mut scratch,
        ));
        let pool = pool_of(view.len());
        let mut seed = 0u64;
        group.bench_with_input(BenchmarkId::new(name, workers), &workers, |b, _| {
            b.iter(|| {
                seed += 1;
                let now_micros = 1_000_000 + seed * 1_000;
                let tokens = (seed.wrapping_mul(2_654_435_761) % 4_096) as u32;
                let facts = facts_of(tokens, seed, now_micros);
                let decision = engine.decide(&facts, &pool, black_box(view), &cx, &mut scratch);
                let mut lease = Lease::default();
                lease.tokens = tokens;
                lease.issued_micros = now_micros;
                engine.on_decision_issued(&lease, &decision);
                decision
            });
        });
    }
}

criterion_group!(benches, decide);
criterion_main!(benches);
