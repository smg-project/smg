//! Compare one and eight threads sharing an engine and view. Use the slowest thread's
//! wall time per decision. `passthrough` takes no stage lock and serves as the control.
//! The separate target keeps the `decision` gate single-threaded.
//!
//! Booking each pick keeps writes at the pace of reads. Bookings postdate every sample
//! to model credits held between reports under load.
//!
//! - `round_robin_hits` rotates one exclusion to spread hits across survivor sets
//!   after the first claim for each set.
//! - `round_robin_churn` draws three exclusions. Most sets have been forgotten,
//!   so claims exercise the shared count.
//! - `least_load_rising` interleaves timestamps across lanes. Past the rank's bound,
//!   folding takes the oldest across lanes, whereas tied timestamps drain one lane.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

#[path = "../common/mod.rs"]
mod common;

use std::{
    hint::black_box,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smg_grand_central::{
    engine::{Candidate, Constraints, Engine, PoolFacts, RequestFacts, Scratch},
    stages::Lifecycle,
    tracking::{Lease, Side},
};

const PRESETS: [&str; 6] = [
    "least_load",
    "least_load_rising",
    "round_robin",
    "round_robin_hits",
    "round_robin_churn",
    "passthrough",
];

/// The golden-ratio multiplier mixes the seed for the last two exclusions.
const DRAW_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const THREADS: [usize; 2] = [1, 8];
const SIZES: [usize; 2] = [64, 512];

/// The rising rows' clock: every booking of every thread a later instant.
static CLOCK: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct Shape {
    exclusions: usize,
    rising: bool,
}

/// Each thread warms its own scratch outside the timed interval and uses a separate seed range.
fn decide_and_book(
    engine: &Engine,
    view: &[Candidate],
    pool: &PoolFacts<'_>,
    cx: &Constraints<'_>,
    thread: u64,
    iters: u64,
    shape: Shape,
) -> Duration {
    let mut scratch = Scratch::new();
    let dated = || {
        let mut lease = Lease::default();
        lease.issued_micros = if shape.rising {
            1_000_000 + CLOCK.fetch_add(1, Ordering::Relaxed)
        } else {
            1_000_000
        };
        lease.tokens = 512;
        lease
    };
    let mut seed = thread << 48;
    let decide = |seed: u64, scratch: &mut Scratch| {
        let n = view.len() as u64;
        let z = seed.wrapping_mul(DRAW_MIX);
        let drawn = [
            view[(seed % n) as usize].id,
            view[((z >> 16) % n) as usize].id,
            view[((z >> 32) % n) as usize].id,
        ];
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.prompt_tokens = 512;
        facts.seed = seed;
        facts.now_micros = 1_000_000;
        facts.tried = &drawn[..shape.exclusions];
        let decision = engine.decide(&facts, pool, black_box(view), cx, scratch);
        if let Some(target) = decision.pick().and_then(|p| p.targets.first()) {
            engine.on_dispatched(&dated(), target, Side::Single, 0);
        }
        black_box(&decision);
    };
    seed += 1;
    decide(seed, &mut scratch);
    let start = Instant::now();
    for _ in 0..iters {
        seed += 1;
        decide(seed, &mut scratch);
    }
    start.elapsed()
}

fn decide_threads(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_threads");
    for preset in PRESETS {
        let engine = common::engine_of(
            preset
                .strip_suffix("_churn")
                .or_else(|| preset.strip_suffix("_hits"))
                .or_else(|| preset.strip_suffix("_rising"))
                .unwrap_or(preset),
        );
        let shape = Shape {
            exclusions: match preset {
                "round_robin_churn" => 3,
                "round_robin_hits" => 1,
                _ => 0,
            },
            rising: preset.ends_with("_rising"),
        };
        for &n in &SIZES {
            let fleet = common::fleet(n);
            let mut view = Vec::with_capacity(n);
            common::build_view(&fleet, &mut view);
            let mut pool = PoolFacts::default();
            pool.pool_size = n as u32;
            pool.generation = 1;
            let cx = Constraints::default();
            for &threads in &THREADS {
                group.bench_with_input(
                    BenchmarkId::new(format!("{preset}/{threads}"), n),
                    &n,
                    |b, _| {
                        b.iter_custom(|iters| {
                            thread::scope(|s| {
                                let deciders: Vec<_> = (0..threads as u64)
                                    .map(|t| {
                                        let (engine, view, pool, cx) = (&engine, &view, &pool, &cx);
                                        s.spawn(move || {
                                            decide_and_book(engine, view, pool, cx, t, iters, shape)
                                        })
                                    })
                                    .collect();
                                deciders
                                    .into_iter()
                                    .map(|h| h.join().expect("a deciding thread"))
                                    .max()
                                    .unwrap_or_default()
                            })
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

criterion_group!(benches, decide_threads);
criterion_main!(benches);
