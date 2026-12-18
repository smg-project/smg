//! Measure a full sent-prefix predictor. Reads include folding keys into the caller's
//! buffer for `deepest`. A turn also calls `record` with those keys at a new tick.
//!
//! The shared eight-block head counts toward each request's 64 blocks. Replaying in
//! send order makes each request's path the oldest on its turn. A repeat adds no
//! blocks. A grown turn adds four new tail blocks and evicts four old ones.
//!
//! Cold reads miss on that predictor. Cold turns use a separate full predictor per
//! request length with no shared blocks. Each new request displaces the oldest.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion};
use smg_grand_central::{engine::WorkerId, tracking::PrefixPredictor};

/// The namespace of every request.
const SEED: u64 = 0;
const REQUESTS: usize = 4_096;
const WORKERS: u64 = 8;
const BLOCKS: u64 = 64;
const HEAD: u64 = 8;
const GROWN: u64 = 4;
/// The blocks the second predictor holds for each length of a cold turn.
const COLD_BLOCKS: u64 = 131_072;

fn mix(mut bits: u64) -> u64 {
    bits ^= bits >> 30;
    bits = bits.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    bits ^= bits >> 27;
    bits = bits.wrapping_mul(0x94D0_49BB_1331_11EB);
    bits ^ (bits >> 31)
}

fn block(request: u64, turn: u64, at: u64) -> u64 {
    mix(mix(mix(request) ^ turn) ^ at)
}

fn request(of: usize, turn: u64) -> Vec<u64> {
    let of = of as u64;
    let head = (0..HEAD).map(|at| block(u64::MAX, 0, at));
    let own = (HEAD..BLOCKS - GROWN).map(|at| block(of, 0, at));
    let grown = (BLOCKS - GROWN..BLOCKS).map(|at| block(of, turn, at));
    head.chain(own).chain(grown).collect()
}

fn apart(of: u64, blocks: u64) -> Vec<u64> {
    (0..blocks).map(|at| block(of, u64::MAX, at)).collect()
}

fn worker(of: usize) -> WorkerId {
    WorkerId(of as u64 % WORKERS)
}

fn read(held: &PrefixPredictor, keys: &mut Vec<u64>, request: &[u64]) -> u32 {
    PrefixPredictor::fold_into(keys, SEED, request);
    held.deepest(keys).blocks()
}

fn write(held: &mut PrefixPredictor, keys: &[u64], worker: WorkerId, tick: &mut u16) {
    *tick = tick.wrapping_add(1);
    held.record(keys, worker, *tick);
}

fn sent_before() -> PrefixPredictor {
    let mut predictor = PrefixPredictor::new(usize::MAX);
    let (mut keys, mut tick) = (Vec::new(), 0);
    for of in 0..REQUESTS {
        PrefixPredictor::fold_into(&mut keys, SEED, &request(of, 1));
        write(&mut predictor, &keys, worker(of), &mut tick);
    }
    predictor.set_bound(predictor.len());
    predictor
}

/// Return the full predictor and the number of requests already recorded.
fn cold(blocks: u64) -> (PrefixPredictor, u64) {
    let held = COLD_BLOCKS / blocks;
    let mut predictor = PrefixPredictor::new(usize::MAX);
    let (mut keys, mut tick) = (Vec::new(), 0);
    for of in 0..held {
        PrefixPredictor::fold_into(&mut keys, SEED, &apart(of, blocks));
        write(&mut predictor, &keys, WorkerId(of % WORKERS), &mut tick);
    }
    predictor.set_bound(predictor.len());
    (predictor, held)
}

fn predictor(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_predictor");
    let requests: Vec<Vec<u64>> = (0..REQUESTS).map(|of| request(of, 1)).collect();
    let never: Vec<Vec<u64>> = (0..REQUESTS)
        .map(|of| apart(u64::MAX - of as u64, BLOCKS))
        .collect();
    let mut held = sent_before();
    let mut next = 0;
    let (mut keys, mut tick) = (Vec::new(), 0);

    group.bench_function("read/sent_before/64", |b| {
        b.iter(|| {
            next = (next + 1) % REQUESTS;
            black_box(read(&held, &mut keys, black_box(&requests[next])))
        });
    });
    group.bench_function("read/cold/64", |b| {
        b.iter(|| {
            next = (next + 1) % REQUESTS;
            black_box(read(&held, &mut keys, black_box(&never[next])))
        });
    });
    next = REQUESTS - 1;
    group.bench_function("turn/sent_before/64", |b| {
        b.iter(|| {
            next = (next + 1) % REQUESTS;
            let depth = read(&held, &mut keys, black_box(&requests[next]));
            write(&mut held, &keys, worker(next), &mut tick);
            black_box(depth)
        });
    });
    let mut turn = 2;
    group.bench_function("turn/grown/64", |b| {
        b.iter_batched(
            || {
                next = (next + 1) % REQUESTS;
                turn += u64::from(next == 0);
                (request(next, turn), worker(next))
            },
            |(request, worker)| {
                let depth = read(&held, &mut keys, &request);
                write(&mut held, &keys, worker, &mut tick);
                black_box(depth)
            },
            BatchSize::SmallInput,
        );
    });
    for blocks in [64, 256] {
        let (mut held, mut of) = cold(blocks);
        group.bench_function(format!("turn/cold/{blocks}"), |b| {
            b.iter_batched(
                || {
                    of += 1;
                    (apart(of, blocks), WorkerId(of % WORKERS))
                },
                |(request, worker)| {
                    let depth = read(&held, &mut keys, &request);
                    write(&mut held, &keys, worker, &mut tick);
                    black_box(depth)
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, predictor);
criterion_main!(benches);
