//! Run: `cargo bench -p smg-gateway-benches --features test-util --bench dispatch_tickets`.

use std::{
    hint::black_box,
    panic::resume_unwind,
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use smg::routers::grpc::{backend_client::BasicWorkerBuilder, dispatch_ticket_life};
use smg_worker::identity::basic::Worker;

const PROMPT_TOKENS: u64 = 4_096;

fn bench_ticket_life(c: &mut Criterion) {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://worker:8000").build());
    let mut group = c.benchmark_group("dispatch_tickets");
    for threads in [1_usize, 8, 32] {
        group.throughput(Throughput::Elements(threads as u64));
        group.bench_function(format!("one_worker/{threads}_threads"), |b| {
            b.iter_custom(|rounds| {
                let barrier = Barrier::new(threads);
                let span = thread::scope(|scope| {
                    let stamped: Vec<_> = (0..threads)
                        .map(|_| {
                            scope.spawn(|| {
                                barrier.wait();
                                let started = Instant::now();
                                for _ in 0..rounds {
                                    dispatch_ticket_life(black_box(&worker), PROMPT_TOKENS);
                                }
                                (started, Instant::now())
                            })
                        })
                        .collect();
                    stamped
                        .into_iter()
                        .map(|thread| thread.join().unwrap_or_else(|panic| resume_unwind(panic)))
                        .reduce(|(first, last), (started, ended)| {
                            (first.min(started), last.max(ended))
                        })
                });
                span.map_or(Duration::ZERO, |(first, last)| last.duration_since(first))
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_ticket_life);
criterion_main!(benches);
