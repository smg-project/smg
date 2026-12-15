//! Per-request cost of `PriorityScheduler::admit` before dispatch to a backend.
//! Compare the synchronous fast path and the async entry point with `TokenBucket`.
//! At capacity, requests that reach the zero-depth queue get `QueueFull` (HTTP 429).

#![expect(clippy::unwrap_used, clippy::expect_used)]

use std::{
    hint::black_box,
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smg::middleware::{
    scheduler::{
        AdmitOutcome, Class, ClassConfig, PriorityScheduler, PrioritySchedulerYaml,
        RejectionReason, SchedulerPermit, SchedulerSettings,
    },
    TokenBucket,
};
use smg_auth::RequestId;
use tokio::runtime::Builder;
use tokio_util::sync::CancellationToken;

/// Zero reservations isolate capacity limits and avoid the reservation guard at small capacities.
/// Apart from reservations and queue depth, keep each class's defaults.
fn settings(queue_size: u32) -> SchedulerSettings {
    use std::collections::HashMap;

    let mut classes = HashMap::new();
    for c in Class::ALL {
        let mut cfg = ClassConfig::default_for(c);
        cfg.reserved_floor = 0;
        cfg.reserved_per_slot = 0.0;
        cfg.queue_size = queue_size;
        classes.insert(c, cfg);
    }
    let yaml = PrioritySchedulerYaml {
        classes,
        tenant_policies: HashMap::new(),
    };
    SchedulerSettings::from_cli_and_yaml(true, Class::Default, 32, Some(&yaml)).unwrap()
}

fn rid(s: &str) -> RequestId {
    RequestId(s.to_string())
}

/// With a free slot, both paths include the packed slot CAS, handle allocation, Arc clone and
/// registry insert. Dropping the permit frees the slot and empties the registry between iterations.
/// The async row also covers entering the future and checking the fast path.
fn bench_fast_path_admit(c: &mut Criterion) {
    let mut group = c.benchmark_group("fast_path_admit");

    let scheduler = PriorityScheduler::new(&settings(512), 4096).unwrap();
    // Both entry points take ownership. Time the String clone even though the ID is fixed.
    let request_id = rid("bench-fast-path");

    group.bench_function("acquire_inflight_sync", |b| {
        b.iter(|| {
            let permit = scheduler
                .acquire_inflight(black_box(Class::Default), black_box(request_id.clone()))
                .expect("slot available");
            black_box(&permit);
        });
    });

    let rt = Builder::new_current_thread().enable_all().build().unwrap();
    group.bench_function("admit_async", |b| {
        b.iter(|| {
            rt.block_on(async {
                let outcome = scheduler
                    .admit(
                        black_box(Class::Default),
                        black_box(request_id.clone()),
                        CancellationToken::new(),
                    )
                    .await;
                assert!(matches!(outcome, AdmitOutcome::Admitted(_)));
                black_box(outcome);
            });
        });
    });

    group.finish();
}

/// `Class::Default` cannot preempt here. With all slots held and queue depth zero,
/// admission rejects immediately without searching for a victim or waiting.
fn bench_admit_at_capacity(c: &mut Criterion) {
    let mut group = c.benchmark_group("admit_at_capacity");

    const CAP: u16 = 256;
    let scheduler = PriorityScheduler::new(&settings(0), CAP).unwrap();

    let mut held: Vec<SchedulerPermit> = Vec::with_capacity(CAP as usize);
    for i in 0..CAP {
        held.push(
            scheduler
                .acquire_inflight(Class::Default, rid(&format!("held-{i}")))
                .expect("under capacity"),
        );
    }

    let rt = Builder::new_current_thread().enable_all().build().unwrap();
    let request_id = rid("bench-at-capacity");
    group.bench_function("queue_full_reject", |b| {
        b.iter(|| {
            rt.block_on(async {
                let outcome = scheduler
                    .admit(
                        black_box(Class::Default),
                        black_box(request_id.clone()),
                        CancellationToken::new(),
                    )
                    .await;
                assert!(matches!(
                    outcome,
                    AdmitOutcome::Rejected(RejectionReason::QueueFull)
                ));
            });
        });
    });

    drop(held);
    group.finish();
}

/// Both first-byte marks protect the Bulk requests from Interactive preemption.
/// Handle marks leave all N in the class count ahead of the first byte. The first search
/// removes them from the search order (see `first_victim_search`). The `N` row measures
/// subsequent searches, which visit none of them. In `permit_mark/N`, marking through each
/// permit as the response body does brings the count to zero, so admission skips the scan.
fn bench_preemption_victim_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("preemption_victim_search");

    let arms = [64usize, 256, 1024]
        .into_iter()
        .flat_map(|n| [(n, false), (n, true)]);
    for (n, through_permit) in arms {
        let cap = n as u16;
        let scheduler = PriorityScheduler::new(&settings(0), cap).unwrap();

        let mut held: Vec<SchedulerPermit> = Vec::with_capacity(n);
        for i in 0..n {
            let permit = scheduler
                .acquire_inflight(Class::Bulk, rid(&format!("victim-{i}")))
                .expect("under capacity");
            if through_permit {
                assert!(permit.try_mark_first_byte());
            } else {
                assert!(permit.handle().try_mark_first_byte(1));
            }
            held.push(permit);
        }

        let rt = Builder::new_current_thread().enable_all().build().unwrap();
        let request_id = rid("preemptor");
        let id = if through_permit {
            BenchmarkId::new("permit_mark", n)
        } else {
            BenchmarkId::from_parameter(n)
        };
        group.bench_with_input(id, &n, |b, _| {
            b.iter(|| {
                rt.block_on(async {
                    let outcome = scheduler
                        .admit(
                            black_box(Class::Interactive),
                            black_box(request_id.clone()),
                            CancellationToken::new(),
                        )
                        .await;
                    assert!(matches!(
                        outcome,
                        AdmitOutcome::Rejected(RejectionReason::QueueFull)
                    ));
                });
            });
        });

        drop(held);
    }

    group.finish();
}

/// Hold the permits to keep the marked Bulk requests in the registry and the class count.
fn hold_marked_on_handle(scheduler: &Arc<PriorityScheduler>, n: usize) -> Vec<SchedulerPermit> {
    (0..n)
        .map(|i| {
            let permit = scheduler
                .acquire_inflight(Class::Bulk, rid(&format!("victim-{i}")))
                .expect("under capacity");
            assert!(permit.handle().try_mark_first_byte(1));
            permit
        })
        .collect()
}

/// Requires a full scheduler with no eligible victim and a zero-depth Interactive queue.
async fn search_and_reject(scheduler: &Arc<PriorityScheduler>, request_id: &RequestId) {
    let outcome = scheduler
        .admit(
            black_box(Class::Interactive),
            black_box(request_id.clone()),
            CancellationToken::new(),
        )
        .await;
    assert!(matches!(
        outcome,
        AdmitOutcome::Rejected(RejectionReason::QueueFull)
    ));
}

/// Rebuild the search order outside the timed span so each search visits all N marked requests.
fn bench_first_victim_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("first_victim_search");
    group
        .sample_size(50)
        .warm_up_time(Duration::from_millis(300))
        .measurement_time(Duration::from_millis(100));

    let rt = Builder::new_current_thread().enable_all().build().unwrap();
    let request_id = rid("preemptor");
    for n in [64usize, 256, 1024] {
        let scheduler = PriorityScheduler::new(&settings(0), n as u16).unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_custom(|iters| {
                let mut searching = Duration::ZERO;
                for _ in 0..iters {
                    let held = hold_marked_on_handle(&scheduler, n);
                    let start = Instant::now();
                    rt.block_on(search_and_reject(&scheduler, &request_id));
                    searching += start.elapsed();
                    drop(held);
                }
                searching
            });
        });
    }

    group.finish();
}

/// Mean time per caller for `iters` searches. Each caller uses its own runtime and starts timing
/// after the barrier.
fn search_at_once(scheduler: &Arc<PriorityScheduler>, callers: usize, iters: u64) -> Duration {
    let ready = Barrier::new(callers);
    let searching = thread::scope(|scope| {
        let workers: Vec<_> = (0..callers)
            .map(|_| {
                scope.spawn(|| {
                    let rt = Builder::new_current_thread().enable_all().build().unwrap();
                    let request_id = rid("preemptor");
                    ready.wait();
                    let start = Instant::now();
                    for _ in 0..iters {
                        rt.block_on(search_and_reject(scheduler, &request_id));
                    }
                    start.elapsed()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .sum::<Duration>()
    });
    searching / callers as u32
}

/// Concurrent searches take the registry write lock even after the first clears the search order.
fn bench_victim_search_at_once(c: &mut Criterion) {
    let mut group = c.benchmark_group("victim_search_at_once");

    let n = 64usize;
    let scheduler = PriorityScheduler::new(&settings(0), n as u16).unwrap();
    let held = hold_marked_on_handle(&scheduler, n);
    for callers in [1usize, 2, 8] {
        group.bench_with_input(
            BenchmarkId::from_parameter(callers),
            &callers,
            |b, &callers| b.iter_custom(|iters| search_at_once(&scheduler, callers, iters)),
        );
    }

    drop(held);
    group.finish();
}

/// With no refill, only returning a token restores capacity, like dropping a scheduler permit.
/// The two rows isolate the per-iteration `block_on` overhead for comparison with `admit_async`.
fn bench_baseline_token_bucket(c: &mut Criterion) {
    let mut group = c.benchmark_group("baseline_token_bucket");

    let bucket = TokenBucket::new(4096, 0);

    group.bench_function("try_acquire_return_sync", |b| {
        b.iter(|| {
            black_box(bucket.try_acquire(black_box(1.0))).unwrap();
            bucket.return_tokens(black_box(1.0));
        });
    });

    let rt = Builder::new_current_thread().enable_all().build().unwrap();
    group.bench_function("try_acquire_return_block_on", |b| {
        b.iter(|| {
            rt.block_on(async {
                black_box(bucket.try_acquire(black_box(1.0))).unwrap();
                bucket.return_tokens(black_box(1.0));
            });
        });
    });

    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default();
    targets =
        bench_fast_path_admit,
        bench_admit_at_capacity,
        bench_preemption_victim_search,
        bench_first_victim_search,
        bench_victim_search_at_once,
        bench_baseline_token_bucket,
}
criterion_main!(benches);
