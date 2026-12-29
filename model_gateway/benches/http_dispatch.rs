//! `cargo bench -p smg-gateway-benches --features test-util --bench http_dispatch -- --smoke`
//! Measures binding and ownership bookkeeping, not policy selection or transport latency.
//! The sampled operation percentiles include clock overhead. Churn includes epoch coordination.
//! Run `--control=buffered`, `--control=state`, `--control=retire` and
//! `--control=primed` separately so each sees fresh process-wide allocator state.
#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the benchmark prints JSON and stops on an invalid fixture or a failed peer"
)]

use std::{
    hint::black_box,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;
use serde_json::json;
use smg::routers::common::{bench_support::thread_allocated_bytes, snapshot::WorkerRegistry};
use smg_worker::{
    http_dispatch::HttpDrainState,
    identity::basic::Worker,
    registry::{RoutedGeneration, RoutingPool, RoutingSnapshot, WorkerId},
    test_support::{ready_worker, tracked_http_gate, TimedBarrier},
    worker::WorkerStatus,
};

smg::stock_allocator!();

#[path = "http_dispatch/controls.rs"]
mod controls;

const MODEL: &str = "bench-model";
const POOL: RoutingPool = RoutingPool::HttpRegular;
const WAIT: Duration = Duration::from_secs(10);
const STRIDE: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Case {
    LookupControl,
    Binding,
    Buffered,
    Sse,
    UploadSse,
    Abandon,
    Closed,
    Churn,
}

// None means the cell ends before admission. Keep both the selected binding and
// the borrowed snapshot alive until after the send's last owner drops.
fn attempt(case: Case, snapshot: &RoutingSnapshot, turn: usize) -> Option<bool> {
    let pool = snapshot.pool(POOL);
    let worker = Arc::clone(black_box(&pool[turn % pool.len()]));
    if case == Case::LookupControl {
        drop(black_box(worker));
        return None;
    }
    let gate = Arc::clone(tracked_http_gate(snapshot, &worker));
    if case == Case::Binding {
        drop(black_box(gate));
        return None;
    }
    let Some(handoff) = Arc::clone(&gate).try_reserve() else {
        return Some(false);
    };
    if case == Case::Abandon {
        drop(black_box(handoff));
    } else {
        let upload = matches!(case, Case::UploadSse | Case::Churn).then(|| handoff.fork_upload());
        let response = handoff.first_polled();
        let relay = (case != Case::Buffered).then(|| response.fork());
        drop(black_box((upload, response, relay)));
    }
    Some(true)
}

fn allocated_since(before: Option<u64>) -> Option<u64> {
    thread_allocated_bytes()?.checked_sub(before?)
}

fn publish(registry: &WorkerRegistry, workers: &[Arc<dyn Worker>]) -> Vec<WorkerId> {
    registry.batch_membership(workers.len(), || {
        workers
            .iter()
            .map(|worker| registry.register(Arc::clone(worker)).unwrap())
            .collect()
    })
}

fn check_pool(snapshot: &RoutingSnapshot, count: usize, state: HttpDrainState) {
    let pool = snapshot.pool(POOL);
    assert_eq!(pool.len(), count);
    for worker in pool.iter() {
        assert_eq!(tracked_http_gate(snapshot, worker).state(), state);
    }
}

fn replace(registry: &WorkerRegistry, id: &WorkerId, next: Arc<dyn Worker>) {
    let old = registry.observe_http_drain(id).unwrap();
    assert_eq!(old.url(), next.url());
    assert!(registry
        .transition_status(id, WorkerStatus::Draining)
        .is_some());
    assert!(Arc::clone(old.gate()).try_reserve().is_none());
    assert!(registry
        .transition_status(id, WorkerStatus::Ready)
        .is_some());
    assert!(registry.replace(id, next));
    assert_eq!(old.gate().state(), HttpDrainState::Superseded);
    assert!(Arc::clone(old.gate()).try_reserve().is_none());
}

struct Reader {
    start: Instant,
    end: Instant,
    admitted: usize,
    refused: usize,
    allocated: Option<u64>,
    sampled_positions: u64,
    nanos: Vec<u64>,
}

fn readers(case: Case, sample: usize, threads: usize, workers: usize, smoke: bool) {
    let registry = WorkerRegistry::new();
    let initial: Vec<_> = (0..workers)
        .map(|i| ready_worker(&format!("http://worker-{i}:8000"), MODEL))
        .collect();
    let ids = publish(&registry, &initial);
    let generation = registry.model_generation(MODEL).unwrap();
    let pinned = RoutedGeneration::routing(generation.as_ref());
    check_pool(pinned, workers, HttpDrainState::Pending);
    if case == Case::Closed {
        for id in &ids {
            drop(registry.remove(id).unwrap());
        }
        check_pool(pinned, workers, HttpDrainState::Drained);
    }
    let per_reader = if smoke { 256 } else { 16_384 };
    // Even a one-reader smoke run needs at least one timing per pool position.
    let stride = STRIDE.min(per_reader / workers);
    let lap = workers.max(stride);
    let epochs = match case {
        Case::Churn if smoke => 4,
        Case::Churn => 32,
        _ => 1,
    };
    let replacements = if case == Case::Churn { epochs } else { 0 };
    let successors: Vec<_> = (0..replacements)
        .map(|i| ready_worker(initial[i % workers].url(), MODEL))
        .collect();
    let run = |turn| {
        if case == Case::Churn {
            let current = registry.model_generation(MODEL).unwrap();
            attempt(case, RoutedGeneration::routing(current.as_ref()), turn)
        } else {
            attempt(case, pinned, turn)
        }
    };
    let barrier = TimedBarrier::new(threads);
    let (results, coordinated) = thread::scope(|scope| {
        let (done, rx) = mpsc::sync_channel(threads);
        let mut starts = Vec::with_capacity(threads);
        let mut readers = Vec::with_capacity(threads);
        for reader in 0..threads {
            let (start, go) = mpsc::sync_channel(1);
            starts.push(start);
            let (done, barrier, run) = (done.clone(), &barrier, &run);
            readers.push(scope.spawn(move || {
                let mut nanos = Vec::with_capacity(per_reader / stride);
                let mut sampled_positions = 0_u64;
                for i in 0..workers.max(64) {
                    black_box(run(reader + i));
                }
                black_box(thread_allocated_bytes());
                let (mut admitted, mut refused, mut allocated) = (0, 0, Some(0));
                let mut first = None;
                let mut end = Instant::now();
                done.send(()).unwrap();
                for epoch in 0..epochs {
                    go.recv_timeout(WAIT).unwrap();
                    if case != Case::Churn {
                        barrier.wait();
                    }
                    let before = thread_allocated_bytes();
                    first.get_or_insert_with(Instant::now);
                    let count = per_reader / epochs;
                    for i in epoch * count..(epoch + 1) * count {
                        // Rotate the sampled lane each lap instead of timing
                        // the same four positions in every 64-worker pool.
                        let lane = (i / lap + 3 * reader + sample) % stride;
                        let stamp = (i % stride == lane).then(Instant::now);
                        let outcome = black_box(run(reader + i));
                        if let Some(stamp) = stamp {
                            nanos.push(stamp.elapsed().as_nanos() as u64);
                            sampled_positions |= 1 << ((reader + i) % workers);
                        }
                        admitted += usize::from(outcome == Some(true));
                        refused += usize::from(outcome == Some(false));
                    }
                    end = Instant::now();
                    allocated = allocated
                        .zip(allocated_since(before))
                        .map(|(sum, bytes)| sum + bytes);
                    done.send(()).unwrap();
                }
                Reader {
                    start: first.unwrap(),
                    end,
                    admitted,
                    refused,
                    allocated,
                    sampled_positions,
                    nanos,
                }
            }));
        }
        drop(done);
        let wait = || {
            for _ in 0..threads {
                rx.recv_timeout(WAIT).unwrap();
            }
        };
        wait();
        let start = Instant::now();
        let mut next = successors.into_iter();
        for i in 0..epochs {
            for reader in &starts {
                reader.send(()).unwrap();
            }
            if let Some(worker) = next.next() {
                replace(&registry, &ids[i % workers], worker);
            }
            wait();
        }
        let elapsed = start.elapsed();
        drop(starts);
        (
            readers
                .into_iter()
                .map(|r| r.join().unwrap())
                .collect::<Vec<_>>(),
            elapsed,
        )
    });
    let elapsed = if case == Case::Churn {
        coordinated
    } else {
        let first = results.iter().map(|r| r.start).min().unwrap();
        results.iter().map(|r| r.end).max().unwrap() - first
    };
    let attempts = per_reader * threads;
    let admitted: usize = results.iter().map(|r| r.admitted).sum();
    let refused: usize = results.iter().map(|r| r.refused).sum();
    match case {
        Case::LookupControl | Case::Binding => assert_eq!(admitted + refused, 0),
        Case::Closed => assert_eq!(refused, attempts),
        Case::Churn => assert_eq!(admitted + refused, attempts),
        _ => assert_eq!(admitted, attempts),
    }
    let allocated: Option<u64> = results.iter().map(|r| r.allocated).sum();
    for reader in &results {
        assert_eq!(reader.sampled_positions.count_ones() as usize, workers);
        assert_eq!(reader.nanos.len(), per_reader / stride);
    }
    let mut nanos: Vec<_> = results.into_iter().flat_map(|r| r.nanos).collect();
    nanos.sort_unstable();
    let percentile = |p: usize| nanos[(p * nanos.len()).div_ceil(100) - 1];
    assert!(!elapsed.is_zero());
    println!(
        "{}",
        json!({
            "case": case, "sample": sample, "threads": threads, "workers": workers,
            "attempts": attempts, "admitted": admitted, "refused": refused, "replacements": replacements,
            "elapsed_ns": elapsed.as_nanos(), "ops_per_sec": attempts as f64 / elapsed.as_secs_f64(),
            "samples": nanos.len(), "sample_stride": stride,
            "p50_ns": percentile(50), "p99_ns": percentile(99), "allocated_bytes": allocated,
        })
    );
}

fn publication(sample: usize, models: usize) {
    let registry = WorkerRegistry::new();
    let workers = 4 * models;
    let initial: Vec<_> = (0..workers)
        .map(|i| {
            ready_worker(
                &format!("http://worker-{i}:8000"),
                &format!("model-{}", i / 4),
            )
        })
        .collect();
    let next: Vec<_> = initial
        .iter()
        .step_by(4)
        .map(|w| ready_worker(w.url(), w.model_id()))
        .collect();
    let report = |case: &str, builds: usize, elapsed: Duration, allocated: Option<u64>| {
        let delta = registry.fleet_builds() - builds;
        assert!(delta > 0 && !elapsed.is_zero());
        println!(
            "{}",
            json!({"case": case, "sample": sample, "models": models, "workers": workers,
            "fleet_builds": delta, "elapsed_ns": elapsed.as_nanos(), "allocated_bytes": allocated})
        );
    };
    let builds = registry.fleet_builds();
    let before = thread_allocated_bytes();
    let start = Instant::now();
    let ids = publish(&registry, &initial);
    report(
        "publish_batch",
        builds,
        start.elapsed(),
        allocated_since(before),
    );
    let old = registry.global_generation();
    let pinned = RoutedGeneration::routing(old.as_ref());
    check_pool(pinned, workers, HttpDrainState::Pending);
    let builds = registry.fleet_builds();
    let before = thread_allocated_bytes();
    let start = Instant::now();
    for (id, worker) in ids.iter().step_by(4).zip(&next) {
        assert!(registry.replace(id, Arc::clone(worker)));
    }
    report(
        "publish_replace",
        builds,
        start.elapsed(),
        allocated_since(before),
    );
    let fresh = registry.global_generation();
    let current = RoutedGeneration::routing(fresh.as_ref());
    check_pool(current, workers, HttpDrainState::Pending);
    for (previous, worker) in initial.iter().step_by(4).zip(&next) {
        let retired = tracked_http_gate(pinned, previous);
        let gate = tracked_http_gate(current, worker);
        assert_ne!(
            retired.registration_revision(),
            gate.registration_revision()
        );
        assert!(Arc::clone(retired).try_reserve().is_none());
        drop(Arc::clone(gate).try_reserve().unwrap());
    }
}

fn main() {
    let mut smoke = false;
    let mut control = None;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bench" => {}
            "--smoke" | "--test" if control.is_none() => smoke = true,
            "--control=buffered" | "--control=state" | "--control=retire" | "--control=primed"
                if !smoke && control.is_none() =>
            {
                control = Some(arg)
            }
            _ => {
                eprintln!("usage: http_dispatch [--bench] [--smoke | --test | --control=buffered|state|retire|primed] (invalid argument: {arg})");
                std::process::exit(2);
            }
        }
    }
    if let Some(mode) = control {
        return controls::run(&mode);
    }
    for sample in 1..=if smoke { 1 } else { 3 } {
        for threads in [1, 8, 32] {
            for workers in [1, 64] {
                for case in [
                    Case::LookupControl,
                    Case::Binding,
                    Case::Buffered,
                    Case::Sse,
                    Case::UploadSse,
                    Case::Abandon,
                    Case::Closed,
                    Case::Churn,
                ] {
                    readers(case, sample, threads, workers, smoke);
                }
            }
        }
        for models in [1, 16, 64] {
            publication(sample, models);
        }
    }
}
