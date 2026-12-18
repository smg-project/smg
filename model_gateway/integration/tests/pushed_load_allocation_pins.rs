//! Per-record allocations can hide in idle noise. KV streams carry load at scheduler steps and
//! when idle. This binary isolates the counting allocator and gateway recorder.
//! Here the monitor updates existing ranks in place, copies the report once per publish window
//! for the shared snapshot and skips the DP-rank token cache.
//! Run `cost_per_pushed_record` under `perf stat -e instructions:u` at two `PUSHED_RECORDS` counts
//! (default 200,000). Divide the instruction delta by the count delta to exclude startup.

#![expect(
    clippy::print_stderr,
    reason = "the counts a pin reads are printed for the Numbers table"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what a record allocated"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use metrics_exporter_prometheus::PrometheusHandle;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg::{
    config::PolicyConfig,
    observability::metrics::{start_prometheus, PrometheusConfig},
    policies::PolicyRegistry,
    routers::{
        common::snapshot::{WorkerMonitor, WorkerRegistry},
        grpc::backend_client::BasicWorkerBuilder,
    },
};
use smg_grpc_client::common_proto::EngineLoad;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    metrics::writers::Metrics,
};

thread_local! {
    /// Allocation and reallocation calls this thread made.
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: the same layout contract as the caller's, forwarded to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: `ptr` came from `alloc` with this layout; the caller upholds `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What `work` returns, and the allocation calls this thread made during it.
fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.with(Cell::get);
    let out = work();
    (out, CALLS.with(Cell::get) - before)
}

/// Install the recorder without its HTTP server so metrics retain handles as in the gateway.
fn install_recorder() {
    static RECORDER: OnceLock<PrometheusHandle> = OnceLock::new();
    RECORDER.get_or_init(|| start_prometheus(PrometheusConfig::default()));
}

/// Drive `apply_pushed_load` directly as the KV-event subscription does, without the event loop.
fn monitor() -> (Arc<WorkerRegistry>, Arc<WorkerMonitor>) {
    let registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        policy_registry,
        1,
        false,
        false,
    ));
    (registry, monitor)
}

/// A new report needs the current registry handle. `Ready` lets the record update gauges at once.
fn worker(registry: &WorkerRegistry, url: &str) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    assert!(
        registry.register(Arc::clone(&worker)).is_some(),
        "the registry takes the worker"
    );
    worker
}

/// Include heartbeat telemetry so this report carries absolute token counts.
fn record(running: u32, sample: u64) -> EngineLoad {
    EngineLoad {
        running_requests: running,
        waiting_requests: 1,
        token_usage: 0.25,
        gen_throughput: 100.0,
        max_running_requests: 64,
        sample,
        cache_hit_rate: Some(0.5),
        num_used_tokens: Some(1024),
        max_total_num_tokens: Some(65_536),
        ..Default::default()
    }
}

/// Each push here sets only its rank's `smg_engine_*` gauges via handles kept per worker and rank.
#[tokio::test(flavor = "current_thread")]
async fn a_record_for_a_rank_on_file_allocates_nothing() {
    install_recorder();
    let (registry, monitor) = monitor();
    let t0 = Instant::now();

    let single = worker(&registry, "http://engine-a:8000");
    // The first record creates entries and gauge handles and starts the publisher.
    let ((), first) = allocations_during(|| {
        monitor.apply_pushed_load(&single, 0, &record(2, 1), t0);
    });
    assert!(first > 0, "the worker's first record starts its report");
    let ((), one_rank) = allocations_during(|| {
        monitor.apply_pushed_load(&single, 0, &record(3, 2), t0 + Duration::from_millis(1));
    });

    let two_ranks = worker(&registry, "http://engine-b:8000");
    monitor.apply_pushed_load(&two_ranks, 0, &record(2, 1), t0);
    let ((), second_rank) = allocations_during(|| {
        monitor.apply_pushed_load(&two_ranks, 1, &record(5, 2), t0 + Duration::from_millis(1));
    });
    let ((), both_on_file) = allocations_during(|| {
        monitor.apply_pushed_load(&two_ranks, 0, &record(4, 3), t0 + Duration::from_millis(2));
    });

    eprintln!(
        "pushed record: {one_rank} allocation calls for the one rank on file, \
         {both_on_file} with two ranks on file, {second_rank} for a worker's second rank"
    );
    assert_eq!(
        one_rank, 0,
        "a record for the one rank of a worker on file: nothing for the report, the gauges or the rank cache"
    );
    assert_eq!(
        both_on_file, 0,
        "two ranks on file: the record sets its own rank's gauges through kept handles and touches no other rank's"
    );
}

/// After this worker's first applied batch, its retained metric handles avoid rebuilding keys.
#[test]
fn a_batchs_records_for_a_worker_on_file_allocate_nothing() {
    const WORKER: &str = "grpc://engine-a:9000";
    install_recorder();
    let batch = |blocks: usize| {
        Metrics::record_kv_event_blocks(WORKER, "stored", blocks);
        Metrics::record_kv_event_lag(WORKER, 0.002);
        Metrics::record_kv_event_batch(WORKER, "applied");
        Metrics::set_kv_index_blocks(WORKER, blocks);
        Metrics::record_kv_event_apply(WORKER, 0.000_05);
    };
    batch(1);
    let ((), calls) = allocations_during(|| batch(2));
    eprintln!("applied batch: {calls} allocation calls for its five records");
    assert_eq!(
        calls, 0,
        "a batch's records for a worker on file: no key, no label list"
    );
}

/// Run with `--ignored --nocapture` for allocations and time per record on an existing rank.
#[tokio::test(flavor = "current_thread")]
#[ignore = "a timing, not a check"]
async fn cost_per_pushed_record() {
    let records: u64 = std::env::var("PUSHED_RECORDS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(200_000);
    install_recorder();
    let (registry, monitor) = monitor();
    let worker = worker(&registry, "http://engine-a:8000");
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &record(2, 0), t0);
    let start = Instant::now();
    let ((), calls) = allocations_during(|| {
        for sample in 1..=records {
            let running = u32::try_from(sample % 7).unwrap_or(0);
            monitor.apply_pushed_load(
                &worker,
                0,
                &record(running, sample),
                t0 + Duration::from_micros(sample),
            );
        }
    });
    let elapsed = start.elapsed();
    eprintln!(
        "pushed record cost: {records} records, {:.3} allocation calls and {:.0} ns per record",
        calls as f64 / records as f64,
        elapsed.as_nanos() as f64 / records as f64
    );
}
