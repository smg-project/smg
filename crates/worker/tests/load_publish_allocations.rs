#![cfg(feature = "test-util")]
#![expect(
    unsafe_code,
    reason = "count allocation calls and bytes through the test allocator"
)]
#![expect(clippy::print_stderr, reason = "report the measured publish costs")]
#![expect(clippy::expect_used, reason = "test assertions")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::port::{LoadSink, PollMode, PolledMember, PolledRanks},
    test_support::{ready_worker, WorkerMonitor, WorkerRegistry},
    worker::{LoadRecord, LoadTelemetry, SchedulerLoadSnapshot, WorkerLoadResponse},
};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        BYTES.with(|bytes| bytes.set(bytes.get() + layout.size()));
        // SAFETY: the caller's layout is passed through to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the system allocator returned this pointer for this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        BYTES.with(|bytes| bytes.set(bytes.get() + size));
        // SAFETY: the caller upholds the system allocator's reallocation contract.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const MODEL: &str = "served-model";
const FLEET_SIZES: [usize; 3] = [8, 64, 512];

struct NoopSink;

impl LoadSink for NoopSink {
    fn record(&self, _: &Arc<dyn Worker>, _: i32, _: &WorkerLoadResponse, _: Instant, _: Instant) {}

    fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
        PollMode::Suppressed
    }

    fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
        PolledRanks::default()
    }

    fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
        Vec::new()
    }

    fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}

    fn forget(&self, _: &Arc<dyn Worker>) {}

    fn reset(&self) {}
}

struct SampleRecord {
    waiting_tokens: i32,
}

impl LoadRecord for SampleRecord {
    fn age(&self) -> Duration {
        Duration::ZERO
    }

    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }

    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_uncached_tokens: self.waiting_tokens,
            ..Default::default()
        }
    }

    fn values_sent(&self) -> usize {
        0
    }

    fn engine_silence(&self) -> Option<Duration> {
        None
    }

    fn reports_every_step(&self) -> bool {
        false
    }

    fn prefill_pending(&self) -> Option<u64> {
        None
    }
}

fn build_fleet(size: usize) -> (Arc<WorkerMonitor>, Vec<Arc<dyn Worker>>) {
    let registry = Arc::new(WorkerRegistry::new());
    let mut workers = Vec::with_capacity(size);
    for index in 0..size {
        let worker = ready_worker(&format!("http://10.0.0.1:{}", 20_000 + index), MODEL);
        assert!(registry.register(Arc::clone(&worker)).is_some());
        workers.push(worker);
    }
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(NoopSink),
        60,
        false,
        false,
    ));
    let now = Instant::now();
    let seed = SampleRecord { waiting_tokens: 1 };
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &seed, now);
    }
    monitor.flush_pushed_for_test();
    (monitor, workers)
}

fn measure_single_publish(size: usize, rounds: usize) -> (f64, f64) {
    let (monitor, workers) = build_fleet(size);
    let mut now = Instant::now() + Duration::from_millis(50);
    let mut held = monitor.load_snapshot();

    let warm = SampleRecord { waiting_tokens: 2 };
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &warm, now);
        monitor.flush_pushed_for_test();
        held = monitor.load_snapshot();
    }

    let mut total_calls = 0usize;
    let mut total_bytes = 0usize;
    for round in 0..rounds {
        let worker = &workers[round % size];
        let prev_load = worker.load();
        let expected_old_load = u32::try_from(prev_load).expect("small load");
        let expected_new_load = if prev_load == 0 {
            worker.increment_load();
            1
        } else {
            worker.decrement_load();
            0
        };
        now = (now + Duration::from_millis(1)).max(Instant::now() + Duration::from_millis(50));
        let record = SampleRecord {
            waiting_tokens: (round as i32) + 3,
        };
        monitor.apply_pushed_load(worker, 0, &record, now);

        let before_calls = CALLS.with(Cell::get);
        let before_bytes = BYTES.with(Cell::get);
        monitor.flush_pushed_for_test();
        let next = monitor.load_snapshot();
        total_calls += CALLS.with(Cell::get) - before_calls;
        total_bytes += BYTES.with(Cell::get) - before_bytes;
        let next_slot = next
            .scored_with_baseline_for(worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("steady-state push must populate a baseline slot");
        let held_slot = held
            .scored_with_baseline_for(worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("held snapshot must retain baseline slot");
        assert_eq!(next_slot, held_slot);
        assert_eq!(
            next.local_baseline(next_slot).map(|b| b.local_at_sample),
            Some(expected_new_load),
            "steady-state push must update local baseline count"
        );
        assert_eq!(
            held.local_baseline(held_slot).map(|b| b.local_at_sample),
            Some(expected_old_load),
            "held snapshot must preserve previous local baseline count"
        );

        assert_eq!(
            next.get(worker.url())
                .map(WorkerLoadResponse::total_waiting_uncached_tokens),
            Some(i64::from(record.waiting_tokens))
        );
        let expected_old = if round < size {
            2
        } else {
            (round - size) as i32 + 3
        };
        assert_eq!(
            held.get(worker.url())
                .map(WorkerLoadResponse::total_waiting_uncached_tokens),
            Some(i64::from(expected_old))
        );
        drop(black_box(held));
        held = next;
    }
    drop(held);

    (
        total_calls as f64 / rounds as f64,
        total_bytes as f64 / rounds as f64,
    )
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_single_worker_load_publish_does_not_copy_the_whole_fleet() {
    let mut rows = Vec::new();
    for size in FLEET_SIZES {
        let (calls, bytes) = measure_single_publish(size, 512);
        eprintln!("single-worker publish ({size} workers): {calls:.2} allocs, {bytes:.1} bytes");
        rows.push((size, calls, bytes));
    }

    let (_, _, bytes_8) = rows[0];
    let (_, _, bytes_64) = rows[1];
    let (_, _, bytes_512) = rows[2];

    assert!(
        bytes_512 < bytes_8 * 3.0,
        "512-worker publish allocated {bytes_512:.1} bytes vs {bytes_8:.1} at 8 workers (ratio {:.2}x)",
        bytes_512 / bytes_8
    );
    assert!(
        bytes_512 < bytes_64 * 2.0,
        "512-worker publish allocated {bytes_512:.1} bytes vs {bytes_64:.1} at 64 workers (ratio {:.2}x)",
        bytes_512 / bytes_64
    );
}

struct VaryingKvRecord {
    running: i32,
    token_usage: f64,
}

impl LoadRecord for VaryingKvRecord {
    fn age(&self) -> Duration {
        Duration::ZERO
    }

    fn telemetry(&self) -> LoadTelemetry {
        LoadTelemetry::all()
    }

    fn fields(&self) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: self.running,
            token_usage: self.token_usage,
            ..Default::default()
        }
    }

    fn values_sent(&self) -> usize {
        0
    }

    fn engine_silence(&self) -> Option<Duration> {
        None
    }

    fn reports_every_step(&self) -> bool {
        false
    }

    fn prefill_pending(&self) -> Option<u64> {
        None
    }
}

fn measure_single_pd_publish(size: usize, rounds: usize) -> (f64, f64) {
    use smg_worker::{
        identity::{
            basic::{ConnectionMode, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        model_card::ModelCard,
        runtime::DecodeMembers,
        test_support::no_health_check,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(size);
    for index in 0..size {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new(format!("grpc://10.0.1.1:{}", 30_000 + index))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(MODEL))
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .health_config(no_health_check())
                .build(),
        );
        assert!(registry.register(Arc::clone(&worker)).is_some());
        workers.push(worker);
    }
    let members = DecodeMembers::from_workers(&workers);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry,
        Arc::new(NoopSink),
        60,
        false,
        false,
    ));
    let mut now = Instant::now();
    for (index, worker) in workers.iter().enumerate() {
        let seed = VaryingKvRecord {
            running: 1,
            token_usage: ((index % 500) as f64) / 1000.0,
        };
        monitor.apply_pushed_load(worker, 0, &seed, now);
    }
    monitor.flush_pushed_for_test();

    let mut held = monitor.load_snapshot();
    let mut total_calls = 0usize;
    let mut total_bytes = 0usize;
    for round in 0..rounds {
        let worker = &workers[round % size];
        now = (now + Duration::from_millis(1)).max(Instant::now() + Duration::from_millis(50));
        let next_kv = (((round * 73) % 900) + 50) as u16;
        let record = VaryingKvRecord {
            running: ((round % 7) + 1) as i32,
            token_usage: f64::from(next_kv) / 1000.0,
        };
        monitor.apply_pushed_load(worker, 0, &record, now);

        let before_calls = CALLS.with(Cell::get);
        let before_bytes = BYTES.with(Cell::get);
        monitor.flush_pushed_for_test();
        let next = monitor.load_snapshot();
        total_calls += CALLS.with(Cell::get) - before_calls;
        total_bytes += BYTES.with(Cell::get) - before_bytes;

        assert!(held
            .overflow_side_index(MODEL, WorkerType::Decode, members)
            .is_some());
        assert!(next
            .overflow_side_index(MODEL, WorkerType::Decode, members)
            .is_some());
        drop(black_box(held));
        held = next;
    }
    drop(held);
    (
        total_calls as f64 / rounds as f64,
        total_bytes as f64 / rounds as f64,
    )
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_single_pd_worker_load_publish_does_not_copy_the_whole_fleet() {
    let mut rows = Vec::new();
    for size in FLEET_SIZES {
        let (calls, bytes) = measure_single_pd_publish(size, 256);
        eprintln!("single-pd publish ({size} workers): {calls:.2} allocs, {bytes:.1} bytes");
        rows.push((size, calls, bytes));
    }
    let (_, _, bytes_8) = rows[0];
    let (_, _, bytes_64) = rows[1];
    let (_, _, bytes_512) = rows[2];

    assert!(
        bytes_512 < bytes_8 * 3.0,
        "512-worker PD publish allocated {bytes_512:.1} bytes vs {bytes_8:.1} at 8 workers (ratio {:.2}x)",
        bytes_512 / bytes_8
    );
    assert!(
        bytes_512 < bytes_64 * 2.0,
        "512-worker PD publish allocated {bytes_512:.1} bytes vs {bytes_64:.1} at 64 workers (ratio {:.2}x)",
        bytes_512 / bytes_64
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn cloning_a_populated_load_snapshot_allocates_nothing() {
    let (monitor, _) = build_fleet(64);
    let snapshot = monitor.load_snapshot();

    let before_calls = CALLS.with(Cell::get);
    let before_bytes = BYTES.with(Cell::get);
    let cloned = (*snapshot).clone();
    let calls = CALLS.with(Cell::get) - before_calls;
    let bytes = BYTES.with(Cell::get) - before_bytes;
    drop(black_box(cloned));

    assert_eq!(
        calls, 0,
        "LoadSnapshot::clone allocated {calls} times ({bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
#[ignore = "valgrind instruction-count driver"]
async fn measure_publish_loop_for_valgrind() {
    let size: usize = std::env::var("SMG_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let rounds: usize = std::env::var("SMG_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let (monitor, workers) = build_fleet(size);
    let now = Instant::now();
    let mut held = monitor.load_snapshot();

    let warm = SampleRecord { waiting_tokens: 2 };
    for worker in &workers {
        monitor.apply_pushed_load(worker, 0, &warm, now);
        monitor.flush_pushed_for_test();
        held = monitor.load_snapshot();
    }

    let mut total_calls = 0usize;
    let mut total_bytes = 0usize;
    for round in 0..rounds {
        let worker = &workers[round % size];
        let record = SampleRecord {
            waiting_tokens: (round as i32) + 3,
        };
        monitor.apply_pushed_load(worker, 0, &record, now);
        let before_calls = CALLS.with(Cell::get);
        let before_bytes = BYTES.with(Cell::get);
        monitor.flush_pushed_for_test();
        let next = monitor.load_snapshot();
        total_calls += CALLS.with(Cell::get) - before_calls;
        total_bytes += BYTES.with(Cell::get) - before_bytes;
        drop(black_box(held));
        held = next;
    }
    black_box(held);
    eprintln!(
        "valgrind_publish workers={size} rounds={rounds} allocs_per_publish={:.2} bytes_per_publish={:.1}",
        total_calls as f64 / rounds as f64,
        total_bytes as f64 / rounds as f64
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
#[ignore = "valgrind instruction-count driver"]
async fn measure_lookup_loop_for_valgrind() {
    let size: usize = std::env::var("SMG_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let rounds: usize = std::env::var("SMG_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100_000);
    let (monitor, workers) = build_fleet(size);
    let snapshot = monitor.load_snapshot();
    let urls: Vec<&str> = workers.iter().map(|w| w.url()).collect();

    let mut acc = 0i64;
    for round in 0..rounds {
        let idx = round % size;
        if let Some((load, _)) = snapshot.report_or_kept(black_box(urls[idx])) {
            acc = acc.wrapping_add(load.loads[0].num_waiting_uncached_tokens.into());
        }
    }
    black_box(acc);
    eprintln!("valgrind_lookup workers={size} rounds={rounds} acc={acc}");
}
