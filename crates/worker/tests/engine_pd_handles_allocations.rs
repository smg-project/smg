#![cfg(feature = "runtime")]
#![expect(
    unsafe_code,
    reason = "count allocation calls and bytes through the test allocator"
)]
#![expect(
    clippy::print_stderr,
    reason = "report the measured rebuild and allocation counts"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

use metrics::{Counter, Gauge, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit};
use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::{
    connection::engine::NoConnector,
    identity::builder::BasicWorkerBuilder,
    metrics::{handles, writers::Metrics},
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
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

struct CountingGaugeRecorder<R> {
    inner: R,
    gauge_registrations: AtomicUsize,
}

impl<R> CountingGaugeRecorder<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            gauge_registrations: AtomicUsize::new(0),
        }
    }

    fn gauge_registrations(&self) -> usize {
        self.gauge_registrations.load(Ordering::Relaxed)
    }
}

impl<R: Recorder> Recorder for CountingGaugeRecorder<R> {
    fn describe_counter(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.inner.describe_counter(key, unit, description);
    }

    fn describe_gauge(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.inner.describe_gauge(key, unit, description);
    }

    fn describe_histogram(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
        self.inner.describe_histogram(key, unit, description);
    }

    fn register_counter(&self, key: &Key, metadata: &Metadata<'_>) -> Counter {
        self.inner.register_counter(key, metadata)
    }

    fn register_gauge(&self, key: &Key, metadata: &Metadata<'_>) -> Gauge {
        self.gauge_registrations.fetch_add(1, Ordering::Relaxed);
        self.inner.register_gauge(key, metadata)
    }

    fn register_histogram(&self, key: &Key, metadata: &Metadata<'_>) -> Histogram {
        self.inner.register_histogram(key, metadata)
    }
}

struct KeepHandlesGuard;

impl KeepHandlesGuard {
    fn on() -> Self {
        handles::force_on_this_thread(Some(true));
        Self
    }
}

impl Drop for KeepHandlesGuard {
    fn drop(&mut self) {
        handles::force_on_this_thread(None);
    }
}

#[test]
fn alternating_pd_roles_on_one_rank_keep_handles_without_allocating() {
    let prometheus = PrometheusBuilder::new().build_recorder();
    let handle = prometheus.handle();
    let recorder = CountingGaugeRecorder::new(prometheus);
    let worker = BasicWorkerBuilder::<NoConnector>::new("http://127.0.0.1:20000").build();

    let mut prefill = SchedulerLoadSnapshot {
        dp_rank: 0,
        num_running_reqs: 1,
        max_total_num_tokens: 4096,
        disagg_mode: Some("prefill".to_string()),
        kv_transfer_latency_ms: Some(1.5),
        prefill_queue_reqs: Some(2),
        ..Default::default()
    };
    let mut decode = SchedulerLoadSnapshot {
        dp_rank: 0,
        num_running_reqs: 2,
        max_total_num_tokens: 4096,
        disagg_mode: Some("decode".to_string()),
        decode_queue_reqs: Some(3),
        ..Default::default()
    };
    let mut encode = SchedulerLoadSnapshot {
        dp_rank: 0,
        num_running_reqs: 3,
        max_total_num_tokens: 4096,
        disagg_mode: Some("encode".to_string()),
        kv_transfer_speed_gb_s: Some(10.0),
        ..Default::default()
    };

    let _keep = KeepHandlesGuard::on();
    let (warmup_regs, rebuilds, calls, bytes) = metrics::with_local_recorder(&recorder, || {
        Metrics::record_engine_rank_load(&worker, "served-model", "null", &prefill);
        Metrics::record_engine_rank_load(&worker, "served-model", "null", &decode);
        Metrics::record_engine_rank_load(&worker, "served-model", "null", &encode);
        let warmup_regs = recorder.gauge_registrations();

        let before_calls = CALLS.with(Cell::get);
        let before_bytes = BYTES.with(Cell::get);
        for round in 1..=10 {
            prefill.kv_transfer_latency_ms = Some(1.5 + f64::from(round));
            prefill.prefill_queue_reqs = Some(2 + round);
            decode.decode_queue_reqs = Some(3 + round);
            encode.kv_transfer_speed_gb_s = Some(10.0 + f64::from(round));
            Metrics::record_engine_rank_load(&worker, "served-model", "null", &prefill);
            Metrics::record_engine_rank_load(&worker, "served-model", "null", &decode);
            Metrics::record_engine_rank_load(&worker, "served-model", "null", &encode);
        }
        let calls = CALLS.with(Cell::get) - before_calls;
        let bytes = BYTES.with(Cell::get) - before_bytes;
        let rebuilds = recorder.gauge_registrations() - warmup_regs;
        (warmup_regs, rebuilds, calls, bytes)
    });

    eprintln!(
        "alternating prefill/decode/encode (30 writes): warmup_regs={warmup_regs} rebuilds={rebuilds} allocs={calls} bytes={bytes}"
    );
    let rendered = handle.render();
    for expected in [
        "smg_engine_pd_kv_transfer_latency_ms{worker=\"http://127.0.0.1:20000\",role=\"prefill\",dp_rank=\"0\"} 11.5",
        "smg_engine_pd_prefill_queue_reqs{worker=\"http://127.0.0.1:20000\",role=\"prefill\",dp_rank=\"0\"} 12",
        "smg_engine_pd_decode_queue_reqs{worker=\"http://127.0.0.1:20000\",role=\"decode\",dp_rank=\"0\"} 13",
        "smg_engine_pd_kv_transfer_speed_gb_s{worker=\"http://127.0.0.1:20000\",role=\"encode\",dp_rank=\"0\"} 20",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    assert_eq!(warmup_regs, 11, "6 core + 1 kv_capacity + 4 PD gauges");
    assert_eq!(rebuilds, 0, "alternating PD roles rebuilt kept handles");
    assert_eq!(calls, 0, "alternating PD roles allocated after warmup");
    assert_eq!(
        bytes, 0,
        "alternating PD roles allocated bytes after warmup"
    );
}

#[test]
fn mixed_role_rollup_keeps_pd_handles_without_rebuilding() {
    let prometheus = PrometheusBuilder::new().build_recorder();
    let handle = prometheus.handle();
    let recorder = CountingGaugeRecorder::new(prometheus);
    let worker = BasicWorkerBuilder::<NoConnector>::new("http://127.0.0.1:20001").build();

    let mut rollup = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 3,
        loads: vec![
            SchedulerLoadSnapshot {
                worker: Some("http://p1:1".to_string()),
                dp_rank: 0,
                num_running_reqs: 1,
                max_total_num_tokens: 1000,
                disagg_mode: Some("prefill".to_string()),
                kv_transfer_latency_ms: Some(2.0),
                prefill_queue_reqs: Some(3),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                worker: Some("http://p2:1".to_string()),
                dp_rank: 0,
                num_running_reqs: 2,
                max_total_num_tokens: 1000,
                disagg_mode: Some("prefill".to_string()),
                prefill_queue_reqs: Some(4),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                worker: Some("http://d1:1".to_string()),
                dp_rank: 0,
                num_running_reqs: 4,
                max_total_num_tokens: 1000,
                disagg_mode: Some("decode".to_string()),
                decode_queue_reqs: Some(9),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let _keep = KeepHandlesGuard::on();
    let (warmup_regs, rebuilds) = metrics::with_local_recorder(&recorder, || {
        Metrics::record_engine_load(&worker, "served-model", "null", &rollup);
        let warmup_regs = recorder.gauge_registrations();

        for round in 1..=5 {
            rollup.loads[1].prefill_queue_reqs = Some(4 + round);
            rollup.loads[2].decode_queue_reqs = Some(9 + round);
            Metrics::record_engine_load(&worker, "served-model", "null", &rollup);
        }
        let rebuilds = recorder.gauge_registrations() - warmup_regs;
        (warmup_regs, rebuilds)
    });

    eprintln!("mixed-role rollup (5 writes): warmup_regs={warmup_regs} rebuilds={rebuilds}");
    let rendered = handle.render();
    for expected in [
        "smg_engine_pd_kv_transfer_latency_ms{worker=\"http://127.0.0.1:20001\",role=\"prefill\",dp_rank=\"0\"} 2",
        "smg_engine_pd_prefill_queue_reqs{worker=\"http://127.0.0.1:20001\",role=\"prefill\",dp_rank=\"0\"} 12",
        "smg_engine_pd_decode_queue_reqs{worker=\"http://127.0.0.1:20001\",role=\"decode\",dp_rank=\"0\"} 14",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    assert_eq!(warmup_regs, 10, "6 core + 1 kv_capacity + 3 PD gauges");
    assert_eq!(rebuilds, 0, "mixed-role rollup rebuilt kept PD handles");
}
