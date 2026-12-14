//! Tokio runtime starvation signals on `/metrics`. Adapted from ai-dynamo/dynamo
//! `lib/runtime/src/metrics/tokio_perf.rs` (Apache-2.0).
//!
//! Canary wake delay helps distinguish runtime starvation from backend latency. Alert on rising
//! `smg_tokio_event_loop_stalls_total` and check for blocking I/O, CPU work or lock contention.
//! Busy ratios near 1 across workers suggest saturation. Check for rising global queue depth.
//! A near-zero park rate with a high busy ratio suggests sustained overload.
//! Compare `smg_tokio_workers` with the intended `TOKIO_WORKER_THREADS`.
//!
//! SMG builds without `tokio_unstable`. Busy duration is stable on 64-bit targets. Tokio 1.52
//! requires unstable builder support for poll-time histograms. Enabling one would cost about
//! two `Instant::now()` calls per task poll, so it must be opt-in.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use smg_worker::metrics::writers::intern_string;
use tokio::runtime::{Handle, RuntimeMetrics};

const CANARY_INTERVAL: Duration = Duration::from_millis(10);
const STALL_THRESHOLD: Duration = Duration::from_millis(5);
const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

/// `start_prometheus` must attach [`EVENT_LOOP_DELAY_BUCKETS`] to wake drift in seconds.
/// Without explicit buckets the recorder emits a summary.
pub(crate) const EVENT_LOOP_DELAY_SECONDS: &str = "smg_tokio_event_loop_delay_seconds";
const EVENT_LOOP_STALLS_TOTAL: &str = "smg_tokio_event_loop_stalls_total";
const GLOBAL_QUEUE_DEPTH: &str = "smg_tokio_global_queue_depth";
const ALIVE_TASKS: &str = "smg_tokio_alive_tasks";
const WORKERS: &str = "smg_tokio_workers";
const WORKER_BUSY_RATIO: &str = "smg_tokio_worker_busy_ratio";
const WORKER_PARKS_TOTAL: &str = "smg_tokio_worker_parks_total";

/// Healthy drift is expected around 0–50 ms. The 1 s bucket covers severe stalls.
pub(crate) const EVENT_LOOP_DELAY_BUCKETS: &[f64] =
    &[0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0];

/// Register descriptions. Called once from `observability::metrics::init_metrics`.
pub(crate) fn describe() {
    describe_histogram!(
        EVENT_LOOP_DELAY_SECONDS,
        "Event loop delay canary: wake drift from a 10ms sleep (seconds)"
    );
    describe_counter!(
        EVENT_LOOP_STALLS_TOTAL,
        "Event loop stalls (canary wake drift exceeded 5ms)"
    );
    describe_gauge!(
        GLOBAL_QUEUE_DEPTH,
        "Tasks currently queued in the tokio runtime global queue"
    );
    describe_gauge!(ALIVE_TASKS, "Tasks alive (spawned, not yet completed)");
    describe_gauge!(WORKERS, "Worker threads used by the tokio runtime");
    describe_gauge!(
        WORKER_BUSY_RATIO,
        "Fraction of the last sampling interval each worker spent busy (0.0-1.0; >0.95 = saturated)"
    );
    describe_counter!(
        WORKER_PARKS_TOTAL,
        "Times each worker has parked (gone idle); a near-zero rate under high busy ratio means sustained overload"
    );
}

/// Call from inside the runtime being measured. The canary measures wake latency where
/// it is polled and runs with the sampler until that runtime exits.
pub(crate) fn spawn_observer() {
    #[expect(
        clippy::disallowed_methods,
        reason = "runtime observer runs for the lifetime of the process, like the metrics upkeep task"
    )]
    tokio::spawn(async {
        let mut sampler = RuntimeSampler::new();
        let mut next_sample = Instant::now() + SAMPLE_INTERVAL;
        loop {
            canary_tick().await;
            if Instant::now() >= next_sample {
                next_sample = Instant::now() + SAMPLE_INTERVAL;
                sampler.sample(&Handle::current().metrics());
            }
        }
    });
}

async fn canary_tick() -> Duration {
    let start = Instant::now();
    tokio::time::sleep(CANARY_INTERVAL).await;
    let drift = start.elapsed().saturating_sub(CANARY_INTERVAL);
    histogram!(EVENT_LOOP_DELAY_SECONDS).record(drift.as_secs_f64());
    if drift > STALL_THRESHOLD {
        counter!(EVENT_LOOP_STALLS_TOTAL).increment(1);
    }
    drift
}

/// The sole observer owns the previous per-worker samples, so deltas need no locks.
struct RuntimeSampler {
    last_sample: Instant,
    prev_busy: Vec<Duration>,
    prev_parks: Vec<u64>,
    worker_labels: Vec<Arc<str>>,
}

impl RuntimeSampler {
    fn new() -> Self {
        Self {
            last_sample: Instant::now(),
            prev_busy: Vec::new(),
            prev_parks: Vec::new(),
            worker_labels: Vec::new(),
        }
    }

    fn ensure_workers(&mut self, num_workers: usize) {
        if self.prev_busy.len() < num_workers {
            self.prev_busy.resize(num_workers, Duration::ZERO);
            self.prev_parks.resize(num_workers, 0);
        }
        while self.worker_labels.len() < num_workers {
            let label = self.worker_labels.len().to_string();
            self.worker_labels.push(intern_string(&label));
        }
    }

    fn sample(&mut self, runtime: &RuntimeMetrics) {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_sample);
        self.last_sample = now;

        gauge!(GLOBAL_QUEUE_DEPTH).set(runtime.global_queue_depth() as f64);
        gauge!(ALIVE_TASKS).set(runtime.num_alive_tasks() as f64);
        let num_workers = runtime.num_workers();
        gauge!(WORKERS).set(num_workers as f64);

        self.ensure_workers(num_workers);
        for worker in 0..num_workers {
            let label = Arc::clone(&self.worker_labels[worker]);

            // The first busy delta starts at runtime startup, potentially before the sampling
            // interval. Cap the ratio at 1.
            let busy = runtime.worker_total_busy_duration(worker);
            let busy_delta = busy.saturating_sub(self.prev_busy[worker]);
            self.prev_busy[worker] = busy;
            let ratio = if elapsed.is_zero() {
                0.0
            } else {
                (busy_delta.as_secs_f64() / elapsed.as_secs_f64()).clamp(0.0, 1.0)
            };
            gauge!(WORKER_BUSY_RATIO, "worker" => Arc::clone(&label)).set(ratio);

            // Tokio counts parks since startup. Increment by the delta to avoid double counting.
            let parks = runtime.worker_park_count(worker);
            counter!(WORKER_PARKS_TOTAL, "worker" => label)
                .increment(parks.saturating_sub(self.prev_parks[worker]));
            self.prev_parks[worker] = parks;
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/runtime_metrics/tests.rs"]
mod tests;
