//! The allocation calls of one `/metrics` scrape with the series of 8, 64 and 512 workers. A count
//! must repeat on the next scrape and stay within `SCRAPE_LIMITS`; the time is printed only.
//! `cargo test -p smg-worker --all-features --test scrape_allocations -- --nocapture` prints both.

#![cfg(feature = "test-util")]
#![expect(clippy::print_stderr, reason = "report the measured allocation counts")]

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::{collections::HashMap, sync::Arc, time::Instant};

use counting_alloc::calls_of;
use metrics_exporter_prometheus::{
    DistributionBuilder, Matcher, PrometheusBuilder, PrometheusHandle,
};
use metrics_util::parse_quantiles;
use smg_worker::{
    identity::basic::Worker,
    load::inflight::WorkerLoadGuard,
    metrics::{
        handles,
        series::{self, WorkerSeries, WorkerSeriesRecorder},
        writers::{
            describe_series, registered_engine_role, Metrics, KV_EVENT_APPLY_SECONDS,
            KV_EVENT_LAG_SECONDS,
        },
    },
    test_support::{ready_worker, WorkerRegistry},
    worker::{SchedulerLoadSnapshot, WorkerType},
};

const MODEL: &str = "served-model";

/// Workers, and the most allocation calls one scrape may make: far below one call a series.
const SCRAPE_LIMITS: [(usize, usize); 3] = [(8, 225), (64, 325), (512, 450)];

// Match the apply and lag buckets in the gateway's `start_prometheus`.
const KV_EVENT_APPLY_BUCKETS: &[f64] = &[
    0.000_000_5,
    0.000_001,
    0.000_002,
    0.000_004,
    0.000_008,
    0.000_016,
    0.000_032,
    0.000_064,
    0.000_128,
    0.000_256,
    0.000_512,
    0.001_024,
    0.002_048,
    0.004_096,
    0.008_192,
    0.016_384,
    0.065_536,
    0.262_144,
];
const KV_EVENT_LAG_BUCKETS: &[f64] = &[
    0.000_1, 0.000_25, 0.000_5, 0.001, 0.002_5, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
    5.0, 10.0, 30.0, 60.0,
];

fn write_series_of_a_worker(worker: &Arc<dyn Worker>) {
    let url = worker.url();
    Metrics::init_worker_requests(url, MODEL);
    Metrics::record_worker_request(worker.as_ref());
    drop(WorkerLoadGuard::with_key(Arc::clone(worker), None));
    Metrics::set_worker_health(url, true);
    Metrics::set_worker_http2(url, true);
    Metrics::set_worker_cb_state(url, 0);
    Metrics::init_worker_cb_transition(url, "closed", "open");
    Metrics::init_worker_cb_health_readmissions(url);
    Metrics::init_kv_event_series(url);
    Metrics::record_kv_event_lag(url, 0.003);
    Metrics::record_kv_event_apply(url, 0.000_01);
    Metrics::set_kv_index_blocks(url, 128);
    let load = SchedulerLoadSnapshot {
        num_running_reqs: 3,
        num_waiting_reqs: 1,
        token_usage: 0.25,
        gen_throughput: 900.0,
        ..SchedulerLoadSnapshot::default()
    };
    let role = registered_engine_role(WorkerType::Regular);
    Metrics::record_engine_rank_load(worker.as_ref(), MODEL, role, &load);
}

/// The body `/metrics` builds with no engine in process: the exporter's text, then the store's.
fn scrape(handle: &PrometheusHandle) -> String {
    let mut body = handle.render();
    series::render_into(&mut body);
    body
}

/// Series in an exposition text: a counter's or gauge's sample, a histogram's or summary's count.
fn series_in(text: &str) -> usize {
    let mut kind = "";
    let mut series = 0;
    for line in text.lines() {
        if let Some(family) = line.strip_prefix("# TYPE ") {
            kind = family.rsplit(' ').next().unwrap_or_default();
        } else if !line.is_empty() && !line.starts_with('#') {
            let name = line.split(['{', ' ']).next().unwrap_or_default();
            if !matches!(kind, "histogram" | "summary") || name.ends_with("_count") {
                series += 1;
            }
        }
    }
    series
}

// The store and recorder live for the process, so this test has its own binary.
#[test]
fn allocation_calls_of_a_scrape_by_the_count_of_workers() {
    let buckets = HashMap::from([
        (
            Matcher::Full(KV_EVENT_APPLY_SECONDS.to_owned()),
            KV_EVENT_APPLY_BUCKETS.to_vec(),
        ),
        (
            Matcher::Full(KV_EVENT_LAG_SECONDS.to_owned()),
            KV_EVENT_LAG_BUCKETS.to_vec(),
        ),
    ]);
    let mut builder = PrometheusBuilder::new();
    for (matcher, bounds) in &buckets {
        builder = builder
            .set_buckets_for_metric(matcher.clone(), bounds)
            .expect("the bounds are not empty");
    }
    let recorder = builder.build_recorder();
    let handle = recorder.handle();
    let store = Arc::new(WorkerSeries::new(DistributionBuilder::new(
        parse_quantiles(&[0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0]),
        None,
        None,
        None,
        Some(buckets),
        None,
    )));
    series::install(Arc::clone(&store));
    metrics::set_global_recorder(WorkerSeriesRecorder::new(recorder, store))
        .expect("no recorder is installed yet");
    handles::recorder_installed();
    describe_series();
    // A gateway serving /metrics keeps bucketed histograms in the worker store.
    assert!(
        series::keep_histograms(),
        "the store keeps the bucketed families"
    );

    let registry = WorkerRegistry::new();
    let mut workers = Vec::new();
    for (count, pinned) in SCRAPE_LIMITS {
        while workers.len() < count {
            let index = workers.len();
            let url = format!("http://10.0.{}.{}:8000", index / 250, index % 250 + 1);
            let worker = ready_worker(&url, MODEL);
            assert!(
                registry.register(Arc::clone(&worker)).is_some(),
                "{url} registers"
            );
            write_series_of_a_worker(&worker);
            workers.push(worker);
        }
        // Two scrapes go uncounted: the second at 8 workers allocates more than the later ones.
        drop(scrape(&handle));
        drop(scrape(&handle));
        // All workers share one pool-size gauge.
        let series = 41 * count + 1;
        let mut counted = Vec::new();
        for lag in [0.002, 0.004] {
            for worker in &workers {
                Metrics::record_kv_event_lag(worker.url(), lag);
            }
            let mut body = String::new();
            let start = Instant::now();
            let calls = calls_of(|| body = scrape(&handle));
            let elapsed = start.elapsed();
            assert_eq!(series_in(&body), series, "scrape at {count} workers");
            counted.push((calls, elapsed));
        }
        let ((calls, elapsed), (again, _)) = (counted[0], counted[1]);
        let exporter_calls = calls_of(|| handle.render());
        eprintln!(
            "scrape: {count} workers, {series} series, {calls} allocation calls \
             ({exporter_calls} the exporter's text), {:.3} a series, {:.0} ns a series",
            calls as f64 / series as f64,
            elapsed.as_nanos() as f64 / series as f64,
        );
        assert_eq!(again, calls, "two scrapes at {count} workers");
        assert!(
            calls <= pinned,
            "one scrape at {count} workers: more than {pinned} calls"
        );
    }
}
