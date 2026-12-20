//! Allocation calls of what a request reads of the registry and of the
//! worker it is sent to, by the count of workers registered under its model,
//! and of one scrape for each series it renders.

#![cfg(feature = "test-util")]
#![expect(
    unsafe_code,
    reason = "count allocation calls through the test allocator"
)]
#![expect(clippy::print_stderr, reason = "report the measured allocation counts")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::HashMap,
    hint::black_box,
    sync::Arc,
    time::Instant,
};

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
    test_support::{ready_worker, BasicWorkerBuilder, WorkerRegistry},
    worker::{SchedulerLoadSnapshot, WorkerType},
};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: the caller's layout is passed through to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the system allocator returned this pointer for this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: the caller upholds the system allocator's reallocation contract.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const MODEL: &str = "served-model";

/// The counts of workers a row is taken at.
const WORKERS: [usize; 4] = [2, 8, 32, 128];

/// The reads of the registry by the model's name, its answer whether any
/// retry override still allows a retry, and the worker's answer whether it
/// takes a request: none allocates.
const REGISTRY_READS: usize = 10;

/// The allocation calls of one run of `read` on this thread.
fn calls_of<T>(read: impl FnOnce() -> T) -> usize {
    let before = CALLS.with(Cell::get);
    let answer = read();
    let calls = CALLS.with(Cell::get) - before;
    drop(black_box(answer));
    calls
}

/// A registry with `workers` ready workers under [`MODEL`], and one of them.
fn registry_of(workers: usize) -> (WorkerRegistry, Arc<dyn Worker>) {
    let registry = WorkerRegistry::new();
    for index in 0..workers {
        let worker = ready_worker(&format!("http://127.0.0.1:{}", 20_000 + index), MODEL);
        assert!(
            registry.register(worker).is_some(),
            "worker {index} registers"
        );
    }
    let members = registry.get_by_model(MODEL);
    assert_eq!(members.len(), workers);
    let one = Arc::clone(&members[workers / 2]);
    (registry, one)
}

/// Each read a request makes, with its allocation calls: the registry by the
/// model's name, then the worker the request is sent to.
fn reads_of_a_request(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
) -> Vec<(&'static str, usize)> {
    let model = black_box(MODEL);
    vec![
        (
            "resolve_model_alias",
            calls_of(|| registry.resolve_model_alias(model)),
        ),
        (
            "contains_model",
            calls_of(|| registry.contains_model(model)),
        ),
        (
            "metric_model_label",
            calls_of(|| registry.metric_model_label(model).len()),
        ),
        (
            "get_retry_config",
            calls_of(|| registry.get_retry_config(model)),
        ),
        (
            "any_model_retry_override_enables_retries",
            calls_of(|| registry.any_model_retry_override_enables_retries()),
        ),
        ("model_count", calls_of(|| registry.model_count())),
        ("get_by_model", calls_of(|| registry.get_by_model(model))),
        ("generation", calls_of(|| registry.generation(model))),
        (
            "global_generation",
            calls_of(|| registry.global_generation()),
        ),
        ("is_available", calls_of(|| worker.is_available())),
        (
            "load guard taken and dropped",
            calls_of(|| drop(WorkerLoadGuard::with_key(Arc::clone(worker), None))),
        ),
        ("record_outcome", calls_of(|| worker.record_outcome(200))),
    ]
}

/// The reads of a request at each count of [`WORKERS`], each taken on its
/// second run: the first builds what the later ones share.
fn rows() -> Vec<Vec<(&'static str, usize)>> {
    WORKERS
        .iter()
        .map(|&workers| {
            let (registry, worker) = registry_of(workers);
            drop(reads_of_a_request(&registry, &worker));
            let reads = reads_of_a_request(&registry, &worker);
            eprintln!("{workers} workers: {reads:?}");
            reads
        })
        .collect()
}

/// No read grows with the count of workers, and the first
/// [`REGISTRY_READS`] allocate nothing. Returns the calls of the load guard
/// and of the outcome record.
fn held(rows: &[Vec<(&'static str, usize)>]) -> (usize, usize) {
    let first = &rows[0];
    for (row, workers) in rows.iter().zip(WORKERS) {
        assert_eq!(row, first, "a read grows at {workers} workers");
        for (read, calls) in &row[..REGISTRY_READS] {
            assert_eq!(*calls, 0, "{read} with {workers} workers registered");
        }
    }
    (first[REGISTRY_READS].1, first[REGISTRY_READS + 1].1)
}

#[test]
fn what_a_request_reads_does_not_grow_with_the_count_of_workers() {
    // No store installed: each metric write of a request builds its key.
    eprintln!("no store installed");
    let bare = rows();
    // The store and the recorder flag, as a host sets them at its start:
    // a record keeps the handle it builds from here on.
    series::installed_or_default();
    handles::recorder_installed();
    eprintln!("handles kept");
    let kept = rows();
    assert_eq!(held(&bare), (2, 3), "the guard and the outcome, no store");
    assert_eq!(
        held(&kept),
        (0, 0),
        "the guard and the outcome, handles kept"
    );
}

/// The endpoint a request is sent on is joined in one allocation, and a
/// plain, a data-parallel rank's and a trailing-slash registration all join
/// to the same bytes.
#[test]
fn an_endpoint_url_is_joined_in_one_allocation() {
    const ENDPOINT: &str = "http://127.0.0.1:20000/generate";
    let registrations = [
        BasicWorkerBuilder::new("http://127.0.0.1:20000").build(),
        BasicWorkerBuilder::new("http://127.0.0.1:20000")
            .dp_config(1, 4)
            .build(),
        BasicWorkerBuilder::new("http://127.0.0.1:20000/").build(),
    ];
    for worker in &registrations {
        let mut endpoint = String::new();
        let calls = calls_of(|| endpoint = worker.endpoint_url(black_box("/generate")));
        assert_eq!(endpoint, ENDPOINT, "{}", worker.url());
        assert_eq!(calls, 1, "the allocation calls of {}", worker.url());
    }
}

/// The counts of workers a scrape is counted at, and the most allocation calls one scrape at each
/// may make.
const SCRAPE_WORKERS: [usize; 3] = [8, 64, 512];
const SCRAPE_CALLS: [usize; 3] = [537, 2_927, 21_410];

/// A copy of the buckets the gateway's `start_prometheus` gives the KV-event apply and lag
/// histograms, the only bucketed families [`write_series_of_a_worker`] writes.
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

/// A worker's request, health, breaker, KV-event and engine-load series.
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

/// Run alone (`--ignored --nocapture --exact`): it installs the process's store and recorder.
#[test]
#[ignore = "a measure: it installs the store and recorder the reads case starts without"]
fn allocation_calls_of_a_scrape_by_the_count_of_workers() {
    // The store as `start_prometheus` installs it for these series' families; a served gateway
    // keeps its histograms.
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
    assert!(
        series::keep_histograms(),
        "the store keeps the bucketed families"
    );

    let registry = WorkerRegistry::new();
    let mut workers = Vec::new();
    for (count, pinned) in SCRAPE_WORKERS.into_iter().zip(SCRAPE_CALLS) {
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
        let series = series_in(&scrape(&handle));
        let mut counted = Vec::new();
        for lag in [0.002, 0.004] {
            for worker in &workers {
                Metrics::record_kv_event_lag(worker.url(), lag);
            }
            let start = Instant::now();
            let calls = calls_of(|| scrape(&handle));
            counted.push((calls, start.elapsed()));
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
