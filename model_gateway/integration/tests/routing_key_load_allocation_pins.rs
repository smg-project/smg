//! For sticky keys from the routing header or derived from `rid`, count both acquisition
//! and release of `WorkerLoadGuard`. Benchmark noise can hide an extra map key.
//! A separate executable lets the test own the global allocator and install the gateway's
//! metrics recorder under Tokio.

#![expect(
    clippy::print_stderr,
    reason = "the counts a pin reads are printed for the Numbers table"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what a request's bookkeeping allocated"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::{Arc, OnceLock},
    time::Instant,
};

use metrics_exporter_prometheus::PrometheusHandle;
use smg::{
    observability::metrics::{start_prometheus, PrometheusConfig},
    routers::{
        common::header_utils::extract_routing_key, grpc::backend_client::BasicWorkerBuilder,
    },
};
use smg_worker::{
    identity::basic::{Worker, WorkerLoadGuard, WorkerType},
    metrics::writers::{Metrics, WorkerHandles},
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

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.with(Cell::get);
    let out = work();
    (out, CALLS.with(Cell::get) - before)
}

/// Include the gateway's keyed-load gauge costs without starting the metrics HTTP server.
fn install_recorder() {
    static RECORDER: OnceLock<PrometheusHandle> = OnceLock::new();
    RECORDER.get_or_init(|| start_prometheus(PrometheusConfig::default()));
}

const WORKER_URL: &str = "http://engine-a:8000";
const KEY: &str = "session-a";

fn worker() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(WORKER_URL)
            .worker_type(WorkerType::Regular)
            .build(),
    )
}

fn keyed_request(worker: &Arc<dyn Worker>) {
    drop(WorkerLoadGuard::with_key(Arc::clone(worker), Some(KEY)));
}

/// With a key already in flight, both map updates reuse its entry. Even counting both gauge
/// updates, the guard's key copy must be the only allocation.
#[tokio::test(flavor = "current_thread")]
async fn a_keyed_request_with_its_key_in_flight_allocates_the_guards_copy_alone() {
    install_recorder();
    let worker = worker();
    // Warm the shard table, intern the gauge label, register the series and cache its handle.
    keyed_request(&worker);
    // Warm a separate handle to measure a gauge set in isolation.
    let handles = WorkerHandles::new(WORKER_URL);
    Metrics::set_worker_routing_keys_active(&handles, 1);
    let ((), gauge_set) =
        allocations_during(|| Metrics::set_worker_routing_keys_active(&handles, 1));

    let held = WorkerLoadGuard::with_key(Arc::clone(&worker), Some(KEY));
    let ((), in_flight) = allocations_during(|| keyed_request(&worker));
    let mut headers = http::HeaderMap::new();
    headers.insert("x-smg-routing-key", KEY.parse().expect("an ASCII key"));
    let ((), from_header) = allocations_during(|| {
        drop(WorkerLoadGuard::with_key(
            Arc::clone(&worker),
            extract_routing_key(Some(&headers)),
        ));
    });
    drop(held);
    // The key's first request, on a shard whose table has room.
    let ((), first_of_key) = allocations_during(|| keyed_request(&worker));
    let ((), unkeyed) =
        allocations_during(|| drop(WorkerLoadGuard::with_key(Arc::clone(&worker), None)));

    eprintln!(
        "routing-key load: {in_flight} allocation calls per keyed request with its key in flight \
         ({gauge_set} per gauge set, two sets per request), {from_header} with the key read from \
         the header, {first_of_key} for a key's first request, {unkeyed} for an unkeyed request"
    );
    assert_eq!(
        gauge_set, 0,
        "a gauge set goes through the kept handle: no key, no label list"
    );
    assert_eq!(
        in_flight, 1,
        "a keyed request with its key in flight: the guard's copy of the key, no key built for the increment or the decrement"
    );
    assert_eq!(
        from_header, 1,
        "a key read from the header is copied once, into the guard"
    );
    assert_eq!(
        first_of_key, 2,
        "a key's first request: the guard's copy and the map's"
    );
    assert_eq!(unkeyed, 0, "an unkeyed request touches no map and no gauge");
}

/// Run with `--ignored --nocapture` for the Numbers table. `KEYED_REQUESTS` defaults to 200,000.
#[tokio::test(flavor = "current_thread")]
#[ignore = "a timing, not a check"]
async fn cost_per_keyed_request() {
    let requests: u64 = std::env::var("KEYED_REQUESTS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(200_000);
    install_recorder();
    let worker = worker();
    let held = WorkerLoadGuard::with_key(Arc::clone(&worker), Some(KEY));
    let start = Instant::now();
    let ((), calls) = allocations_during(|| {
        for _ in 0..requests {
            keyed_request(&worker);
        }
    });
    let elapsed = start.elapsed();
    drop(held);
    eprintln!(
        "keyed request cost: {requests} requests, {:.3} allocation calls and {:.0} ns per request",
        calls as f64 / requests as f64,
        elapsed.as_nanos() as f64 / requests as f64
    );
}
