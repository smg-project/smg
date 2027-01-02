//! For sticky keys from the routing header or derived from `rid`, count both acquisition
//! and release of `WorkerLoadGuard`. Benchmark noise can hide an extra map key.

#![expect(
    clippy::print_stderr,
    reason = "the counts a pin reads are printed for the Numbers table"
)]

use std::{sync::Arc, time::Instant};

use smg::routers::{
    common::header_utils::extract_routing_key, grpc::backend_client::BasicWorkerBuilder,
};
use smg_worker::{
    identity::basic::{Worker, WorkerLoadGuard, WorkerType},
    metrics::writers::{Metrics, WorkerHandles},
};

use crate::{allocations_during, install_recorder};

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

#[tokio::test(flavor = "current_thread")]
async fn a_keyed_request_with_its_key_in_flight_allocates_the_guards_copy_alone() {
    install_recorder();
    let worker = worker();
    // Warm the shard table, intern the gauge label, register the series and cache its handle.
    keyed_request(&worker);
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
    let ((), first_of_key) = allocations_during(|| keyed_request(&worker));
    let ((), unkeyed) =
        allocations_during(|| drop(WorkerLoadGuard::with_key(Arc::clone(&worker), None)));

    eprintln!(
        "routing-key load: {in_flight} allocation calls per keyed request with its key in flight \
         ({gauge_set} per gauge set, updated only on key insert/remove), {from_header} with the \
         key read from the header, {first_of_key} for a key's first request, {unkeyed} for an \
         unkeyed request"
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
