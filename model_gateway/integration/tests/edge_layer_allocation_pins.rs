#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]
#![expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what a request allocated"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    convert::Infallible,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll, Waker},
};

use axum::{body::Body, extract::Request, response::Response};
use http_body::Body as _;
use smg::{
    middleware::{create_logging_layer, AccessLogFields, HttpMetricsLayer, RequestIdLayer},
    observability::inflight_tracker::InFlightRequestTracker,
};
use smg_external_router::metrics::handles::force_on_this_thread;
use tower::{service_fn, util::BoxCloneSyncService, Service, ServiceBuilder};

thread_local! {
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

/// Boxed as the server boxes routes, so a clone of the route shows as an allocation.
fn route(calls: Arc<AtomicUsize>) -> BoxCloneSyncService<Request, Response, Infallible> {
    BoxCloneSyncService::new(service_fn(move |_request: Request| {
        calls.fetch_add(1, Ordering::Relaxed);
        std::future::ready(Ok::<_, Infallible>(Response::new(Body::empty())))
    }))
}

fn edge(calls: Arc<AtomicUsize>) -> impl Service<Request, Response = Response, Error = Infallible> {
    ServiceBuilder::new()
        .layer(RequestIdLayer::new(vec!["x-request-id".to_owned()]))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()))
        .layer(create_logging_layer(AccessLogFields::NONE))
        .service(route(calls))
}

fn one_request(edge: &mut impl Service<Request, Response = Response, Error = Infallible>) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .body(Body::empty())
        .expect("a request");
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        matches!(edge.poll_ready(&mut cx), Poll::Ready(Ok(()))),
        "the edge is ready"
    );
    let mut answer = pin!(edge.call(request));
    let response = match answer.as_mut().poll(&mut cx) {
        Poll::Ready(Ok(response)) => Some(response),
        Poll::Ready(Err(_)) | Poll::Pending => None,
    }
    .expect("the route answers at once");
    assert!(
        response.headers()["x-request-id"]
            .as_bytes()
            .starts_with(b"chatcmpl-"),
        "the edge's own id is echoed"
    );
    let mut body = pin!(response.into_body());
    while let Poll::Ready(Some(frame)) = body.as_mut().poll_frame(&mut cx) {
        frame.expect("a frame");
    }
}

const EDGE_ALLOCATIONS_PER_REQUEST: usize = 14;

#[test]
fn the_edge_s_layers_allocate_this_much_per_request() {
    force_on_this_thread(Some(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut edge = edge(Arc::clone(&calls));
    for _ in 0..512 {
        one_request(&mut edge);
    }
    let least = (0..256)
        .map(|_| allocations_during(|| one_request(&mut edge)).1)
        .min()
        .expect("measured requests");
    force_on_this_thread(None);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        768,
        "the route answered every request"
    );
    eprintln!("allocation calls per request through the edge's three outermost layers: {least}");
    assert_eq!(least, EDGE_ALLOCATIONS_PER_REQUEST);
}
