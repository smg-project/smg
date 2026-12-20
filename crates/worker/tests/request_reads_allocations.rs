#![cfg(feature = "test-util")]
#![expect(
    unsafe_code,
    reason = "count allocation calls through the test allocator"
)]
#![expect(clippy::print_stderr, reason = "report the measured allocation counts")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    sync::Arc,
};

use smg_worker::{
    identity::basic::Worker,
    load::inflight::WorkerLoadGuard,
    metrics::{handles, series},
    test_support::{ready_worker, BasicWorkerBuilder, WorkerRegistry},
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

const WORKERS: [usize; 4] = [2, 8, 32, 128];

const REGISTRY_READS: usize = 12;

fn calls_of<T>(read: impl FnOnce() -> T) -> usize {
    let before = CALLS.with(Cell::get);
    let answer = read();
    let calls = CALLS.with(Cell::get) - before;
    drop(black_box(answer));
    calls
}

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
        ("fleet_snapshot", calls_of(|| registry.fleet_snapshot())),
        (
            "fleet_snapshot_alias",
            calls_of(|| {
                registry
                    .fleet_snapshot()
                    .resolve_model_alias(model)
                    .is_some()
            }),
        ),
        ("is_available", calls_of(|| worker.is_available())),
        (
            "load guard taken and dropped",
            calls_of(|| drop(WorkerLoadGuard::with_key(Arc::clone(worker), None))),
        ),
        ("record_outcome", calls_of(|| worker.record_outcome(200))),
    ]
}

/// Each row is taken on its second run: the first builds what the later ones share.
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
    eprintln!("no store installed");
    let bare = rows();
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
