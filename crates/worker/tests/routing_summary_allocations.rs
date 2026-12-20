//! Allocation pins and valgrind instruction-count drivers for
//! [`PoolRoutingSummary`] attachment and published-state transition compaction.

#![cfg(feature = "runtime")]
#![expect(
    unsafe_code,
    reason = "count allocation calls through the test allocator"
)]
#![expect(clippy::print_stderr, reason = "report measured allocation counts")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    sync::Arc,
};

use smg_worker::{
    connection::engine::NoConnector,
    identity::{
        basic::{ConnectionMode, RuntimeType, Worker},
        builder::BasicWorkerBuilder,
    },
    model_card::ModelCard,
    registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
    runtime::{PoolRoutingSummary, PublishedRouting},
    worker::{HealthCheckConfig, WorkerStatus},
};

const AVAILABLE_CODE: u8 = 1;
const OVERLOADED_CODE: u8 = 6;

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: forwarded to the system allocator with the caller's layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was returned by `System.alloc` with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: `ptr` and `layout` come from `System` and the caller upholds `size`.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn calls_of<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.with(Cell::get);
    let out = work();
    let calls = CALLS.with(Cell::get) - before;
    (out, calls)
}

fn no_health_check() -> HealthCheckConfig {
    HealthCheckConfig {
        disable_health_check: true,
        ..HealthCheckConfig::default()
    }
}

fn build_worker(url: &str, models: Vec<ModelCard>) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new(url)
            .models(models)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    worker
}

#[test]
fn three_model_worker_transitions_allocate_nothing_across_fleet_swaps() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = build_worker(
        "grpc://alloc-3m:8000",
        vec![
            ModelCard::new("m0"),
            ModelCard::new("m1"),
            ModelCard::new("m2"),
        ],
    );
    let rt = worker.runtime_state().expect("basic worker runtime");
    registry
        .register(Arc::clone(&worker))
        .expect("register 3-model worker");

    assert_eq!(rt.swap_published_state(OVERLOADED_CODE), AVAILABLE_CODE);
    assert_eq!(rt.swap_published_state(AVAILABLE_CODE), OVERLOADED_CODE);

    let mut per_join = Vec::new();
    for join in 0..=4usize {
        if join > 0 {
            let extra = build_worker(
                &format!("grpc://alloc-u-{join}:8000"),
                vec![ModelCard::new(format!("u{join}"))],
            );
            registry.register(extra).expect("register unrelated worker");
        }
        let (prev_on, allocs_on) = calls_of(|| rt.swap_published_state(OVERLOADED_CODE));
        assert_eq!(prev_on, AVAILABLE_CODE);
        let (prev_off, allocs_off) = calls_of(|| rt.swap_published_state(AVAILABLE_CODE));
        assert_eq!(prev_off, OVERLOADED_CODE);
        per_join.push((allocs_on, allocs_off));

        let global_snap = registry
            .global_generation()
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("fleet summary")
            .try_snapshot()
            .expect("quiescent fleet summary");
        assert_eq!(global_snap.count(PublishedRouting::Available), join + 1);
    }

    assert_eq!(
        per_join,
        vec![(0, 0); 5],
        "3-model worker runtime transitions allocated across fleet swaps: {per_join:?}"
    );
}

#[test]
fn three_model_worker_set_overloaded_does_not_toggle_allocations_across_fleet_swaps() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = build_worker(
        "grpc://alloc-toggle-3m:8000",
        vec![
            ModelCard::new("m0"),
            ModelCard::new("m1"),
            ModelCard::new("m2"),
        ],
    );
    registry
        .register(Arc::clone(&worker))
        .expect("register 3-model worker");

    assert!(worker.set_overloaded(true));
    assert!(worker.set_overloaded(false));

    let mut per_join = Vec::new();
    for join in 0..=4usize {
        if join > 0 {
            let extra = build_worker(
                &format!("grpc://alloc-toggle-u-{join}:8000"),
                vec![ModelCard::new(format!("u{join}"))],
            );
            registry.register(extra).expect("register unrelated worker");
        }
        let (changed_on, allocs_on) = calls_of(|| worker.set_overloaded(true));
        assert!(changed_on);
        let (changed_off, allocs_off) = calls_of(|| worker.set_overloaded(false));
        assert!(changed_off);
        per_join.push((allocs_on, allocs_off));
    }

    assert_eq!(
        per_join,
        vec![per_join[0]; 5],
        "3-model worker set_overloaded toggled allocations across fleet swaps: {per_join:?}"
    );
}

#[test]
#[ignore = "valgrind instruction-count driver"]
fn measure_from_workers_for_valgrind() {
    let size: usize = std::env::var("SMG_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let rounds: usize = std::env::var("SMG_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000);

    let workers: Vec<Arc<dyn Worker>> = (0..size)
        .map(|i| {
            build_worker(
                &format!("grpc://10.0.0.1:{}", 20_000 + i),
                vec![ModelCard::new("m")],
            )
        })
        .collect();
    // Hold one standing summary per worker to match a model + fleet pool layout.
    let _standing = PoolRoutingSummary::from_workers(&workers).expect("standing summary");
    let mut prev = PoolRoutingSummary::from_workers(&workers).expect("initial summary");

    for _ in 0..16 {
        let next = PoolRoutingSummary::from_workers(&workers).expect("warm summary");
        drop(black_box(prev));
        prev = next;
    }

    let before_calls = CALLS.with(Cell::get);
    for _ in 0..rounds {
        let next = PoolRoutingSummary::from_workers(black_box(&workers)).expect("summary");
        drop(black_box(prev));
        prev = next;
    }
    let total_calls = CALLS.with(Cell::get) - before_calls;
    drop(black_box(prev));

    eprintln!(
        "valgrind_from_workers workers={size} rounds={rounds} allocs_per_build={:.2}",
        total_calls as f64 / rounds as f64
    );
}

#[test]
#[ignore = "valgrind instruction-count driver"]
fn measure_swap_published_state_for_valgrind() {
    let rounds: usize = std::env::var("SMG_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = build_worker(
        "grpc://bench-3m:8000",
        vec![
            ModelCard::new("m0"),
            ModelCard::new("m1"),
            ModelCard::new("m2"),
        ],
    );
    let rt = worker.runtime_state().expect("basic worker runtime");
    registry
        .register(Arc::clone(&worker))
        .expect("register 3-model worker");

    // Trigger one fleet generation swap so the 5th summary spills transiently into overflow.
    let extra = build_worker("grpc://bench-u1:8000", vec![ModelCard::new("u1")]);
    registry.register(extra).expect("register unrelated worker");

    let before_calls = CALLS.with(Cell::get);
    for i in 0..rounds {
        let code = if i % 2 == 0 {
            OVERLOADED_CODE
        } else {
            AVAILABLE_CODE
        };
        let _ = black_box(rt.swap_published_state(code));
    }
    let total_calls = CALLS.with(Cell::get) - before_calls;

    eprintln!(
        "valgrind_transition_3m rounds={rounds} allocs_per_transition={:.4}",
        total_calls as f64 / rounds as f64
    );
}

#[test]
#[ignore = "valgrind instruction-count driver"]
fn measure_swap_published_state_inline_for_valgrind() {
    let rounds: usize = std::env::var("SMG_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = build_worker("grpc://bench-1m:8000", vec![ModelCard::new("m0")]);
    let rt = worker.runtime_state().expect("basic worker runtime");
    registry
        .register(Arc::clone(&worker))
        .expect("register 1-model worker");

    let before_calls = CALLS.with(Cell::get);
    for i in 0..rounds {
        let code = if i % 2 == 0 {
            OVERLOADED_CODE
        } else {
            AVAILABLE_CODE
        };
        let _ = black_box(rt.swap_published_state(code));
    }
    let total_calls = CALLS.with(Cell::get) - before_calls;

    eprintln!(
        "valgrind_transition_1m rounds={rounds} allocs_per_transition={:.4}",
        total_calls as f64 / rounds as f64
    );
}
