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
        basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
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

fn parse_positive_usize(name: &str, raw: Option<&str>, default: usize) -> Result<usize, String> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    let value: usize = raw
        .parse()
        .map_err(|err| format!("{name}={raw:?} is not a positive integer: {err}"))?;
    if value == 0 {
        return Err(format!("{name} must be > 0, got 0"));
    }
    Ok(value)
}

fn env_positive_usize(name: &str, default: usize) -> Result<usize, String> {
    let raw = match std::env::var(name) {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(err) => return Err(format!("{name} is not valid UTF-8: {err}")),
    };
    parse_positive_usize(name, raw.as_deref(), default)
}

#[test]
fn positive_usize_env_parser_defaults_when_absent_and_rejects_malformed_or_zero() {
    assert_eq!(parse_positive_usize("SMG_ROUNDS", None, 1_000), Ok(1_000));
    assert_eq!(
        parse_positive_usize("SMG_ROUNDS", Some("64"), 1_000),
        Ok(64)
    );
    assert!(parse_positive_usize("SMG_ROUNDS", Some("0"), 1_000).is_err());
    assert!(parse_positive_usize("SMG_ROUNDS", Some("50_000"), 1_000).is_err());
    assert!(parse_positive_usize("SMG_WORKERS", Some("-1"), 512).is_err());
    assert!(parse_positive_usize("SMG_WORKERS", Some(""), 512).is_err());
}

#[test]
#[ignore = "valgrind instruction-count driver"]
fn measure_from_workers_for_valgrind() {
    let size = env_positive_usize("SMG_WORKERS", 512).expect("valid SMG_WORKERS");
    let rounds = env_positive_usize("SMG_ROUNDS", 1_000).expect("valid SMG_ROUNDS");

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
    let rounds = env_positive_usize("SMG_ROUNDS", 20_000).expect("valid SMG_ROUNDS");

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
    let rounds = env_positive_usize("SMG_ROUNDS", 20_000).expect("valid SMG_ROUNDS");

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

fn role_index(worker_type: WorkerType) -> usize {
    match worker_type {
        WorkerType::Regular => 0,
        WorkerType::Prefill => 1,
        WorkerType::Decode => 2,
        WorkerType::Encode => 3,
    }
}

#[test]
fn by_worker_type_allocates_only_summaries_with_no_scratch_vecs() {
    let workers: Vec<Arc<dyn Worker>> = (0..64)
        .map(|i| {
            let wt = if i < 40 {
                WorkerType::Regular
            } else if i < 56 {
                WorkerType::Prefill
            } else {
                WorkerType::Decode
            };
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::<NoConnector>::new(format!("grpc://bt-alloc-{i}:8000"))
                    .worker_type(wt)
                    .model(ModelCard::new("m"))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        })
        .collect();

    let (summaries, allocs) =
        calls_of(|| PoolRoutingSummary::by_worker_type::<4>(&workers, role_index));
    assert_eq!(summaries[0].as_ref().map(|s| s.len()), Some(40));
    assert_eq!(summaries[1].as_ref().map(|s| s.len()), Some(16));
    assert_eq!(summaries[2].as_ref().map(|s| s.len()), Some(8));
    assert!(summaries[3].is_none());
    assert_eq!(
        allocs, 3,
        "by_worker_type should allocate only one Arc<PoolRoutingSummary> per non-empty part"
    );
}

#[test]
fn single_model_fleet_shares_summary_and_keeps_one_observer_per_worker() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let w1 = build_worker("grpc://smf-1:8000", vec![ModelCard::new("m0")]);
    let w2 = build_worker("grpc://smf-2:8000", vec![ModelCard::new("m0")]);
    registry.register(Arc::clone(&w1)).expect("register w1");
    registry.register(Arc::clone(&w2)).expect("register w2");

    let model = registry.model_generation("m0").expect("model m0");
    let fleet = registry.global_generation();
    let model_sum = model
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect("model summary");
    let fleet_sum = fleet
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect("fleet summary");
    assert!(
        Arc::ptr_eq(model_sum, fleet_sum),
        "single-model fleet must share the model generation's routing summary"
    );
    for worker in [&w1, &w2] {
        let rt = worker.runtime_state().expect("runtime");
        let (prev, allocs) = calls_of(|| rt.swap_published_state(OVERLOADED_CODE));
        assert_eq!(prev, AVAILABLE_CODE);
        assert_eq!(allocs, 0);
        assert!(!fleet_sum.all_available());
        let (prev, allocs) = calls_of(|| rt.swap_published_state(AVAILABLE_CODE));
        assert_eq!(prev, OVERLOADED_CODE);
        assert_eq!(allocs, 0);
        assert!(fleet_sum.all_available());
    }
}

#[test]
#[ignore = "valgrind instruction-count driver"]
fn measure_by_worker_type_for_valgrind() {
    let size = env_positive_usize("SMG_WORKERS", 512).expect("valid SMG_WORKERS");
    let rounds = env_positive_usize("SMG_ROUNDS", 1_000).expect("valid SMG_ROUNDS");

    let workers: Vec<Arc<dyn Worker>> = (0..size)
        .map(|i| {
            build_worker(
                &format!("grpc://10.0.0.2:{}", 20_000 + i),
                vec![ModelCard::new("m")],
            )
        })
        .collect();
    let _standing = PoolRoutingSummary::by_worker_type::<4>(&workers, role_index);
    let mut prev = PoolRoutingSummary::by_worker_type::<4>(&workers, role_index);

    for _ in 0..16 {
        let next = PoolRoutingSummary::by_worker_type::<4>(&workers, role_index);
        drop(black_box(prev));
        prev = next;
    }

    let before_calls = CALLS.with(Cell::get);
    for _ in 0..rounds {
        let next = PoolRoutingSummary::by_worker_type::<4>(black_box(&workers), role_index);
        drop(black_box(prev));
        prev = next;
    }
    let total_calls = CALLS.with(Cell::get) - before_calls;
    drop(black_box(prev));

    eprintln!(
        "valgrind_by_worker_type workers={size} rounds={rounds} allocs_per_build={:.2}",
        total_calls as f64 / rounds as f64
    );
}

#[inline(never)]
fn run_single_model_write_rounds(
    registry: &WorkerRegistry<RoutingSnapshot>,
    measured: &mut Vec<Arc<dyn Worker>>,
    retired: &mut Vec<Arc<dyn Worker>>,
) -> Result<(), &'static str> {
    for worker in measured.drain(..) {
        let id = registry.register(worker).ok_or("join")?;
        let _ = black_box(registry.global_generation());
        retired.push(registry.remove(&id).ok_or("leave")?);
    }
    Ok(())
}

#[test]
#[ignore = "valgrind instruction-count driver"]
fn measure_single_model_membership_write_for_valgrind() {
    let size = env_positive_usize("SMG_WORKERS", 512).expect("valid SMG_WORKERS");
    let rounds = env_positive_usize("SMG_ROUNDS", 100).expect("valid SMG_ROUNDS");

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    for i in 0..size.saturating_sub(1) {
        let w = build_worker(
            &format!("grpc://10.0.0.3:{}", 20_000 + i),
            vec![ModelCard::new("m")],
        );
        registry.register(w).expect("register standing worker");
    }
    let warm: Vec<_> = (0..4)
        .map(|_| build_worker("grpc://10.0.0.3:40000", vec![ModelCard::new("m")]))
        .collect();
    let mut measured: Vec<_> = (0..rounds)
        .map(|_| build_worker("grpc://10.0.0.3:40000", vec![ModelCard::new("m")]))
        .collect();

    for worker in warm {
        let id = registry.register(worker).expect("warm join");
        registry.remove(&id).expect("warm leave");
    }

    let mut retired = Vec::with_capacity(rounds);
    let before_calls = CALLS.with(Cell::get);
    run_single_model_write_rounds(&registry, &mut measured, &mut retired)
        .expect("measured membership write rounds");
    let total_calls = CALLS.with(Cell::get) - before_calls;
    drop(black_box(measured));
    drop(black_box(retired));

    eprintln!(
        "valgrind_single_model_write workers={size} rounds={rounds} allocs_per_pair={:.2}",
        total_calls as f64 / rounds as f64
    );
}
