use std::{
    any::Any,
    collections::HashSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use async_trait::async_trait;
use openai_protocol::worker::{WorkerStatus, WorkerType};
use smg_worker::{
    connection::engine::EngineConnection,
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{ConnectionMode, Worker, WorkerMetadata},
        error::WorkerResult,
    },
    runtime::RoutingState,
};

use super::*;
use crate::policies::test_support::make_worker;

#[derive(Debug)]
struct ScriptedWorker {
    inner: Arc<dyn Worker>,
    loads: Vec<usize>,
    load_cursor: AtomicUsize,
    eligible_steps: Vec<bool>,
    eligible_cursor: AtomicUsize,
    max_running: Option<u16>,
    overloaded: bool,
}

impl ScriptedWorker {
    fn new(url: &str, loads: Vec<usize>, max_running: Option<u16>) -> Arc<Self> {
        Arc::new(Self {
            inner: make_worker(url),
            loads,
            load_cursor: AtomicUsize::new(0),
            eligible_steps: Vec::new(),
            eligible_cursor: AtomicUsize::new(0),
            max_running,
            overloaded: false,
        })
    }

    fn with_eligibility(url: &str, steps: Vec<bool>, overloaded: bool) -> Arc<Self> {
        Arc::new(Self {
            inner: make_worker(url),
            loads: vec![0],
            load_cursor: AtomicUsize::new(0),
            eligible_steps: steps,
            eligible_cursor: AtomicUsize::new(0),
            max_running: None,
            overloaded,
        })
    }

    fn load_reads(&self) -> usize {
        self.load_cursor.load(Ordering::SeqCst)
    }

    fn eligible_reads(&self) -> usize {
        self.eligible_cursor.load(Ordering::SeqCst)
    }

    fn next_eligible(&self) -> bool {
        let step = self.eligible_cursor.fetch_add(1, Ordering::SeqCst);
        if self.eligible_steps.is_empty() {
            true
        } else {
            self.eligible_steps[step.min(self.eligible_steps.len() - 1)]
        }
    }
}

#[async_trait]
impl Worker for ScriptedWorker {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn url(&self) -> &str {
        self.inner.url()
    }

    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }

    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }

    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }

    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }

    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }

    fn load(&self) -> usize {
        let step = self.load_cursor.fetch_add(1, Ordering::SeqCst);
        self.loads[step.min(self.loads.len() - 1)]
    }

    fn increment_load(&self) {
        self.inner.increment_load();
    }

    fn decrement_load(&self) {
        self.inner.decrement_load();
    }

    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }

    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.inner.routing_key_inflight(routing_key)
    }

    fn increment_routing_key_load(&self, routing_key: &str) {
        self.inner.increment_routing_key_load(routing_key);
    }

    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.inner.decrement_routing_key_load(routing_key);
    }

    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }

    fn increment_processed(&self) {
        self.inner.increment_processed();
    }

    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }

    fn max_running_requests(&self) -> Option<u16> {
        self.max_running
    }

    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }

    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }

    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }

    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }

    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }

    fn is_healthy_and_eligible(&self) -> bool {
        self.next_eligible() && !self.overloaded
    }

    fn routing_state(&self) -> RoutingState {
        let healthy = self.next_eligible();
        let step = self.load_cursor.load(Ordering::SeqCst);
        let load = self.loads[step.min(self.loads.len() - 1)];
        RoutingState {
            healthy,
            can_execute: true,
            load,
            processed: 0,
            overloaded: self.overloaded,
            stalled: false,
        }
    }
}

fn key_for_slot(modulo: usize, want: usize) -> String {
    for n in 0..10_000u32 {
        let key = format!("slot-{modulo}-{n}");
        if (HashRing::hash_position(&key) as usize) % modulo == want {
            return key;
        }
    }
    panic!("failed to find key hashing to slot {want} mod {modulo}");
}

fn reference_consistent_hash(
    workers: &[Arc<dyn Worker>],
    overload_lifted: bool,
    key: &str,
) -> Option<usize> {
    let healthy: Vec<usize> = workers
        .iter()
        .enumerate()
        .filter(|(_, w)| ConsistentHashingPolicy::is_worker_eligible(w, overload_lifted))
        .map(|(idx, _)| idx)
        .collect();
    if healthy.is_empty() {
        return None;
    }
    Some(healthy[(HashRing::hash_position(key) as usize) % healthy.len()])
}

fn reference_bounded_hash(
    workers: &[Arc<dyn Worker>],
    overload_lifted: bool,
    key: &str,
    cap: usize,
) -> Option<usize> {
    let healthy: Vec<usize> = workers
        .iter()
        .enumerate()
        .filter(|(_, w)| ConsistentHashingPolicy::is_worker_eligible(w, overload_lifted))
        .map(|(idx, _)| idx)
        .collect();
    if healthy.is_empty() {
        return None;
    }
    let start = (HashRing::hash_position(key) as usize) % healthy.len();
    let rotated = (0..healthy.len()).map(|off| healthy[(start + off) % healthy.len()]);
    rotated
        .clone()
        .find(|&idx| {
            let w = &workers[idx];
            let limit = w
                .max_running_requests()
                .map_or(cap, |m| cap.min(usize::from(m)));
            w.load() < limit
        })
        .or_else(|| {
            rotated.min_by_key(|&idx| {
                let w = &workers[idx];
                let load = w.load();
                let at_capacity = w
                    .max_running_requests()
                    .is_some_and(|m| load >= usize::from(m));
                (at_capacity, load)
            })
        })
}

#[test]
fn bounded_load_cap_uses_exact_u128_mean_and_clamps_final_quotient() {
    let single: Vec<Arc<dyn Worker>> = vec![ScriptedWorker::new(
        "http://w0:8000",
        vec![usize::MAX],
        None,
    )];
    assert_eq!(
        ConsistentHashingPolicy::bounded_load_cap(&single, false),
        Some(usize::MAX)
    );

    let pair: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://w0:8000", vec![usize::MAX], None),
        ScriptedWorker::new("http://w1:8000", vec![5], None),
    ];
    let expected_pair =
        usize::try_from(((usize::MAX as u128 + 6) * 5).div_ceil(8)).expect("fits in usize");
    assert_eq!(
        ConsistentHashingPolicy::bounded_load_cap(&pair, false),
        Some(expected_pair)
    );

    // Balanced high loads `[M / 2 + 1, M / 2]` sum to `M = usize::MAX`; evaluating in `u128`
    // yields `5 * M.div_ceil(8)` instead of prematurely clamping the numerator before division,
    // so slot-0 worker 0 stays admitted instead of spilling to worker 1.
    let half = usize::MAX / 2;
    let high_balanced: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://w0:8000", vec![half + 1], None),
        ScriptedWorker::new("http://w1:8000", vec![half], None),
    ];
    assert_eq!(
        ConsistentHashingPolicy::bounded_load_cap(&high_balanced, false),
        Some(5 * usize::MAX.div_ceil(8))
    );
    let policy = ConsistentHashingPolicy::new();
    let slot0_key = key_for_slot(2, 0);
    let slot0_info = SelectWorkerInfo {
        routing_key: Some(&slot0_key),
        ..Default::default()
    };
    assert_eq!(
        policy.select_worker_bounded(&high_balanced, &slot0_info),
        Some(0),
        "balanced high-load worker 0 must remain under its 1.25x mean cap"
    );

    let saturated_with_idle: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://w0:8000", vec![usize::MAX], None),
        ScriptedWorker::new("http://w1:8000", vec![0], None),
    ];
    assert_eq!(
        policy.select_worker_bounded(&saturated_with_idle, &slot0_info),
        Some(1),
        "saturated total_load must not wrap cap to 0 or panic"
    );

    let below_mean: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://w0:8000", vec![0], None),
        ScriptedWorker::new("http://w1:8000", vec![1], None),
    ];
    assert_eq!(
        ConsistentHashingPolicy::bounded_load_cap(&below_mean, false),
        Some(1)
    );
    let at_mean_one: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://w0:8000", vec![1], None),
        ScriptedWorker::new("http://w1:8000", vec![1], None),
    ];
    assert_eq!(
        ConsistentHashingPolicy::bounded_load_cap(&at_mean_one, false),
        Some(2)
    );
    let balanced: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://w0:8000", vec![2], None),
        ScriptedWorker::new("http://w1:8000", vec![2], None),
    ];
    assert_eq!(
        ConsistentHashingPolicy::bounded_load_cap(&balanced, false),
        Some(4)
    );
}

#[test]
fn find_by_bounded_hash_snapshots_worker_load_once_per_candidate() {
    // Worker 0's scripted load is 8, then 10, then 8. One snapshot (8, below its limit of 10)
    // must outrank worker 1's 9; re-reading 10 would mark it at capacity and lose.
    let w0 = ScriptedWorker::new("http://w0:8000", vec![8, 10, 8], Some(10));
    let w1 = ScriptedWorker::new("http://w1:8000", vec![9], Some(10));
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::clone(&w0) as Arc<dyn Worker>,
        Arc::clone(&w1) as Arc<dyn Worker>,
    ];
    let key = key_for_slot(2, 0);
    let info = SelectWorkerInfo::default();

    let picked = ConsistentHashingPolicy::find_by_bounded_hash(&workers, &info, &key, 5);
    assert_eq!(
        picked,
        Some(0),
        "single load snapshot must pick lighter worker 0 (load 8) over worker 1 (load 9)"
    );
    assert_eq!(w0.load_reads(), 1, "worker 0 load must be read once");
    assert_eq!(w1.load_reads(), 1, "worker 1 load must be read once");

    // Reverse drop from limit (10) to limit - 1 (9) between reads must not invert tie-break.
    let w0 = ScriptedWorker::new("http://w0:8000", vec![10, 10, 9], Some(10));
    let w1 = ScriptedWorker::new("http://w1:8000", vec![10, 10, 10], Some(10));
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::clone(&w0) as Arc<dyn Worker>,
        Arc::clone(&w1) as Arc<dyn Worker>,
    ];
    let start_at_one = key_for_slot(2, 1);

    let picked = ConsistentHashingPolicy::find_by_bounded_hash(&workers, &info, &start_at_one, 5);
    assert_eq!(
        picked,
        Some(1),
        "equal first snapshots must keep rotated start worker 1"
    );
    assert_eq!(w0.load_reads(), 1);
    assert_eq!(w1.load_reads(), 1);
}

#[test]
fn random_fallback_never_returns_none_when_health_flips_mid_call() {
    let policy = ConsistentHashingPolicy::new();

    for overload_lifted in [false, true] {
        let info = SelectWorkerInfo {
            overload_lifted,
            ..Default::default()
        };
        for _ in 0..64 {
            let w0 = ScriptedWorker::with_eligibility("http://w0:8000", vec![true], false);
            let w1 = ScriptedWorker::with_eligibility("http://w1:8000", vec![true, false], false);
            let workers: Vec<Arc<dyn Worker>> = vec![
                Arc::clone(&w0) as Arc<dyn Worker>,
                Arc::clone(&w1) as Arc<dyn Worker>,
            ];

            let (plain_idx, plain_branch) = policy.select_worker_impl(&workers, &info);
            assert!(
                matches!(plain_idx, Some(0 | 1)),
                "plain random fallback returned None despite healthy worker 0"
            );
            assert_eq!(plain_branch, Branch::RandomFallback);
            assert_eq!(w0.eligible_reads(), 1);
            assert_eq!(w1.eligible_reads(), 1);

            let b0 =
                ScriptedWorker::with_eligibility("http://b0:8000", vec![true], overload_lifted);
            let b1 = ScriptedWorker::with_eligibility(
                "http://b1:8000",
                vec![true, false],
                overload_lifted,
            );
            let bounded_workers: Vec<Arc<dyn Worker>> = vec![
                Arc::clone(&b0) as Arc<dyn Worker>,
                Arc::clone(&b1) as Arc<dyn Worker>,
            ];

            let (bounded_idx, bounded_branch) = policy.select_bounded_impl(&bounded_workers, &info);
            assert!(
                matches!(bounded_idx, Some(0 | 1)),
                "bounded random fallback returned None despite eligible worker 0 (overload_lifted={overload_lifted})"
            );
            assert_eq!(bounded_branch, Branch::RandomFallback);
            assert_eq!(b0.eligible_reads(), 1);
            assert_eq!(b1.eligible_reads(), 1);
        }
    }

    let empty_healthy: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::with_eligibility("http://u0:8000", vec![false], false),
        ScriptedWorker::with_eligibility("http://u1:8000", vec![false], false),
    ];
    let info = SelectWorkerInfo::default();
    assert_eq!(
        policy.select_worker_impl(&empty_healthy, &info),
        (None, Branch::NoHealthyWorkers)
    );
    assert_eq!(
        policy.select_bounded_impl(&empty_healthy, &info),
        (None, Branch::NoHealthyWorkers)
    );

    let three: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::with_eligibility("http://t0:8000", vec![true], false),
        ScriptedWorker::with_eligibility("http://t1:8000", vec![true], false),
        ScriptedWorker::with_eligibility("http://t2:8000", vec![true], false),
    ];
    let mut seen = [false; 3];
    for _ in 0..256 {
        let (idx, branch) = policy.select_worker_impl(&three, &info);
        assert_eq!(branch, Branch::RandomFallback);
        seen[idx.expect("healthy pool must select a worker")] = true;
    }
    assert_eq!(
        seen,
        [true, true, true],
        "reservoir sampling must cover every eligible worker"
    );
}

#[test]
fn keyed_fallbacks_read_eligibility_once_and_never_shift_to_unowned_worker() {
    // For `hash % 6 == 4`, both `[A, B, C]` (`4 % 3 == 1`) and `[B, C]` (`4 % 2 == 0`) map to B.
    // If A flips ineligible after its first eligibility read, single-snapshot modulo must still
    // select B and never shift to C.
    let key = key_for_slot(6, 4);
    let info = SelectWorkerInfo::default();

    let a = ScriptedWorker::with_eligibility("http://a:8000", vec![true, false], false);
    let b = ScriptedWorker::with_eligibility("http://b:8000", vec![true], false);
    let c = ScriptedWorker::with_eligibility("http://c:8000", vec![true], false);
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::clone(&a) as Arc<dyn Worker>,
        Arc::clone(&b) as Arc<dyn Worker>,
        Arc::clone(&c) as Arc<dyn Worker>,
    ];
    assert_eq!(
        ConsistentHashingPolicy::find_by_consistent_hash(&workers, &info, &key),
        Some(1),
        "find_by_consistent_hash must compute slot from one eligibility snapshot (B, never C)"
    );
    assert_eq!(a.eligible_reads(), 1);
    assert_eq!(b.eligible_reads(), 1);
    assert_eq!(c.eligible_reads(), 1);

    let ba = ScriptedWorker::with_eligibility("http://ba:8000", vec![true, false], false);
    let bb = ScriptedWorker::with_eligibility("http://bb:8000", vec![true], false);
    let bc = ScriptedWorker::with_eligibility("http://bc:8000", vec![true], false);
    let bounded_workers: Vec<Arc<dyn Worker>> = vec![
        Arc::clone(&ba) as Arc<dyn Worker>,
        Arc::clone(&bb) as Arc<dyn Worker>,
        Arc::clone(&bc) as Arc<dyn Worker>,
    ];
    assert_eq!(
        ConsistentHashingPolicy::find_by_bounded_hash(&bounded_workers, &info, &key, 4),
        Some(1),
        "find_by_bounded_hash must compute start from one eligibility snapshot (B, never C)"
    );
    assert_eq!(ba.eligible_reads(), 1);
    assert_eq!(bb.eligible_reads(), 1);
    assert_eq!(bc.eligible_reads(), 1);
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn keyed_fallbacks_reuse_the_eligible_scratch_without_allocating() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let key = key_for_slot(6, 4);
    let info = SelectWorkerInfo::default();
    // Steady-state modulo lookups reuse thread-local scratch with zero heap allocations.
    let alloc_pool: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| {
            ScriptedWorker::new(&format!("http://z{i}:8000"), vec![1], Some(4)) as Arc<dyn Worker>
        })
        .collect();
    let _ = ConsistentHashingPolicy::find_by_consistent_hash(&alloc_pool, &info, &key);
    let _ = ConsistentHashingPolicy::find_by_bounded_hash(&alloc_pool, &info, &key, 4);
    let probe_bytes = bytes_allocated_during(|| {
        std::hint::black_box(Vec::<usize>::with_capacity(8));
    });
    assert!(
        probe_bytes >= 64,
        "allocator counter did not record Vec alloc"
    );
    assert_eq!(
        bytes_allocated_during(|| {
            assert!(
                ConsistentHashingPolicy::find_by_consistent_hash(&alloc_pool, &info, &key)
                    .is_some()
            );
        }),
        0,
        "find_by_consistent_hash must not heap-allocate in steady state"
    );
    assert_eq!(
        bytes_allocated_during(|| {
            assert!(
                ConsistentHashingPolicy::find_by_bounded_hash(&alloc_pool, &info, &key, 4)
                    .is_some()
            );
        }),
        0,
        "find_by_bounded_hash must not heap-allocate in steady state"
    );
}

#[test]
fn consistent_and_bounded_hash_match_reference_parity_and_tie_breaking() {
    let info = SelectWorkerInfo::default();
    let empty: Vec<Arc<dyn Worker>> = vec![];
    assert_eq!(
        ConsistentHashingPolicy::find_by_consistent_hash(&empty, &info, "k"),
        None
    );
    assert_eq!(
        ConsistentHashingPolicy::find_by_bounded_hash(&empty, &info, "k", 4),
        None
    );

    let single: Vec<Arc<dyn Worker>> =
        vec![ScriptedWorker::new("http://s0:8000", vec![5], Some(5))];
    assert_eq!(
        ConsistentHashingPolicy::find_by_consistent_hash(&single, &info, "k"),
        Some(0)
    );
    assert_eq!(
        ConsistentHashingPolicy::find_by_bounded_hash(&single, &info, "k", 5),
        Some(0)
    );

    // Mixed healthy/unhealthy pool: check every rotated start across 32 keys.
    let mut mixed: Vec<Arc<dyn Worker>> = (0..7)
        .map(|i| {
            let w: Arc<dyn Worker> = ScriptedWorker::new(
                &format!("http://m{i}:8000"),
                vec![[6, 2, 10, 4, 6, 3, 5][i]],
                [Some(6), Some(4), Some(10), None, Some(8), Some(3), Some(5)][i],
            );
            w
        })
        .collect();
    mixed[1] = ScriptedWorker::with_eligibility("http://m1:8000", vec![false], false);
    mixed[4] = ScriptedWorker::with_eligibility("http://m4:8000", vec![false], false);

    for k in 0..32u32 {
        let key = format!("parity-key-{k}");
        assert_eq!(
            ConsistentHashingPolicy::find_by_consistent_hash(&mixed, &info, &key),
            reference_consistent_hash(&mixed, false, &key),
            "consistent hash mismatch on {key}"
        );
        for cap in [1, 4, 6, 12] {
            assert_eq!(
                ConsistentHashingPolicy::find_by_bounded_hash(&mixed, &info, &key, cap),
                reference_bounded_hash(&mixed, false, &key, cap),
                "bounded hash mismatch on {key} cap={cap}"
            );
        }
    }

    // Gapped pool whose bounded pick varies across rotated starts for both all-tied over-cap
    // (cap=1) and all-admitted (cap=4), verifying ineligible indices do not shift rotation.
    let mut even: Vec<Arc<dyn Worker>> = (0..7)
        .map(|i| {
            ScriptedWorker::new(&format!("http://e{i}:8000"), vec![1], None) as Arc<dyn Worker>
        })
        .collect();
    even[1] = ScriptedWorker::with_eligibility("http://e1:8000", vec![false], false);
    even[4] = ScriptedWorker::with_eligibility("http://e4:8000", vec![false], false);
    for cap in [1, 4] {
        let mut picks = HashSet::new();
        for k in 0..32u32 {
            let key = format!("parity-key-{k}");
            let got = ConsistentHashingPolicy::find_by_bounded_hash(&even, &info, &key, cap);
            assert_eq!(
                got,
                reference_bounded_hash(&even, false, &key, cap),
                "gapped bounded hash mismatch on {key} cap={cap}"
            );
            picks.extend(got);
        }
        assert!(
            picks.len() > 1,
            "gapped bounded parity keys must cover more than one rotated start (cap={cap})"
        );
    }

    // Explicit tie-breaking between tail (seen >= start) and head (seen < start) when all exceed cap:
    // workers 0..4 all have load=6 >= cap=4; workers 0 and 2 have limit=8 (not at capacity, load=6),
    // workers 1 and 3 have limit=6 (at capacity, load=6).
    let tie_pool: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://t0:8000", vec![6], Some(8)),
        ScriptedWorker::new("http://t1:8000", vec![6], Some(6)),
        ScriptedWorker::new("http://t2:8000", vec![6], Some(8)),
        ScriptedWorker::new("http://t3:8000", vec![6], Some(6)),
    ];
    for start in 0..4 {
        let key = key_for_slot(4, start);
        assert_eq!(
            ConsistentHashingPolicy::find_by_bounded_hash(&tie_pool, &info, &key, 4),
            reference_bounded_hash(&tie_pool, false, &key, 4),
            "rotated tie-break mismatch at start={start}"
        );
    }

    // Head strictly better than tail when all exceed cap: worker 0 has load=4 (under limit 8),
    // workers 1..3 have load=6 (under limit 8); starting at 2 must pick head worker 0.
    let head_wins: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://h0:8000", vec![4], Some(8)),
        ScriptedWorker::new("http://h1:8000", vec![6], Some(8)),
        ScriptedWorker::new("http://h2:8000", vec![6], Some(8)),
        ScriptedWorker::new("http://h3:8000", vec![6], Some(8)),
    ];
    let key = key_for_slot(4, 2);
    assert_eq!(
        ConsistentHashingPolicy::find_by_bounded_hash(&head_wins, &info, &key, 4),
        Some(0)
    );

    // Wrap-around admission: tail (2, 3) at cap, head (0, 1) under cap -> picks first in head (0).
    let wrap_admit: Vec<Arc<dyn Worker>> = vec![
        ScriptedWorker::new("http://a0:8000", vec![2], Some(8)),
        ScriptedWorker::new("http://a1:8000", vec![1], Some(8)),
        ScriptedWorker::new("http://a2:8000", vec![4], Some(8)),
        ScriptedWorker::new("http://a3:8000", vec![5], Some(8)),
    ];
    assert_eq!(
        ConsistentHashingPolicy::find_by_bounded_hash(&wrap_admit, &info, &key, 4),
        Some(0)
    );

    // Rotated admission when both head and tail workers are under cap: must start at `start`
    // (seen >= start), never return an earlier head worker first.
    let all_under: Vec<Arc<dyn Worker>> = (0..4)
        .map(|i| {
            ScriptedWorker::new(&format!("http://u{i}:8000"), vec![1], Some(8)) as Arc<dyn Worker>
        })
        .collect();
    for start in 0..4 {
        let slot_key = key_for_slot(4, start);
        assert_eq!(
            ConsistentHashingPolicy::find_by_bounded_hash(&all_under, &info, &slot_key, 4),
            Some(start),
            "under-cap rotated lookup must pick start slot {start}"
        );
    }
}
