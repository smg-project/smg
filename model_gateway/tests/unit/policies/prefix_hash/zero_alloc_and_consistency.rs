#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
use std::hint::black_box;
use std::{
    any::Any,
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
        basic::{BasicWorker, ConnectionMode, Worker, WorkerLoadGuard, WorkerMetadata},
        error::WorkerResult,
    },
    test_support::no_health_check,
};

use super::*;
use crate::{
    engine_host::hash_ring::HashRing,
    policies::{test_support::make_workers, with_pre_admitted},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

#[derive(Debug)]
struct ScriptedLoadWorker {
    inner: BasicWorker,
    loads: Vec<usize>,
    reads: Arc<AtomicUsize>,
    flip_not_ready_on_read: Option<usize>,
    overload_seq: Vec<bool>,
    overload_reads: Arc<AtomicUsize>,
}

impl ScriptedLoadWorker {
    fn with_loads(url: &str, loads: Vec<usize>) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
        Self::with_loads_and_flip(url, loads, None)
    }

    fn with_loads_and_flip(
        url: &str,
        loads: Vec<usize>,
        flip_not_ready_on_read: Option<usize>,
    ) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
        let inner = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build();
        let reads = Arc::new(AtomicUsize::new(0));
        let worker = Arc::new(Self {
            inner,
            loads,
            reads: Arc::clone(&reads),
            flip_not_ready_on_read,
            overload_seq: Vec::new(),
            overload_reads: Arc::new(AtomicUsize::new(0)),
        });
        (worker, reads)
    }

    fn with_overload_seq(
        url: &str,
        overload_seq: Vec<bool>,
    ) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
        let inner = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build();
        let overload_reads = Arc::new(AtomicUsize::new(0));
        let worker = Arc::new(Self {
            inner,
            loads: vec![0],
            reads: Arc::new(AtomicUsize::new(0)),
            flip_not_ready_on_read: None,
            overload_seq,
            overload_reads: Arc::clone(&overload_reads),
        });
        (worker, overload_reads)
    }
}

#[async_trait]
impl Worker for ScriptedLoadWorker {
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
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
    fn is_overloaded(&self) -> bool {
        if self.overload_seq.is_empty() {
            return false;
        }
        let n = self.overload_reads.fetch_add(1, Ordering::SeqCst);
        let idx = n.min(self.overload_seq.len() - 1);
        self.overload_seq[idx]
    }
    fn load(&self) -> usize {
        let n = self.reads.fetch_add(1, Ordering::SeqCst);
        if self.flip_not_ready_on_read == Some(n) {
            self.inner.set_status(WorkerStatus::NotReady);
        }
        let idx = n.min(self.loads.len().saturating_sub(1));
        self.loads.get(idx).copied().unwrap_or(0)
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
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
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
}

fn reference_token_boundary_prefixes<'a>(
    boundaries: &[usize],
    tokens: &'a [u32],
) -> Vec<(usize, &'a [u8])> {
    boundaries
        .iter()
        .rev()
        .filter(|&&boundary| boundary <= tokens.len())
        .map(|&boundary| (boundary, bytemuck::cast_slice(&tokens[..boundary])))
        .collect()
}

fn reference_text_boundary_prefixes<'a>(
    boundaries: &[usize],
    text: &'a str,
) -> Vec<(usize, &'a [u8])> {
    let mut prefixes = Vec::new();
    let mut chars = text.char_indices();
    let mut consumed = 0usize;
    for &boundary in boundaries {
        let budget = boundary.saturating_mul(CHARS_PER_TOKEN);
        while consumed < budget && chars.next().is_some() {
            consumed += 1;
        }
        if consumed < budget {
            break;
        }
        let end = chars
            .clone()
            .next()
            .map_or(text.len(), |(offset, _)| offset);
        prefixes.push((boundary, &text.as_bytes()[..end]));
    }
    prefixes.reverse();
    prefixes
}

fn reference_select_worker_impl(
    policy: &PrefixHashPolicy,
    workers: &[Arc<dyn Worker>],
    info: &SelectWorkerInfo,
) -> (Option<usize>, Branch, usize) {
    if workers.is_empty() {
        return (None, Branch::NoHealthyWorkers, 0);
    }

    let candidates: Vec<(usize, &[u8])> = if let Some(key) = info.routing_key {
        vec![(0, key.as_bytes())]
    } else {
        match (info.tokens, info.request_text) {
            (Some(tokens), _) if !tokens.is_empty() => {
                let c = reference_token_boundary_prefixes(&policy.config.cache_boundaries, tokens);
                if c.is_empty() {
                    vec![(0, policy.fixed_depth_token_prefix(tokens))]
                } else {
                    c
                }
            }
            (_, Some(text)) if !text.is_empty() => {
                let c = reference_text_boundary_prefixes(&policy.config.cache_boundaries, text);
                if c.is_empty() {
                    vec![(0, policy.fixed_depth_text_prefix(text))]
                } else {
                    c
                }
            }
            _ => {
                return (
                    PrefixHashPolicy::least_loaded_healthy(workers),
                    Branch::NoRoutingKey,
                    0,
                );
            }
        }
    };

    let healthy_workers: Vec<(usize, &Arc<dyn Worker>)> = workers
        .iter()
        .enumerate()
        .filter(|(_, w)| super::super::is_pre_admitted() || w.is_healthy_and_eligible())
        .collect();
    if healthy_workers.is_empty() {
        return (None, Branch::NoHealthyWorkers, 0);
    }
    let total_load: usize = healthy_workers.iter().map(|(_, w)| w.load()).sum();
    let num_workers = healthy_workers.len();

    if let Some(ref ring) = info.hash_ring {
        let healthy_at = |url: &str| {
            healthy_workers
                .iter()
                .rfind(|(_, worker)| worker.url() == url)
        };
        let mut initial: Option<(usize, usize)> = None;
        let mut key_buf = [0u8; 16];
        for &(level, key_bytes) in &candidates {
            let prefix_hash = xxhash_rust::xxh3::xxh3_64(key_bytes);
            let key = ring_key(prefix_hash, &mut key_buf);
            let found = Cell::new(None);
            if ring
                .find_healthy_url(key, |url| {
                    found.set(healthy_at(url));
                    found.get().is_some()
                })
                .is_none()
            {
                continue;
            }
            let Some(&(idx, worker)) = found.get() else {
                continue;
            };
            if policy.load_ok(worker.load(), total_load, num_workers) {
                return (Some(idx), Branch::RingHit, level);
            }
            if initial.is_none() {
                initial = Some((idx, level));
            }
        }
        if let Some((initial_idx, initial_level)) = initial {
            let least_loaded = healthy_workers
                .iter()
                .filter(|(_, w)| policy.load_ok(w.load(), total_load, num_workers))
                .min_by_key(|(_, w)| w.load());
            if let Some(&(idx, _)) = least_loaded {
                return (Some(idx), Branch::LoadBalanceWalk, 0);
            }
            return (Some(initial_idx), Branch::LoadBalanceWalk, initial_level);
        }
    }

    (
        PrefixHashPolicy::least_loaded_healthy(workers),
        Branch::FallbackLeastLoad,
        0,
    )
}

#[test]
fn token_and_text_boundary_iterators_match_reference_across_edge_cases() {
    let boundary_sets = [
        vec![],
        vec![0],
        vec![1],
        vec![0, 1, 3],
        vec![2, 4, 8, 16],
        vec![4, 4, 8],
        vec![8, 4, 12, 2],
        vec![usize::MAX],
    ];
    let token_lengths = [0usize, 1, 2, 3, 4, 7, 8, 16, 20];
    let texts = [
        "",
        "a",
        "abcd",
        "é中🌊!",
        "🌊🌊🌊🌊abcdéééé中中中中tail",
        "0123456789abcdef0123456789abcdef01234567",
        "🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中",
    ];

    for boundaries in &boundary_sets {
        let policy = PrefixHashPolicy::new(PrefixHashConfig {
            cache_boundaries: boundaries.clone(),
            ..Default::default()
        });
        for &len in &token_lengths {
            let tokens: Vec<u32> = (0..len as u32).collect();
            let got: Vec<_> = policy.token_boundary_prefixes(&tokens).collect();
            let expected = reference_token_boundary_prefixes(boundaries, &tokens);
            assert_eq!(got, expected, "tokens len={len} boundaries={boundaries:?}");
        }
        for &text in &texts {
            let got: Vec<_> = policy.text_boundary_prefixes(text).collect();
            let expected = reference_text_boundary_prefixes(boundaries, text);
            assert_eq!(got, expected, "text={text:?} boundaries={boundaries:?}");
        }
    }
}

#[test]
fn selection_matches_reference_across_prompts_duplicates_health_and_overload() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        prefix_token_count: 8,
        load_factor: 1.0,
        balance_abs_threshold: 0,
        cache_boundaries: vec![2, 4, 8],
    });
    let workers = make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w0:8000",
        "http://w2:8000",
        "http://w1:8000",
    ]);
    // Stale URLs match no worker, so the walk also skips ring members it cannot place on.
    let ring = Arc::new(HashRing::new([
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
        "http://stale-a:8000",
        "http://stale-b:8000",
    ]));
    let stale_ring = Arc::new(HashRing::new([
        "http://missing-1:8000",
        "http://missing-2:8000",
    ]));

    let token_cases: Vec<Vec<u32>> = vec![
        vec![],
        vec![42],
        (10..12).collect(),
        (20..24).collect(),
        (30..38).collect(),
        (40..56).collect(),
    ];
    let text_cases = [
        "",
        "hi",
        "🌊🌊🌊🌊🌊🌊🌊🌊",
        "🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中🌊aé中!",
    ];

    let _load_guards = [
        WorkerLoadGuard::with_key(workers[2].clone(), None),
        WorkerLoadGuard::with_key(workers[2].clone(), None),
        WorkerLoadGuard::with_key(workers[2].clone(), None),
        WorkerLoadGuard::with_key(workers[3].clone(), None),
    ];

    for mask in 0u8..32 {
        for (i, w) in workers.iter().enumerate() {
            let status = if (mask & (1 << i)) != 0 {
                WorkerStatus::Ready
            } else {
                WorkerStatus::NotReady
            };
            w.set_status(status);
        }

        for ring_opt in [Some(Arc::clone(&ring)), Some(Arc::clone(&stale_ring)), None] {
            for tokens in &token_cases {
                let info = SelectWorkerInfo {
                    tokens: Some(tokens),
                    hash_ring: ring_opt.clone(),
                    ..Default::default()
                };
                assert_eq!(
                    policy.select_worker_impl(&workers, &info),
                    reference_select_worker_impl(&policy, &workers, &info),
                    "tokens len={} mask={mask:05b}",
                    tokens.len(),
                );
            }
            for &text in &text_cases {
                let info = SelectWorkerInfo {
                    request_text: Some(text),
                    hash_ring: ring_opt.clone(),
                    ..Default::default()
                };
                assert_eq!(
                    policy.select_worker_impl(&workers, &info),
                    reference_select_worker_impl(&policy, &workers, &info),
                    "text={text:?} mask={mask:05b}",
                );
            }
            let keyed = SelectWorkerInfo {
                routing_key: Some("session-dup"),
                hash_ring: ring_opt,
                ..Default::default()
            };
            assert_eq!(
                policy.select_worker_impl(&workers, &keyed),
                reference_select_worker_impl(&policy, &workers, &keyed),
                "routing_key mask={mask:05b}",
            );
        }
    }

    assert_eq!(
        policy.select_worker_impl(&[], &SelectWorkerInfo::default()),
        (None, Branch::NoHealthyWorkers, 0)
    );
}

#[test]
fn duplicate_url_picks_last_healthy_and_falls_back_to_earlier_when_last_unhealthy() {
    let policy = PrefixHashPolicy::with_defaults();
    let workers = make_workers(&["http://dup:8000", "http://dup:8000"]);
    let ring = Arc::new(HashRing::new(["http://dup:8000"]));
    let info = SelectWorkerInfo {
        routing_key: Some("k"),
        hash_ring: Some(ring),
        ..Default::default()
    };

    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(1), Branch::RingHit, 0)
    );

    workers[1].set_status(WorkerStatus::NotReady);
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(0), Branch::RingHit, 0)
    );
}

#[test]
fn overload_fallback_breaks_minimum_load_ties_by_lowest_index() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
    let ring = Arc::new(HashRing::new(["http://w2:8000"]));
    let _heavy = [
        WorkerLoadGuard::with_key(workers[2].clone(), None),
        WorkerLoadGuard::with_key(workers[2].clone(), None),
        WorkerLoadGuard::with_key(workers[2].clone(), None),
    ];
    let _tie0 = WorkerLoadGuard::with_key(workers[0].clone(), None);
    let _tie1 = WorkerLoadGuard::with_key(workers[1].clone(), None);

    let info = SelectWorkerInfo {
        routing_key: Some("tie-key"),
        hash_ring: Some(ring),
        ..Default::default()
    };
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(0), Branch::LoadBalanceWalk, 0)
    );
}

#[test]
fn pre_admitted_admits_not_ready_workers_on_ring_and_fallback() {
    let policy = PrefixHashPolicy::with_defaults();
    let workers = make_workers(&["http://w0:8000", "http://w1:8000"]);
    for w in &workers {
        w.set_status(WorkerStatus::NotReady);
    }
    let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
    let info_ring = SelectWorkerInfo {
        routing_key: Some("pre-admitted"),
        hash_ring: Some(ring),
        ..Default::default()
    };
    let info_no_ring = SelectWorkerInfo {
        routing_key: Some("pre-admitted"),
        ..Default::default()
    };

    assert_eq!(
        policy.select_worker_impl(&workers, &info_ring),
        (None, Branch::NoHealthyWorkers, 0)
    );
    let (picked, branch, _) = with_pre_admitted(|| policy.select_worker_impl(&workers, &info_ring));
    assert!(picked.is_some());
    assert_eq!(branch, Branch::RingHit);

    let (fallback_picked, fallback_branch, _) =
        with_pre_admitted(|| policy.select_worker_impl(&workers, &info_no_ring));
    assert_eq!(fallback_picked, Some(0));
    assert_eq!(fallback_branch, Branch::FallbackLeastLoad);
}

#[test]
fn overload_fallback_reads_each_worker_load_once_under_concurrent_change() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 0,
        ..Default::default()
    });
    // Ring only names w0 so w0 is deterministically the overloaded initial target.
    let (w0, _) = ScriptedLoadWorker::with_loads("http://w0:8000", vec![100]);
    // w1 returns 5 during total_load and 5 on the single fallback read, then 999 if read again.
    let (w1, w1_reads) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![5, 5, 999]);
    let (w2, _) = ScriptedLoadWorker::with_loads("http://w2:8000", vec![20]);
    let workers = vec![w0, w1, w2];
    let ring = Arc::new(HashRing::new(["http://w0:8000"]));
    let info = SelectWorkerInfo {
        routing_key: Some("consistent-fallback"),
        hash_ring: Some(ring),
        ..Default::default()
    };

    let (selected, branch, level) = policy.select_worker_impl(&workers, &info);
    assert_eq!(
        (selected, branch, level),
        (Some(1), Branch::LoadBalanceWalk, 0)
    );
    assert_eq!(
        w1_reads.load(Ordering::SeqCst),
        2,
        "w1 load must be read once for total_load and once in fallback, never twice in fallback"
    );
}

#[test]
fn overload_fallback_returns_deepest_initial_when_no_worker_passes_load_ok() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 0,
        cache_boundaries: vec![4, 8],
        ..Default::default()
    });
    let probe_workers = make_workers(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
    let ring = Arc::new(HashRing::new(probe_workers.iter().map(|w| w.url())));
    let mut tokens = Vec::new();
    let mut deep_idx = 0usize;
    let mut shallow_idx = 0usize;
    for seed in 0..1000u32 {
        tokens = (seed..seed + 8).collect();
        let d = policy
            .select_worker_impl(
                &probe_workers,
                &SelectWorkerInfo {
                    tokens: Some(&tokens),
                    hash_ring: Some(Arc::clone(&ring)),
                    ..Default::default()
                },
            )
            .0
            .expect("deep owner");
        let s = policy
            .select_worker_impl(
                &probe_workers,
                &SelectWorkerInfo {
                    tokens: Some(&tokens[..4]),
                    hash_ring: Some(Arc::clone(&ring)),
                    ..Default::default()
                },
            )
            .0
            .expect("shallow owner");
        if d != s {
            deep_idx = d;
            shallow_idx = s;
            break;
        }
    }
    assert_ne!(
        deep_idx, shallow_idx,
        "expected distinct deep and shallow owners"
    );

    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(3);
    for i in 0..3 {
        let url = format!("http://w{i}:8000");
        let loads = if i == deep_idx {
            // 1st read: deep ring candidate (reused in pool fold), 2nd read: fallback (100).
            vec![100, 100]
        } else if i == shallow_idx {
            // 1st read: total_load (10), 2nd read: shallow ring candidate (100 > avg), 3rd: fallback (100).
            vec![10, 100, 100]
        } else {
            // 1st read: total_load (10), 2nd read: fallback spikes to 100 (> avg 40.33).
            vec![10, 100]
        };
        workers.push(ScriptedLoadWorker::with_loads(&url, loads).0);
    }

    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        hash_ring: Some(ring),
        ..Default::default()
    };
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(deep_idx), Branch::LoadBalanceWalk, 8)
    );
}

#[test]
fn ring_hit_within_absolute_threshold_skips_pool_load_scan() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 10,
        ..Default::default()
    });
    let ring = Arc::new(HashRing::new(["http://w0:8000"]));
    let info = SelectWorkerInfo {
        routing_key: Some("fast-path"),
        hash_ring: Some(ring),
        ..Default::default()
    };

    for owner_load in [0usize, 9, 10] {
        let (w0, _) = ScriptedLoadWorker::with_loads("http://w0:8000", vec![owner_load]);
        let (w1, peer_reads) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![0]);
        let workers = vec![w0, w1];
        assert_eq!(
            policy.select_worker_impl(&workers, &info),
            (Some(0), Branch::RingHit, 0)
        );
        assert_eq!(
            peer_reads.load(Ordering::SeqCst),
            0,
            "owner load {owner_load} <= abs threshold 10 must not scan peer loads"
        );
    }

    // Over the absolute margin the pool is scanned: 25 exceeds 23.0 (avg 13.0 + 10), so w1 takes it.
    let (w0, _) = ScriptedLoadWorker::with_loads("http://w0:8000", vec![25]);
    let (w1, peer_reads) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![0]);
    let workers = vec![w0, w1];
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(1), Branch::LoadBalanceWalk, 0)
    );
    assert!(peer_reads.load(Ordering::SeqCst) > 0);
}

#[test]
fn concurrent_owner_load_increase_reuses_owner_sample_in_pool_total() {
    let policy = PrefixHashPolicy::with_defaults();
    // With load_factor=1.25, balance_abs_threshold=10, and one idle peer, consistent samples of
    // 22 (> 21.5) and 23 (> 22.0) are both overloaded. Reading 22 for the owner and 23 in the
    // pool fold would accept 22 <= 22.0 as a RingHit unless the initial sample is reused.
    let (w0, w0_reads) = ScriptedLoadWorker::with_loads("http://w0:8000", vec![22, 23]);
    let (w1, _) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![0]);
    let workers = vec![w0, w1];
    let ring = Arc::new(HashRing::new(["http://w0:8000"]));
    let info = SelectWorkerInfo {
        routing_key: Some("load-spike"),
        hash_ring: Some(ring),
        ..Default::default()
    };

    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(1), Branch::LoadBalanceWalk, 0)
    );
    assert_eq!(
        w0_reads.load(Ordering::SeqCst),
        2,
        "owner load must be read once for ring check (reused in pool fold) and once in fallback"
    );
}

#[test]
fn owner_becoming_ineligible_during_pool_scan_or_fallback_is_never_selected() {
    let policy = PrefixHashPolicy::with_defaults();
    let ring = Arc::new(HashRing::new(["http://w0:8000"]));
    let info = SelectWorkerInfo {
        routing_key: Some("flip-not-ready"),
        hash_ring: Some(Arc::clone(&ring)),
        ..Default::default()
    };

    // Case 1: owner flips NotReady right after the ring probe (before the lazy pool scan) while
    // its peer is idle. Pool scan excludes w0 (total_load=0), so w0 must be discarded, not picked.
    let (w0, _) = ScriptedLoadWorker::with_loads_and_flip("http://w0:8000", vec![100], Some(0));
    let (w1, _) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![0]);
    assert_eq!(
        policy.select_worker_impl(&[w0, w1], &info),
        (Some(1), Branch::FallbackLeastLoad, 0)
    );

    // Case 1b: sole owner flips NotReady before pool scan -> NoHealthyWorkers.
    let (sole, _) = ScriptedLoadWorker::with_loads_and_flip("http://w0:8000", vec![100], Some(0));
    assert_eq!(
        policy.select_worker_impl(&[sole], &info),
        (None, Branch::NoHealthyWorkers, 0)
    );

    // Case 2: owner stays Ready through pool scan (saved as `initial`), then flips NotReady during
    // LoadBalanceWalk when all workers fail load_ok; must recheck eligibility and fall back to w1.
    let strict = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 0,
        ..Default::default()
    });
    let (w0, _) =
        ScriptedLoadWorker::with_loads_and_flip("http://w0:8000", vec![100, 100], Some(1));
    let (w1, _) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![10, 100]);
    assert_eq!(
        strict.select_worker_impl(&[w0, w1], &info),
        (Some(1), Branch::FallbackLeastLoad, 0)
    );
}

#[test]
fn ring_miss_when_all_workers_are_in_ring_reads_eligibility_once() {
    let policy = PrefixHashPolicy::with_defaults();
    let (w0, overload_reads) =
        ScriptedLoadWorker::with_overload_seq("http://w0:8000", vec![true, false]);
    let ring = Arc::new(HashRing::new(["http://w0:8000"]));
    let info = SelectWorkerInfo {
        request_text: Some("hello"),
        hash_ring: Some(ring),
        ..Default::default()
    };

    assert_eq!(
        policy.select_worker_impl(&[w0], &info),
        (None, Branch::NoHealthyWorkers, 0)
    );
    assert_eq!(overload_reads.load(Ordering::SeqCst), 1);
}

#[test]
fn multi_boundary_ring_miss_resets_ineligible_count_for_unringed_fallback() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 0,
        cache_boundaries: vec![2, 4],
        ..Default::default()
    });
    let ring = Arc::new(HashRing::new(["http://w0:8000", "http://w1:8000"]));
    let mut tokens = Vec::new();
    for seed in 0..1000u32 {
        let candidate: Vec<u32> = (seed..seed + 4).collect();
        let mut buf = [0u8; 16];
        let key = ring_key(
            xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(&candidate)),
            &mut buf,
        );
        if ring.find_healthy_url(key, |_| true) == Some("http://w1:8000") {
            tokens = candidate;
            break;
        }
    }
    assert!(!tokens.is_empty());

    let (w0, _) = ScriptedLoadWorker::with_loads_and_flip("http://w0:8000", vec![100], Some(0));
    let (w1, _) = ScriptedLoadWorker::with_loads("http://w1:8000", vec![0]);
    w1.set_status(WorkerStatus::NotReady);
    let (w2, _) = ScriptedLoadWorker::with_loads("http://w2:8000", vec![0]);
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        hash_ring: Some(ring),
        ..Default::default()
    };

    assert_eq!(
        policy.select_worker_impl(&[w0, w1, w2], &info),
        (Some(2), Branch::FallbackLeastLoad, 0)
    );
}

#[test]
fn multi_boundary_text_overload_steps_back_through_three_boundaries() {
    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.0,
        balance_abs_threshold: 0,
        cache_boundaries: vec![1, 2, 3],
        ..Default::default()
    });
    let workers = make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
        "http://w3:8000",
        "http://w4:8000",
        "http://w5:8000",
    ]);
    let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));

    let mut chosen_text = String::new();
    let mut owners = (0usize, 0usize, 0usize);
    for seed in 0..2000u32 {
        let candidate = format!("🌊{seed:03}é{seed:03}中{seed:03}tail");
        let prefixes: Vec<_> = policy.text_boundary_prefixes(&candidate).collect();
        assert_eq!(prefixes.len(), 3);
        let owner_for = |bytes: &[u8]| {
            let mut buf = [0u8; 16];
            let key = ring_key(xxhash_rust::xxh3::xxh3_64(bytes), &mut buf);
            let url = ring.find_healthy_url(key, |_| true).expect("ring owner");
            workers
                .iter()
                .position(|w| w.url() == url)
                .expect("worker index")
        };
        let o3 = owner_for(prefixes[0].1);
        let o2 = owner_for(prefixes[1].1);
        let o1 = owner_for(prefixes[2].1);
        if o3 != o2 && o2 != o1 && o3 != o1 {
            chosen_text = candidate;
            owners = (o3, o2, o1);
            break;
        }
    }
    assert!(
        !chosen_text.is_empty(),
        "expected three distinct boundary owners"
    );

    let info = SelectWorkerInfo {
        request_text: Some(&chosen_text),
        hash_ring: Some(ring),
        ..Default::default()
    };
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(owners.0), Branch::RingHit, 3)
    );

    let _busy3 = [
        WorkerLoadGuard::with_key(workers[owners.0].clone(), None),
        WorkerLoadGuard::with_key(workers[owners.0].clone(), None),
        WorkerLoadGuard::with_key(workers[owners.0].clone(), None),
    ];
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(owners.1), Branch::RingHit, 2)
    );

    let _busy2 = [
        WorkerLoadGuard::with_key(workers[owners.1].clone(), None),
        WorkerLoadGuard::with_key(workers[owners.1].clone(), None),
        WorkerLoadGuard::with_key(workers[owners.1].clone(), None),
    ];
    assert_eq!(
        policy.select_worker_impl(&workers, &info),
        (Some(owners.2), Branch::RingHit, 1)
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn selection_performs_zero_heap_allocations_across_all_paths() {
    use crate::routers::grpc::testing::bytes_allocated_during as bytes_allocated;

    // Prove the thread-local jemalloc counter is live before asserting zero allocations.
    assert!(
        bytes_allocated(|| {
            let probe = black_box(Vec::<u8>::with_capacity(256));
            black_box(probe);
        }) >= 256,
        "thread.allocatedp must observe heap allocations"
    );

    let policy = PrefixHashPolicy::new(PrefixHashConfig {
        load_factor: 1.25,
        balance_abs_threshold: 0,
        cache_boundaries: vec![16, 64, 256],
        ..Default::default()
    });
    let tokens: Vec<u32> = (0..512).collect();
    let text = "🌊aé中".repeat(300);

    for n in [16usize, 64, 256] {
        let urls: Vec<String> = (0..n).map(|i| format!("http://w{i:03}:8000")).collect();
        let url_refs: Vec<&str> = urls.iter().map(String::as_str).collect();
        let workers = make_workers(&url_refs);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));

        let token_info = SelectWorkerInfo {
            tokens: Some(&tokens),
            hash_ring: Some(Arc::clone(&ring)),
            ..Default::default()
        };
        let text_info = SelectWorkerInfo {
            request_text: Some(&text),
            hash_ring: Some(Arc::clone(&ring)),
            ..Default::default()
        };
        let keyed_info = SelectWorkerInfo {
            routing_key: Some("session-zero-alloc"),
            hash_ring: Some(Arc::clone(&ring)),
            ..Default::default()
        };
        let no_ring_info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };

        let _ = policy.select_worker_impl(&workers, &token_info);
        let _ = policy.select_worker_impl(&workers, &text_info);
        let (keyed_owner, _, _) = policy.select_worker_impl(&workers, &keyed_info);
        let _ = policy.select_worker_impl(&workers, &no_ring_info);

        assert!(
            bytes_allocated(|| {
                black_box(reference_select_worker_impl(&policy, &workers, &token_info));
            }) > 0,
            "baseline Vec-collecting reference allocates at {n} workers"
        );

        assert_eq!(
            bytes_allocated(|| {
                let (idx, branch, level) = policy.select_worker_impl(&workers, &token_info);
                assert!(idx.is_some());
                assert_eq!(branch, Branch::RingHit);
                assert_eq!(level, 256);
            }),
            0,
            "tokenized ring-hit path must not allocate at {n} workers"
        );
        assert_eq!(
            bytes_allocated(|| {
                let (idx, branch, level) = policy.select_worker_impl(&workers, &text_info);
                assert!(idx.is_some());
                assert_eq!(branch, Branch::RingHit);
                assert_eq!(level, 256);
            }),
            0,
            "text boundary ring-hit path must not allocate at {n} workers"
        );
        assert_eq!(
            bytes_allocated(|| {
                let (idx, branch, _) = policy.select_worker_impl(&workers, &keyed_info);
                assert!(idx.is_some());
                assert_eq!(branch, Branch::RingHit);
            }),
            0,
            "routing-key ring-hit path must not allocate at {n} workers"
        );
        assert_eq!(
            bytes_allocated(|| {
                let (idx, branch, _) = policy.select_worker_impl(&workers, &no_ring_info);
                assert!(idx.is_some());
                assert_eq!(branch, Branch::FallbackLeastLoad);
            }),
            0,
            "no-ring fallback path must not allocate at {n} workers"
        );

        let _even_loads: Vec<_> = workers
            .iter()
            .map(|w| WorkerLoadGuard::with_key(w.clone(), None))
            .collect();
        assert_eq!(
            bytes_allocated(|| {
                let (idx, branch, _) = policy.select_worker_impl(&workers, &token_info);
                assert!(idx.is_some());
                assert_eq!(branch, Branch::RingHit);
            }),
            0,
            "high-load ring-hit path must not allocate at {n} workers"
        );

        let owner = keyed_owner.expect("keyed ring owner");
        let _overload: Vec<_> = (0..10)
            .map(|_| WorkerLoadGuard::with_key(workers[owner].clone(), None))
            .collect();
        assert_eq!(
            bytes_allocated(|| {
                let (idx, branch, _) = policy.select_worker_impl(&workers, &keyed_info);
                assert!(idx.is_some());
                assert_ne!(idx, Some(owner));
                assert_eq!(branch, Branch::LoadBalanceWalk);
            }),
            0,
            "overload LoadBalanceWalk path must not allocate at {n} workers"
        );
    }
}
