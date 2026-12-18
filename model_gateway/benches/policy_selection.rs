//! Compare policy selection with and without gathering candidates, then time router placements.
//! The `cache_aware_context` and pair `context` rows use the gRPC selection stage's first attempt
//! with the request's context demand. The path and stage share a fleet and policies.
//!
//! `SMG_CACHE_TRACE=1` or `SMG_CACHE_TRACE_HEADER=1` captures even placements labelled untraced.
//! Each placement group reports the skip once on stderr. Other groups still run.
//!
//! `cargo bench -p smg --features test-util --bench policy_selection`
#![expect(
    clippy::unwrap_used,
    clippy::print_stderr,
    reason = "benchmark code: panicking on setup failure is expected, a skipped group says so on stderr"
)]

use std::{
    collections::HashMap,
    hint::black_box,
    sync::{Arc, Barrier, OnceLock},
    thread,
    time::{Duration, Instant},
};

use criterion::{
    criterion_group, criterion_main, BatchSize, Bencher, BenchmarkId, Criterion, Throughput,
};
use kv_index::{compute_content_hash, request_prefix_hashes};
use metrics_exporter_prometheus::PrometheusHandle;
use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerLoadResponse},
};
use smg::{
    config::types::{ManualAssignmentMode, PolicyConfig, RoutingKeyOverrideConfig},
    observability::metrics::{start_prometheus, PrometheusConfig},
    policies::{
        cost::{build, CandidateInputs, RequestInputs, POLICY_NAMES},
        hash_ring::HashRing,
        kv_index::{
            event_monitor::{bench_support::IndexFeed, KvEventMonitor},
            index_backend::KvIndex,
        },
        CacheAwareConfig, CacheAwarePolicy, ConsistentHashingPolicy, LeastLoadPolicy,
        LoadBalancingPolicy, ManualPolicy, NamedList, PassthroughPolicy, PolicyRegistry,
        PowerOfTwoPolicy, PrefixHashConfig, PrefixHashPolicy, RandomPolicy, RoundRobinPolicy,
        SelectWorkerInfo,
    },
    routers::{
        common::{
            bench_support::{process_trace_configured, PairPath, RegularPath},
            snapshot::WorkerRegistry,
        },
        grpc::{backend_client::BasicWorkerBuilder, SelectionBench},
    },
};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch,
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    load::state::{one_rank_load, TestFeed},
};

const BLOCK_SIZE: usize = 16;
const PROMPT_TOKENS: usize = 4_096;

/// Deterministic pseudo-random fleet state (SplitMix64).
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct Fleet {
    urls: Vec<String>,
    /// Overlap in blocks for the workers that hold part of the prompt (the indexer's map).
    overlap: HashMap<u32, u32>,
    prefix_hashes: Vec<u64>,
}

fn fleet(workers: usize) -> Fleet {
    let urls: Vec<String> = (0..workers)
        .map(|i| format!("http://worker-{i:03}:8000"))
        .collect();
    let overlap = (0..workers as u32)
        .filter(|&i| mix(u64::from(i)).is_multiple_of(3))
        .map(|i| (i, (mix(u64::from(i) + 7) % 256) as u32 + 1))
        .collect();
    let prefix_hashes = (0..PROMPT_TOKENS / BLOCK_SIZE)
        .map(|i| mix(i as u64 + 1_000))
        .collect();
    Fleet {
        urls,
        overlap,
        prefix_hashes,
    }
}

fn gather<'a>(fleet: &'a Fleet, all_workers: bool) -> Vec<CandidateInputs<'a>> {
    fleet
        .urls
        .iter()
        .enumerate()
        .filter_map(|(idx, url)| {
            let overlap = fleet.overlap.get(&(idx as u32)).copied().unwrap_or(0);
            if overlap == 0 && !all_workers {
                return None;
            }
            Some(CandidateInputs {
                idx,
                url,
                device_blocks: f64::from(overlap),
                effective_score: f64::from(overlap),
            })
        })
        .collect()
}

fn request(fleet: &Fleet) -> RequestInputs<'_> {
    RequestInputs {
        prompt_tokens: PROMPT_TOKENS,
        block_size: BLOCK_SIZE,
        request_blocks: PROMPT_TOKENS / BLOCK_SIZE,
        avg_load: 8.0,
        prefix_hashes: Some(&fleet.prefix_hashes),
    }
}

fn bench_select(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_selection/select");
    for workers in [8, 32, 128] {
        let fleet = fleet(workers);
        for name in POLICY_NAMES {
            let policy = build(name, 0.0).unwrap();
            let inputs = gather(&fleet, policy.needs().all_workers);
            let req = request(&fleet);
            group.throughput(Throughput::Elements(1));
            group.bench_with_input(BenchmarkId::new(*name, workers), &inputs, |b, inputs| {
                b.iter(|| black_box(policy.select(black_box(&req), black_box(inputs))));
            });
        }
    }
    group.finish();
}

/// Include the cache-aware host's cost of gathering candidates from the overlap map.
fn bench_gather_and_select(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_selection/gather_and_select");
    let fleet = fleet(128);
    for name in POLICY_NAMES {
        let policy = build(name, 0.0).unwrap();
        let all_workers = policy.needs().all_workers;
        let req = request(&fleet);
        group.throughput(Throughput::Elements(1));
        group.bench_function(BenchmarkId::new(*name, 128), |b| {
            b.iter(|| {
                let inputs = gather(black_box(&fleet), all_workers);
                black_box(policy.select(black_box(&req), &inputs))
            });
        });
    }
    group.finish();
}

/// Like `ready_pool`, use eligible workers without health checks. Each reports queued tokens,
/// running requests and KV pressure, with a live rate on roughly three in four.
/// The router tracks up to three in-flight requests per worker.
fn fed_pool(
    policy: &dyn LoadBalancingPolicy,
    workers: usize,
) -> (
    TestFeed,
    Vec<Arc<dyn Worker>>,
    HashMap<String, WorkerLoadResponse>,
) {
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let pool: Vec<Arc<dyn Worker>> = (0..workers)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://worker-{i:03}:8000"))
                    .worker_type(WorkerType::Regular)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    for worker in &pool {
        worker.republish_state();
    }
    let reports: HashMap<String, WorkerLoadResponse> = pool
        .iter()
        .enumerate()
        .map(|(i, worker)| {
            let draw = |salt: u64| mix(i as u64 * 16 + salt);
            let mut report = one_rank_load(
                (draw(1) % 8_192) as i32,
                (draw(2) % 95) as f64 / 100.0,
                if draw(3) % 4 == 0 {
                    0.0
                } else {
                    500.0 + (draw(3) % 3_500) as f64
                },
            );
            report.loads[0].num_running_reqs = (draw(4) % 12) as i32;
            for _ in 0..draw(5) % 4 {
                worker.increment_load();
            }
            (worker.url().to_string(), report)
        })
        .collect();
    feed.publish(&reports);
    // Warm the tally because the first credit for each worker allocates its entry.
    let info = SelectWorkerInfo::default();
    for _ in 0..workers * 4 {
        black_box(policy.select_worker(&pool, &info));
    }
    (feed, pool, reports)
}

/// `least_load` shares its expected-wait scorer with `power_of_two` and `cache_aware`. It scores
/// eligible workers from reports and subsequent dispatch credit, breaks ties by draw and credits
/// the winner. Both least-load groups hold one write guard at four candidates and split reads
/// from writes at the larger sizes tested.
fn bench_least_load_decision(c: &mut Criterion) {
    let mut group = c.benchmark_group("least_load/decision");
    let tokens: Vec<u32> = (0..1_024).collect();
    for workers in [4, 8, 32, 128] {
        let policy = LeastLoadPolicy::new();
        let (_feed, pool, _reports) = fed_pool(&policy, workers);
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(BenchmarkId::new("workers", workers), &workers, |b, _| {
            b.iter(|| black_box(policy.select_worker(black_box(&pool), black_box(&info))));
        });
    }
    group.finish();
}

/// Republish outside the timer so the sample covers the previous dispatch. The timed decision
/// reads and releases that winner's credit.
fn bench_least_load_after_report(c: &mut Criterion) {
    let mut group = c.benchmark_group("least_load/after_report");
    let tokens: Vec<u32> = (0..1_024).collect();
    for workers in [4, 8] {
        let policy = LeastLoadPolicy::new();
        let (feed, pool, reports) = fed_pool(&policy, workers);
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(BenchmarkId::new("workers", workers), &workers, |b, _| {
            b.iter_batched(
                || feed.publish(&reports),
                |()| black_box(policy.select_worker(black_box(&pool), black_box(&info))),
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

fn ring_pool(workers: usize) -> (Vec<Arc<dyn Worker>>, Arc<HashRing>) {
    let pool = ready_pool(workers);
    let ring = Arc::new(HashRing::new(pool.iter().map(|worker| worker.url())));
    (pool, ring)
}

/// The ring uses worker URLs as in the registry. All workers are eligible. For `prefix_hash`,
/// the deeper boundary's owner is under its load margin, so one lookup suffices.
fn bench_ring_policies(c: &mut Criterion) {
    let mut group = c.benchmark_group("ring_policies/select");
    let tokens: Vec<u32> = (0..1_024).collect();
    for workers in [8, 32, 128] {
        let (pool, ring) = ring_pool(workers);
        let consistent = ConsistentHashingPolicy::new();
        let keyed = SelectWorkerInfo {
            routing_key: Some("session-0001"),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(
            BenchmarkId::new("consistent_hashing", workers),
            &workers,
            |b, _| {
                b.iter(|| black_box(consistent.select_worker(black_box(&pool), black_box(&keyed))));
            },
        );
        let prefix = PrefixHashPolicy::new(PrefixHashConfig {
            cache_boundaries: vec![64, 256],
            ..Default::default()
        });
        let prompt = SelectWorkerInfo {
            tokens: Some(&tokens),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        group.bench_with_input(
            BenchmarkId::new("prefix_hash", workers),
            &workers,
            |b, _| {
                b.iter(|| black_box(prefix.select_worker(black_box(&pool), black_box(&prompt))));
            },
        );
    }
    group.finish();
}

/// Round robin normally keys rotation by eligible set. Like single-worker placement,
/// `round_robin_named` names the whole list. Every worker here is eligible, so rotating
/// by row checks just one worker at either pool size.
fn bench_simple_policy_pick(c: &mut Criterion) {
    let mut group = c.benchmark_group("simple_policies/pick");
    let tokens: Vec<u32> = (0..1_024).collect();
    for workers in [8, 32, 128] {
        let policies: [(&str, Box<dyn LoadBalancingPolicy>); 4] = [
            ("power_of_two", Box::new(PowerOfTwoPolicy::new())),
            ("random", Box::new(RandomPolicy::new())),
            ("round_robin", Box::new(RoundRobinPolicy::new())),
            ("passthrough", Box::new(PassthroughPolicy::new())),
        ];
        for (name, policy) in &policies {
            let (_feed, pool, _reports) = fed_pool(policy.as_ref(), workers);
            let info = SelectWorkerInfo {
                tokens: Some(&tokens),
                ..Default::default()
            };
            group.throughput(Throughput::Elements(1));
            group.bench_with_input(BenchmarkId::new(*name, workers), &workers, |b, _| {
                b.iter(|| black_box(policy.select_worker(black_box(&pool), black_box(&info))));
            });
        }
    }
    for workers in [128, 1_024] {
        let policy = RoundRobinPolicy::new();
        let (_feed, pool, _reports) = fed_pool(&policy, workers);
        let list: Arc<[Arc<dyn Worker>]> = pool.into();
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            named: Some(NamedList {
                list: &list,
                positions: None,
            }),
            ..Default::default()
        };
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(
            BenchmarkId::new("round_robin_named", workers),
            &workers,
            |b, _| {
                b.iter(|| black_box(policy.select_worker(black_box(&list), black_box(&info))));
            },
        );
    }
    group.finish();
}

fn ready_pool(workers: usize) -> Vec<Arc<dyn Worker>> {
    let pool: Vec<Arc<dyn Worker>> = (0..workers)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://worker-{i:03}:8000"))
                    .worker_type(WorkerType::Regular)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    // Both this pool and `fed_pool` publish the state routing reads from registered workers.
    for worker in &pool {
        worker.republish_state();
    }
    pool
}

/// Pin the keys before timing so both the delegated override and the manual policy measure hits.
fn bench_keyed_sticky_hit(c: &mut Criterion) {
    let mut group = c.benchmark_group("keyed_sticky/hit");
    let keys: Vec<String> = (0..16).map(|i| format!("conversation-{i:04}")).collect();
    for workers in [8, 32, 128] {
        let pool = ready_pool(workers);
        let model_id = pool[0].model_id().to_string();
        let registry = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                assignment_mode: ManualAssignmentMode::Delegate,
                ..Default::default()
            },
        );
        let policy = registry.get_default_policy();
        let manual = ManualPolicy::new();
        let infos: Vec<SelectWorkerInfo> = keys
            .iter()
            .map(|key| SelectWorkerInfo {
                rid_key: Some(key),
                ..Default::default()
            })
            .collect();
        for info in &infos {
            black_box(registry.select_worker_for_model(&policy, &model_id, &pool, info));
            black_box(manual.select_worker(&pool, info));
        }
        group.throughput(Throughput::Elements(1));
        let mut next = 0usize;
        group.bench_with_input(BenchmarkId::new("override", workers), &workers, |b, _| {
            b.iter(|| {
                let info = &infos[next % infos.len()];
                next += 1;
                black_box(registry.select_worker_for_model(
                    &policy,
                    &model_id,
                    black_box(&pool),
                    black_box(info),
                ))
            });
        });
        let mut next = 0usize;
        group.bench_with_input(BenchmarkId::new("manual", workers), &workers, |b, _| {
            b.iter(|| {
                let info = &infos[next % infos.len()];
                next += 1;
                black_box(manual.select_worker(black_box(&pool), black_box(info)))
            });
        });
    }
    group.finish();
}

const REGULAR_MODEL: &str = "regular-model";
const PAIR_MODEL: &str = "pair-model";
const PLACEMENT_PROMPT_BLOCKS: usize = 4;
/// Each worker's context window fits the stage's prompt plus its completion budget in tokens.
const PLACEMENT_WINDOW: u32 = 32_768;
const PLACEMENT_BUDGET: u32 = 256;

fn skipped_under_a_process_trace(group: &str) -> bool {
    let traced = process_trace_configured();
    if traced {
        eprintln!(
            "{group}: skipped; unset SMG_CACHE_TRACE and SMG_CACHE_TRACE_HEADER: a process \
             trace switch captures every placement, the untraced cells too"
        );
    }
    traced
}

/// A serving process reuses a metrics handle. Without a recorder each placement rebuilds the key.
/// Run upkeep twice before timing to populate both copies of the metric descriptions.
/// Randomized hashing can otherwise skew the first two batches by different amounts per process.
fn count_as_a_serving_process() -> &'static PrometheusHandle {
    static RECORDER: OnceLock<PrometheusHandle> = OnceLock::new();
    RECORDER.get_or_init(|| {
        let recorder = start_prometheus(PrometheusConfig::default());
        recorder.run_upkeep();
        recorder.run_upkeep();
        recorder
    })
}

/// The recorder retains histogram samples until drained (~2 MB per 65,536 cache-aware placements).
const PLACEMENTS_A_DRAIN: u64 = 1 << 16;

/// Drain outside the timed stretches to bound memory without charging placements for upkeep.
fn time_between_drains<T>(
    b: &mut Bencher<'_>,
    recorder: &PrometheusHandle,
    mut place: impl FnMut() -> T,
) {
    b.iter_custom(|placements| {
        let mut timed = Duration::ZERO;
        let mut left = placements;
        while left > 0 {
            let stretch = left.min(PLACEMENTS_A_DRAIN);
            let started = Instant::now();
            for _ in 0..stretch {
                black_box(place());
            }
            timed += started.elapsed();
            recorder.run_upkeep();
            left -= stretch;
        }
        timed
    });
}

fn stored(tokens: &[u32]) -> KvEventBatch {
    let contents: Vec<_> = tokens
        .chunks(BLOCK_SIZE)
        .map(compute_content_hash)
        .collect();
    let blocks = tokens
        .chunks(BLOCK_SIZE)
        .zip(request_prefix_hashes(&contents))
        .map(|(chunk, prefix)| KvBlock {
            block_hash: prefix.0 as i64,
            token_ids: chunk.to_vec(),
            block_size: BLOCK_SIZE as i32,
            ..Default::default()
        })
        .collect();
    KvEventBatch {
        events: vec![KvCacheEvent {
            event_id: 0,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks,
                ..Default::default()
            })),
        }],
        ..Default::default()
    }
}

fn placement_prompts(count: usize) -> Vec<Vec<u32>> {
    (0..count)
        .map(|p| {
            (0..BLOCK_SIZE * PLACEMENT_PROMPT_BLOCKS)
                .map(|t| (p * 1_000 + t + 1) as u32)
                .collect()
        })
        .collect()
}

/// An event monitor whose index of `model` holds prompt `p` on worker `p` of each pool.
fn holders_monitor(
    model: &str,
    pools: &[Vec<Arc<dyn Worker>>],
    prompts: &[Vec<u32>],
) -> Arc<KvEventMonitor> {
    let index = Arc::new(KvIndex::chain());
    for pool in pools {
        for (p, worker) in pool.iter().enumerate() {
            let mut feed = IndexFeed::new(&index, worker.url()).unwrap();
            feed.apply(&index, &stored(&prompts[p]));
        }
    }
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_index(model, Arc::clone(&index));
    monitor.set_block_size(model, BLOCK_SIZE);
    monitor
}

/// Match `pair_fleet`'s cache-aware thresholds and disable periodic eviction in both fleets.
fn regular_fleet(
    workers: usize,
    cache_aware: bool,
) -> (RegularPath, SelectionBench, Vec<Vec<u32>>) {
    let registry = Arc::new(WorkerRegistry::new());
    let pool: Vec<Arc<dyn Worker>> = (0..workers)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("grpc://regular-{i:04}:9000"))
                    .model(ModelCard::new(REGULAR_MODEL).with_context_length(PLACEMENT_WINDOW))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    for worker in &pool {
        registry.register(Arc::clone(worker)).unwrap();
    }
    let prompts = placement_prompts(workers);
    let policies = if cache_aware {
        let policies = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 10_000));
        policies.set_kv_event_monitor(Some(holders_monitor(REGULAR_MODEL, &[pool], &prompts)));
        policies
    } else {
        PolicyRegistry::new(PolicyConfig::RoundRobin)
    };
    let policies = Arc::new(policies);
    let stage = SelectionBench::regular(
        Arc::clone(&registry),
        Arc::clone(&policies),
        REGULAR_MODEL,
        BLOCK_SIZE * PLACEMENT_PROMPT_BLOCKS,
        PLACEMENT_BUDGET,
    );
    (
        RegularPath::new(registry, policies, REGULAR_MODEL),
        stage,
        prompts,
    )
}

/// The base rows use no filter, wire pin or tried engine. Each cache-aware prompt has one holder.
/// `cache_aware_filtered` accepts every candidate to isolate filter overhead.
/// `cache_aware_first_attempt` uses the HTTP router's entry and fresh attempt ledger filter
/// on the gRPC regular pool.
fn bench_regular_placement(c: &mut Criterion) {
    if skipped_under_a_process_trace("regular_placement") {
        return;
    }
    let recorder = count_as_a_serving_process();
    let mut group = c.benchmark_group("regular_placement");
    for workers in [128, 1_024] {
        for (policy, cache_aware) in [("round_robin", false), ("cache_aware", true)] {
            let (path, stage, prompts) = regular_fleet(workers, cache_aware);
            group.throughput(Throughput::Elements(1));
            let mut next = 0usize;
            group.bench_with_input(BenchmarkId::new(policy, workers), &workers, |b, _| {
                time_between_drains(b, recorder, || {
                    let tokens = &prompts[next % prompts.len()];
                    next += 1;
                    black_box(path.place(Some(black_box(tokens))).unwrap())
                });
            });
            if !cache_aware {
                continue;
            }
            let mut next = 0usize;
            group.bench_with_input(
                BenchmarkId::new("cache_aware_filtered", workers),
                &workers,
                |b, _| {
                    time_between_drains(b, recorder, || {
                        let tokens = &prompts[next % prompts.len()];
                        next += 1;
                        black_box(path.place_filtered(Some(black_box(tokens))).unwrap())
                    });
                },
            );
            let mut next = 0usize;
            group.bench_with_input(
                BenchmarkId::new("cache_aware_first_attempt", workers),
                &workers,
                |b, _| {
                    time_between_drains(b, recorder, || {
                        let tokens = &prompts[next % prompts.len()];
                        next += 1;
                        black_box(path.place_first_attempt(Some(black_box(tokens))).unwrap())
                    });
                },
            );
            let mut next = 0usize;
            group.bench_with_input(
                BenchmarkId::new("cache_aware_context", workers),
                &workers,
                |b, _| {
                    time_between_drains(b, recorder, || {
                        let tokens = &prompts[next % prompts.len()];
                        next += 1;
                        black_box(stage.place(Some(black_box(tokens))).unwrap())
                    });
                },
            );
        }
    }
    group.finish();
}

/// Mean per-thread time per placement on a shared path. Give each thread a free core.
/// Pinning all threads to one core measures queueing. Round robin records no histogram to drain.
fn bench_regular_placement_from_threads(c: &mut Criterion) {
    if skipped_under_a_process_trace("regular_placement_threads") {
        return;
    }
    count_as_a_serving_process();
    let (path, _stage, prompts) = regular_fleet(128, false);
    let mut group = c.benchmark_group("regular_placement_threads");
    group.throughput(Throughput::Elements(1));
    for threads in [1u32, 4, 8] {
        group.bench_with_input(
            BenchmarkId::new("round_robin", threads),
            &threads,
            |b, &threads| {
                b.iter_custom(|placements| {
                    let placements = usize::try_from(placements).unwrap();
                    let start = Barrier::new(threads as usize);
                    let timed: Duration = thread::scope(|scope| {
                        let placing: Vec<_> = (0..threads as usize)
                            .map(|first| {
                                let (path, prompts, start) = (&path, &prompts, &start);
                                scope.spawn(move || {
                                    start.wait();
                                    let started = Instant::now();
                                    for placement in first..first + placements {
                                        let tokens = &prompts[placement % prompts.len()];
                                        black_box(path.place(Some(black_box(tokens))).unwrap());
                                    }
                                    started.elapsed()
                                })
                            })
                            .collect();
                        placing
                            .into_iter()
                            .map(|placed| placed.join().unwrap())
                            .sum()
                    });
                    timed / threads
                });
            },
        );
    }
    group.finish();
}

/// Every prefill can pair with every decode. Each role has its own policy, with a shared
/// event index for cache-aware placement.
fn pair_fleet(side: usize, cache_aware: bool) -> (PairPath, SelectionBench, Vec<Vec<u32>>) {
    let registry = Arc::new(WorkerRegistry::new());
    let mut pools: Vec<Vec<Arc<dyn Worker>>> = Vec::new();
    for (host, role) in [
        ("prefill", WorkerType::Prefill),
        ("decode", WorkerType::Decode),
    ] {
        let pool: Vec<Arc<dyn Worker>> = (0..side)
            .map(|i| {
                Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://{host}-{i:03}:9000"))
                        .model(ModelCard::new(PAIR_MODEL).with_context_length(PLACEMENT_WINDOW))
                        .worker_type(role)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                        .kv_connector("NixlConnector")
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect();
        for worker in &pool {
            registry.register(Arc::clone(worker)).unwrap();
        }
        pools.push(pool);
    }
    let prompts = placement_prompts(side);
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    if cache_aware {
        let monitor = holders_monitor(PAIR_MODEL, &pools, &prompts);
        let policy = |pool: &[Arc<dyn Worker>]| {
            let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
                eviction_interval_secs: 0,
                block_size: BLOCK_SIZE,
                ..Default::default()
            });
            policy.init_workers(pool);
            policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));
            Arc::new(policy)
        };
        policies.set_prefill_policy(policy(&pools[0]));
        policies.set_decode_policy(policy(&pools[1]));
    } else {
        policies.set_prefill_policy(Arc::new(RoundRobinPolicy::new()));
        policies.set_decode_policy(Arc::new(RoundRobinPolicy::new()));
    }
    let stage = SelectionBench::pair(
        Arc::clone(&registry),
        Arc::clone(&policies),
        PAIR_MODEL,
        BLOCK_SIZE * PLACEMENT_PROMPT_BLOCKS,
        PLACEMENT_BUDGET,
    );
    (
        PairPath::new(registry, policies, PAIR_MODEL),
        stage,
        prompts,
    )
}

/// Without an admission window, pick among open prefills, then among the winner's open partners.
/// Cache-aware requests hit one holder per role. The `context` rows run without cache tracing.
fn bench_pair_placement(c: &mut Criterion) {
    if skipped_under_a_process_trace("pair_placement") {
        return;
    }
    let recorder = count_as_a_serving_process();
    let mut group = c.benchmark_group("pair_placement");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for side in [64, 512] {
        for (policy, cache_aware) in [("round_robin", false), ("cache_aware", true)] {
            let (path, stage, prompts) = pair_fleet(side, cache_aware);
            for (mode, traced) in [("untraced", false), ("traced", true)] {
                group.throughput(Throughput::Elements(1));
                let mut next = 0usize;
                group.bench_with_input(
                    BenchmarkId::new(format!("{policy}/{mode}"), side),
                    &side,
                    |b, _| {
                        time_between_drains(b, recorder, || {
                            let tokens = &prompts[next % prompts.len()];
                            next += 1;
                            let pair =
                                runtime.block_on(path.place(Some(black_box(tokens)), traced));
                            black_box(pair.unwrap())
                        });
                    },
                );
            }
            group.throughput(Throughput::Elements(1));
            let mut next = 0usize;
            group.bench_with_input(
                BenchmarkId::new(format!("{policy}/context"), side),
                &side,
                |b, _| {
                    time_between_drains(b, recorder, || {
                        let tokens = &prompts[next % prompts.len()];
                        next += 1;
                        black_box(stage.place_pair(Some(black_box(tokens))).unwrap())
                    });
                },
            );
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_select,
    bench_gather_and_select,
    bench_least_load_decision,
    bench_least_load_after_report,
    bench_ring_policies,
    bench_simple_policy_pick,
    bench_keyed_sticky_hit,
    bench_regular_placement,
    bench_regular_placement_from_threads,
    bench_pair_placement
);
criterion_main!(benches);
