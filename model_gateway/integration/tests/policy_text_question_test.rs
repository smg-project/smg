//! This binary isolates the counting allocator. Counts exclude other threads. It installs no
//! recorder, so `force_on_this_thread` simulates the gateway retaining handles after installation.
//! Without retained handles, keyed hits also pay to build metric keys.
//! - Content-blind HTTP dispatch checks whether to keep each body. The registry caches requirements
//!   when policies are added or removed so checks stay allocation-free regardless of model count.
//! - For eight eligible workers, a filtered list without an exact size hint grows from four entries
//!   to eight. Least-load, prefix hash and manual each pay two allocations for it here.
//! - Publishing before each measured least-load and power-of-two pick releases prior credit,
//!   leaving at most one dispatch per worker in the tally.
//! - Prefix hash uses one lookup here since the deeper boundary's owner is within its load margin.

#![expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    sync::Arc,
};

use http::HeaderMap;
use openai_protocol::worker::HealthCheckConfig;
use smg::{
    config::types::{ManualAssignmentMode, PolicyConfig, RoutingKeyOverrideConfig},
    observability::metrics::Metrics,
    policies::{
        hash_ring::HashRing, ConsistentHashingPolicy, LeastLoadPolicy, LoadBalancingPolicy,
        ManualPolicy, PassthroughPolicy, PolicyRegistry, PowerOfTwoPolicy, PrefixHashConfig,
        PrefixHashPolicy, RandomPolicy, SelectWorkerInfo,
    },
    routers::grpc::backend_client::BasicWorkerBuilder,
};
use smg_external_router::metrics::handles::force_on_this_thread;
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    load::state::{one_rank_load, TestFeed},
};

struct Counting;

thread_local! {
    /// `None` outside measurement. Const initialization and no destructor let the allocator read
    /// this counter without allocating.
    static COUNTED: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Skip counting if the thread local is gone during teardown.
fn count() {
    let _ = COUNTED.try_with(|counted| {
        if let Some(calls) = counted.get() {
            counted.set(Some(calls + 1));
        }
    });
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the layout is the caller's, handed to the system allocator unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during(work: impl FnOnce()) -> usize {
    COUNTED.with(|counted| counted.set(Some(0)));
    work();
    COUNTED.with(|counted| counted.replace(None)).unwrap_or(0)
}

/// This cache-aware default needs text and starts no eviction thread.
#[test]
fn a_request_asks_whether_text_is_wanted_without_allocating() {
    let registry = PolicyRegistry::with_override(
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        },
    );
    for model in 0..64 {
        registry.on_worker_added(&format!("model-{model}"), Some("cache_aware"));
    }
    let plain = HeaderMap::new();
    let mut keyed = HeaderMap::new();
    keyed.insert(
        "x-smg-routing-key",
        "session-A".parse().expect("a header value"),
    );

    assert!(registry.any_policy_needs_request_text(Some(&plain)));
    assert!(!registry.any_policy_needs_request_text(Some(&keyed)));
    assert!(!registry.any_policy_needs_request_text_with_tokens(Some(&plain)));
    assert!(registry.any_policy_needs_request_body(Some(&plain)));
    assert!(!registry.any_policy_needs_request_body(Some(&keyed)));

    let allocations = allocations_during(|| {
        for _ in 0..1_000 {
            black_box(registry.any_policy_needs_request_text(Some(&plain)));
            black_box(registry.any_policy_needs_request_text(Some(&keyed)));
            black_box(registry.any_policy_needs_request_text_with_tokens(Some(&plain)));
            black_box(registry.any_policy_needs_request_text_with_tokens(None));
            black_box(registry.any_policy_needs_request_body(Some(&plain)));
            black_box(registry.any_policy_needs_request_body(Some(&keyed)));
        }
    });
    assert_eq!(
        allocations, 0,
        "the text and body questions allocated {allocations} times over 6,000 requests"
    );
}

/// Only the first dispatch to each worker allocates its tally key. Later lookups borrow it.
#[test]
fn a_least_load_decision_allocates_its_eligible_list_and_nothing_else() {
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://worker-{i}:8000"))
                    .worker_type(WorkerType::Regular)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    let reports = workers
        .iter()
        .enumerate()
        .map(|(i, worker)| {
            for _ in 0..i % 3 {
                worker.increment_load();
            }
            (
                worker.url().to_string(),
                one_rank_load(512 * i as i32, 0.1 * i as f64, 2_000.0 + 100.0 * i as f64),
            )
        })
        .collect();
    feed.publish(&reports);
    let tokens: Vec<u32> = (0..1_024).collect();
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        ..Default::default()
    };
    // Every worker has been dispatched to: the tally knows each key.
    for _ in 0..64 {
        black_box(policy.select_worker(&workers, &info));
    }
    let decisions = 1_000;
    let mut allocations = 0;
    for _ in 0..decisions {
        feed.publish(&reports);
        allocations += allocations_during(|| {
            black_box(policy.select_worker(&workers, &info));
        });
    }
    assert_eq!(
        allocations,
        2 * decisions,
        "least-load decisions allocated {allocations} times over {decisions} decisions; the \
         eligible list (two blocks for eight workers) is the budget"
    );
}

/// Mapping a ring result to a position must allocate nothing. Prefix hash also avoids a key string.
#[test]
fn a_ring_policy_request_pays_the_ring_lookup_and_nothing_besides() {
    force_on_this_thread(Some(true));
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://worker-{i}:8000"))
                    .worker_type(WorkerType::Regular)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    let ring = Arc::new(HashRing::new(workers.iter().map(|worker| worker.url())));
    // A keyed lookup tracks visited workers on the stack.
    let ring_lookup = allocations_during(|| {
        black_box(ring.find_healthy_url("session-0001", |_| true));
    });
    eprintln!("allocation calls per keyed ring lookup: {ring_lookup}");
    assert_eq!(ring_lookup, 0, "allocation calls per keyed ring lookup");

    let consistent = ConsistentHashingPolicy::new();
    let keyed = SelectWorkerInfo {
        routing_key: Some("session-0001"),
        hash_ring: Some(ring.clone()),
        ..Default::default()
    };
    let prefix = PrefixHashPolicy::new(PrefixHashConfig {
        cache_boundaries: vec![64, 256],
        ..Default::default()
    });
    let tokens: Vec<u32> = (0..1_024).collect();
    let prompt = SelectWorkerInfo {
        tokens: Some(&tokens),
        hash_ring: Some(ring.clone()),
        ..Default::default()
    };
    // A first request of each: whatever is set up once is set up now.
    assert!(consistent.select_worker(&workers, &keyed).is_some());
    assert!(prefix.select_worker(&workers, &prompt).is_some());

    let requests = 1_000;
    let mut consistent_allocations = 0;
    let mut prefix_allocations = 0;
    for _ in 0..requests {
        consistent_allocations += allocations_during(|| {
            black_box(consistent.select_worker(&workers, &keyed));
        });
        prefix_allocations += allocations_during(|| {
            black_box(prefix.select_worker(&workers, &prompt));
        });
    }
    // The branch metric's record is on a kept handle: no block of its own.
    let metric_record = 0;
    assert_eq!(
        consistent_allocations,
        (ring_lookup + metric_record) * requests,
        "consistent-hashing requests allocated {consistent_allocations} times over {requests}; \
         the ring's lookup ({ring_lookup}) is the budget: the branch metric's record is on a kept \
         handle"
    );
    assert_eq!(
        prefix_allocations,
        (ring_lookup + 3 + metric_record) * requests,
        "prefix-hash requests allocated {prefix_allocations} times over {requests}; one ring \
         lookup ({ring_lookup}), the eligible list's two blocks and the boundary list are the \
         budget: the branch metric's record is on a kept handle"
    );
    force_on_this_thread(None);
}

/// Policy name, recorder and a branch label for that policy.
type BranchRecord = (&'static str, fn(&'static str), &'static str);

#[test]
fn a_policys_branch_is_counted_without_allocating() {
    force_on_this_thread(Some(true));
    let records: [BranchRecord; 3] = [
        (
            "manual",
            Metrics::record_worker_manual_policy_branch,
            "occupied_hit",
        ),
        (
            "consistent_hashing",
            Metrics::record_worker_consistent_hashing_policy_branch,
            "routing_key_hit",
        ),
        (
            "prefix_hash",
            Metrics::record_worker_prefix_hash_policy_branch,
            "ring_hit",
        ),
    ];
    let allocations: Vec<(&str, usize)> = records
        .iter()
        .map(|&(policy, record, branch)| {
            // The label's first record builds the handle and keeps it.
            record(branch);
            let allocations = allocations_during(|| {
                for _ in 0..1_000 {
                    record(black_box(branch));
                }
            });
            (policy, allocations)
        })
        .collect();
    force_on_this_thread(None);
    assert!(
        allocations.iter().all(|&(_, count)| count == 0),
        "1,000 branch records allocate: {allocations:?}"
    );
}

/// Warm up with all workers eligible. Power-of-two credits the winner using a borrowed key.
#[test]
fn a_power_of_two_random_or_passthrough_pick_allocates_nothing() {
    let policies: [(&str, Box<dyn LoadBalancingPolicy>); 3] = [
        ("power_of_two", Box::new(PowerOfTwoPolicy::new())),
        ("random", Box::new(RandomPolicy::new())),
        ("passthrough", Box::new(PassthroughPolicy::new())),
    ];
    let tokens: Vec<u32> = (0..1_024).collect();
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        ..Default::default()
    };
    let mut over_budget = Vec::new();
    for (name, policy) in &policies {
        let feed = TestFeed::attached_to(|rx| policy.as_ref().set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|i| {
                Arc::new(
                    BasicWorkerBuilder::new(format!("http://worker-{i}:8000"))
                        .worker_type(WorkerType::Regular)
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect();
        let reports = workers
            .iter()
            .enumerate()
            .map(|(i, worker)| {
                for _ in 0..i % 3 {
                    worker.increment_load();
                }
                (
                    worker.url().to_string(),
                    one_rank_load(512 * i as i32, 0.1 * i as f64, 2_000.0 + 100.0 * i as f64),
                )
            })
            .collect();
        feed.publish(&reports);
        for _ in 0..256 {
            black_box(policy.select_worker(&workers, &info));
        }
        let picks = 1_000;
        let mut allocations = 0;
        for _ in 0..picks {
            feed.publish(&reports);
            allocations += allocations_during(|| {
                black_box(policy.select_worker(&workers, &info));
            });
        }
        if allocations != 0 {
            over_budget.push(format!("{name}: {allocations} over {picks} picks"));
        }
    }
    assert!(
        over_budget.is_empty(),
        "picks allocated {over_budget:?}; nothing is the budget"
    );
}

/// Per override hit without retained handles, count the model, role and key in one string plus
/// metric records. The override builds its eligible list only for assignment.
const OVERRIDE_HIT_BUDGET: usize = 5;

const MANUAL_HIT_BUDGET: usize = 3;

/// Both hits borrow the key. Manual pays for its eligible list and branch record without a handle.
#[test]
fn a_keyed_hit_pays_its_key_under_the_override_and_its_eligible_list_in_manual() {
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://worker-{i}:8000"))
                    .worker_type(WorkerType::Regular)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    let model_id = workers[0].model_id().to_string();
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
    let keys: Vec<String> = (0..16).map(|i| format!("conversation-{i:04}")).collect();
    let infos: Vec<SelectWorkerInfo> = keys
        .iter()
        .map(|key| SelectWorkerInfo {
            rid_key: Some(key),
            ..Default::default()
        })
        .collect();
    for info in &infos {
        assert!(registry
            .select_worker_for_model(&policy, &model_id, &workers, info)
            .is_some());
        assert!(manual.select_worker(&workers, info).is_some());
    }

    let hits = 1_000;
    let mut override_allocations = 0;
    let mut manual_allocations = 0;
    for hit in 0..hits {
        let info = &infos[hit % infos.len()];
        override_allocations += allocations_during(|| {
            black_box(registry.select_worker_for_model(&policy, &model_id, &workers, info));
        });
        manual_allocations += allocations_during(|| {
            black_box(manual.select_worker(&workers, info));
        });
    }
    assert!(
        override_allocations == OVERRIDE_HIT_BUDGET * hits
            && manual_allocations == MANUAL_HIT_BUDGET * hits,
        "keyed hits allocated {override_allocations} times under the override and \
         {manual_allocations} times in the manual policy over {hits} hits; the budgets are \
         {OVERRIDE_HIT_BUDGET} and {MANUAL_HIT_BUDGET} per hit"
    );
}
