use kv_index::{compute_content_hash, ContentHash, GroupKind, SequenceHash, StoredBlock};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};
use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus};
use smg_worker::load::state::TestFeed;
use tokio::sync::watch;
use tracing_test::traced_test;

use super::*;
use crate::{
    config::{PolicyConfig, PowerOfTwoLoadMetric},
    policies::{
        test_support::{make_worker, make_workers},
        PolicyRegistry, PowerOfTwoPolicy,
    },
};

#[test]
fn text_is_wanted_only_without_token_ids() {
    let policy = CacheAwarePolicy::new();
    assert!(policy.needs_request_text());
    assert!(!policy.needs_request_text_with_tokens());
}

#[test]
fn prefill_prefix_is_scoped_to_prefill_token_keys() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let tokens = [1, 2, 3, 4, 5, 6, 7];
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        role: WorkerRole::Prefill,
        ..Default::default()
    };
    let marker = [1 << 30, (1 << 30) + 1, (1 << 30) + 2, (1 << 30) + 3];
    let prefix = vec![(2, marker)].into();
    with_prefill_image_prefix(Some(&prefix), || {
        let (key, _) = policy.keyed_tokens(&info, &tokens);
        assert_eq!(&key[..2], &tokens[..2]);
        assert_eq!(&key[2..6], &marker);
        assert_eq!(&key[6..], &tokens[6..]);
        let decode = SelectWorkerInfo {
            role: WorkerRole::Decode,
            ..info.clone()
        };
        let (key, _) = policy.keyed_tokens(&decode, &tokens);
        assert_eq!(key.as_ref(), &tokens);
    });
    assert_eq!(policy.keyed_tokens(&info, &tokens).0.as_ref(), &tokens);
}

fn default_tuning() -> OverlapTuning<'static> {
    OverlapTuning {
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        waiting_prefill_tokens: None,
    }
}

fn overlap_affinity_group(
    workers: &[Arc<dyn Worker>],
    tokens: &[u32],
    healthy_indices: &[usize],
    indexer: &Arc<KvIndex>,
    block_size: usize,
    tuning: &OverlapTuning<'_>,
) -> Vec<usize> {
    let candidates = CacheAwarePolicy::overlap_candidates(
        workers,
        tokens,
        healthy_indices,
        indexer,
        block_size,
        tuning,
    );
    CacheAwarePolicy::affinity_score_group(&candidates, tuning.selection_temperature)
}
use smg_worker::{
    identity::basic::WorkerType,
    runtime::StallReason,
    test_support::{no_health_check, ready_worker},
};

use crate::{
    kv_events::index_backend::WorkerBlocks,
    observability::metrics::CACHE_AWARE_MATCH_RATIO_BUCKETS,
    routers::{
        common::snapshot::test_support::worker_of, grpc::backend_client::BasicWorkerBuilder,
    },
};

#[test]
fn test_cache_aware_with_balanced_load() {
    let config = CacheAwareConfig {
        eviction_interval_secs: 0, // Disable eviction thread
        ..Default::default()
    };
    let policy = CacheAwarePolicy::with_config(config);
    let workers: Vec<Arc<dyn Worker>> = vec![
        Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .worker_type(WorkerType::Regular)
                .api_key("test_api_key")
                .health_config(no_health_check())
                .build(),
        ),
        Arc::new(
            BasicWorkerBuilder::new("http://w2:8000")
                .worker_type(WorkerType::Regular)
                .api_key("test_api_key")
                .health_config(no_health_check())
                .build(),
        ),
    ];

    policy.init_workers(&workers);

    let idx1 = route_text(&policy, &workers, "hello world").unwrap();

    let idx2 = route_text(&policy, &workers, "hello world").unwrap();
    assert_eq!(idx1, idx2);

    let idx3 = route_text(&policy, &workers, "hello").unwrap();
    assert_eq!(idx1, idx3);
}

#[test]
fn a_prompt_no_request_repeats_leaves_the_trees_after_the_ttl() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 1,
        cache_ttl_secs: Some(1),
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    route_text(&policy, &workers, "a private prompt sent once").unwrap();
    // Its size, as a lookup would count as a use.
    let kept = || policy.string_tree("").unwrap().total_char_size();
    assert!(kept() > 0);

    let deadline = Instant::now() + Duration::from_secs(30);
    while kept() > 0 {
        assert!(Instant::now() < deadline, "the prompt is still in the tree");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn overloaded_worker_is_vetoed_by_the_fused_gather() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);

    let info = SelectWorkerInfo {
        request_text: Some("a stable prefix that pins one worker"),
        ..Default::default()
    };
    let owner = policy.select_worker(&workers, &info).unwrap();
    assert_eq!(
        policy.select_worker(&workers, &info),
        Some(owner),
        "cache affinity holds while the worker is eligible"
    );

    workers[owner].set_overloaded(true);
    assert_ne!(
        policy.select_worker(&workers, &info),
        Some(owner),
        "affinity must not outrank the absolute veto"
    );

    for worker in &workers {
        worker.set_overloaded(true);
    }
    assert_eq!(policy.select_worker(&workers, &info), None);

    for worker in &workers {
        worker.set_overloaded(false);
    }
    assert!(policy.select_worker(&workers, &info).is_some());
}

#[test]
fn a_lifted_overload_veto_keeps_the_prefix_owner() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);

    let info = SelectWorkerInfo {
        request_text: Some("a stable prefix that pins one worker"),
        ..Default::default()
    };
    let owner = policy.select_worker(&workers, &info).unwrap();
    for worker in &workers {
        worker.set_overloaded(true);
    }
    assert_eq!(
        policy.select_worker(&workers, &info),
        None,
        "the veto applies"
    );
    let lifted = SelectWorkerInfo {
        overload_lifted: true,
        ..info.clone()
    };
    for _ in 0..4 {
        assert_eq!(
            policy.select_worker(&workers, &lifted),
            Some(owner),
            "with the veto lifted the owner keeps its prefix"
        );
    }
    workers[owner].set_stall(Some(StallReason::Wedged));
    assert_ne!(
        policy.select_worker(&workers, &lifted),
        Some(owner),
        "a stalled owner is not lifted back"
    );
}

#[test]
fn test_cache_aware_with_imbalanced_load() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_threshold: 0.5,
        balance_abs_threshold: 5,
        balance_rel_threshold: 2.0,
        eviction_interval_secs: 0, // Disable eviction thread
        max_tree_size: 10000,
        block_size: 16,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        ..Default::default()
    });

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    for _ in 0..20 {
        workers[0].increment_load();
    }

    policy.init_workers(&workers);

    let info = SelectWorkerInfo {
        request_text: Some("test"),
        ..Default::default()
    };
    for _ in 0..5 {
        let idx = policy.select_worker(&workers, &info).unwrap();
        assert_eq!(idx, 1); // Should always pick worker2
    }
}

#[test]
fn string_tree_totals_sums_tenant_chars() {
    let tree = Tree::new();
    assert_eq!(string_tree_totals(&tree), (0, 0));

    tree.insert_text("", "http://w1:8000");
    assert_eq!(string_tree_totals(&tree), (0, 1));

    // A node counts 1024 beside its chars, for every tenant on it.
    tree.insert_text("hello", "http://w1:8000");
    assert_eq!(string_tree_totals(&tree), (5 + 1024, 1));

    tree.insert_text("hello", "http://w2:8000");
    assert_eq!(string_tree_totals(&tree), (10 + 2 * 1024, 2));

    tree.insert_text("help!", "http://w1:8000");
    assert_eq!(string_tree_totals(&tree), (12 + 5 * 1024, 2));
}

#[test]
fn token_tree_totals_sums_tenant_tokens() {
    let tree = TokenTree::new();
    assert_eq!(token_tree_totals(&tree), (0, 0));

    tree.insert_tokens(&[], "http://w1:8000");
    assert_eq!(token_tree_totals(&tree), (0, 0));

    let page = tree.page_size();
    let page_a: Vec<u32> = (0..page as u32).collect();
    tree.insert_tokens(&page_a, "http://w1:8000");
    assert_eq!(token_tree_totals(&tree), (page, 1));

    tree.insert_tokens(&page_a, "http://w2:8000");
    assert_eq!(token_tree_totals(&tree), (2 * page, 2));

    let page_b: Vec<u32> = (1000..1000 + page as u32).collect();
    tree.insert_tokens(&page_b, "http://w1:8000");
    assert_eq!(token_tree_totals(&tree), (3 * page, 2));
}

fn waiting_load(waiting_uncached: i32) -> WorkerLoadResponse {
    WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            num_waiting_uncached_tokens: waiting_uncached,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn kv_load(token_usage: f64) -> WorkerLoadResponse {
    WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            token_usage,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn expected_wait_load(
    queued_tokens: i32,
    token_usage: f64,
    gen_throughput: f64,
) -> WorkerLoadResponse {
    WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: 1,
            num_waiting_uncached_tokens: queued_tokens,
            token_usage,
            gen_throughput,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn update_expected_wait_loads(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    queued_tokens: &[i32],
) {
    let loads = workers
        .iter()
        .zip(queued_tokens)
        .map(|(worker, &queued)| {
            (
                worker.url().to_string(),
                expected_wait_load(queued, 0.1, 100.0),
            )
        })
        .collect();
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&loads);
}

fn update_expected_wait_loads_counting_held(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    queued_tokens: &[i32],
) {
    let loads = workers
        .iter()
        .zip(queued_tokens)
        .map(|(worker, &queued)| {
            let mut load = expected_wait_load(queued, 0.1, 100.0);
            load.loads[0].num_waiting_reqs = i32::try_from(worker.load()).unwrap_or(i32::MAX);
            (worker.url().to_string(), load)
        })
        .collect();
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&loads);
}

fn route_text(policy: &CacheAwarePolicy, workers: &[Arc<dyn Worker>], text: &str) -> Option<usize> {
    policy.select_worker(
        workers,
        &SelectWorkerInfo {
            request_text: Some(text),
            ..Default::default()
        },
    )
}

fn assert_only_final_worker_credited(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    final_idx: usize,
    expected_tokens: u64,
) {
    for (idx, worker) in workers.iter().enumerate() {
        assert_eq!(
            worker.processed_requests(),
            usize::from(idx == final_idx),
            "worker {idx} processed count must reflect exactly one final dispatch"
        );
        let (_, credited_tokens, credited_requests) =
            policy.load_scorer.load_state_for_test(worker.url());
        assert_eq!(
            (credited_tokens, credited_requests),
            if idx == final_idx {
                (expected_tokens, 1)
            } else {
                (0, 0)
            },
            "worker {idx} LeastLoad credit must reflect exactly one final dispatch"
        );
    }
}

/// Bind the returned sender (`let _tx = ...`) to keep the watch channel open.
fn inject_kv(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    usages: &[f64],
) -> watch::Sender<Arc<LoadSnapshot>> {
    let snapshot = LoadSnapshot::from_loads_for_test(
        workers
            .iter()
            .zip(usages)
            .map(|(w, &u)| (w.url().to_string(), kv_load(u)))
            .collect(),
    );
    let (tx, rx) = watch::channel(snapshot);
    policy.set_load_receiver(Some(rx));
    tx
}

fn kv_only_config(balance_spread: f32, overload_ceiling: f32) -> CacheAwareConfig {
    CacheAwareConfig {
        balance_abs_threshold: usize::MAX,
        eviction_interval_secs: 0,
        balance_token_usage_threshold: balance_spread,
        overload_token_usage_threshold: overload_ceiling,
        ..Default::default()
    }
}

fn all_healthy(workers: &[Arc<dyn Worker>]) -> Vec<usize> {
    (0..workers.len()).collect()
}

fn imbalanced(policy: &CacheAwarePolicy, workers: &[Arc<dyn Worker>]) -> bool {
    let loads = policy.active_load_snapshot();
    policy.is_kv_imbalanced(workers, &all_healthy(workers), loads.as_deref())
}

#[test]
fn is_kv_imbalanced_uniform_high_kv_does_not_fire() {
    let policy = CacheAwarePolicy::with_config(kv_only_config(0.3, 0.95));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let _tx = inject_kv(&policy, &workers, &[0.9, 0.9, 0.9]);
    assert!(
        !imbalanced(&policy, &workers),
        "uniform-high KV (no cooler home) must not abandon cache affinity"
    );
}

#[test]
fn is_kv_imbalanced_one_hot_rest_idle_fires_via_spread() {
    let policy = CacheAwarePolicy::with_config(kv_only_config(0.3, 0.95));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let _tx = inject_kv(&policy, &workers, &[0.9, 0.15, 0.15]);
    assert!(
        imbalanced(&policy, &workers),
        "a hot engine with idle neighbors (large KV spread) must rebalance"
    );
}

#[test]
fn is_kv_imbalanced_overload_ceiling_fires_below_spread() {
    let policy = CacheAwarePolicy::with_config(kv_only_config(0.3, 0.95));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let _tx = inject_kv(&policy, &workers, &[0.97, 0.80]);
    assert!(
        imbalanced(&policy, &workers),
        "a critically-saturated engine must shed even below the spread threshold"
    );
}

#[test]
fn is_kv_imbalanced_ignores_request_count_spread() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_abs_threshold: 5,
        balance_rel_threshold: 2.0,
        eviction_interval_secs: 0,
        balance_token_usage_threshold: 0.3,
        overload_token_usage_threshold: 0.95,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let _tx = inject_kv(&policy, &workers, &[0.3, 0.3]);
    for _ in 0..20 {
        workers[0].increment_load();
    }
    assert!(
        !imbalanced(&policy, &workers),
        "count spread alone must not disable cache affinity fleet-wide"
    );
}

#[test]
fn is_kv_imbalanced_kv_disabled_by_default_ignores_snapshot() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let _tx = inject_kv(&policy, &workers, &[0.95, 0.05]);
    assert!(
        !imbalanced(&policy, &workers),
        "default thresholds (1.0) must ignore KV usage entirely"
    );
}

#[test]
fn cache_aware_always_requests_backend_load_updates() {
    let policy = CacheAwarePolicy::with_config(test_config());
    assert!(policy.needs_backend_loads());
}

#[test]
fn cache_aware_load_update_resets_atomic_inflight_credit() {
    let (policy, workers) = initialised_pair();
    workers[1].increment_load();
    update_expected_wait_loads_counting_held(&policy, &workers, &[0, 500]);

    let route_miss = |text| {
        policy.select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(text),
                ..Default::default()
            },
        )
    };
    assert_eq!(route_miss("alpha miss"), Some(0));
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[0].url()),
        (true, 1024, 1)
    );
    assert_eq!(
        route_miss("zulu miss"),
        Some(1),
        "first dispatch credit must steer the second miss away"
    );
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[1].url()),
        (true, 1024, 1)
    );

    update_expected_wait_loads_counting_held(&policy, &workers, &[0, 500]);
    for worker in &workers {
        assert_eq!(
            policy.load_scorer.load_state_for_test(worker.url()),
            (true, 0, 0),
            "fresh load update must clear exactly the since-poll credit"
        );
    }
    assert_eq!(
        route_miss("omega miss"),
        Some(0),
        "fresh backend load must reset since-poll dispatch credit"
    );
}

#[test]
fn a_miss_avoids_the_worker_whose_report_hides_the_requests_the_router_holds() {
    let (policy, workers) = initialised_pair();
    for _ in 0..6 {
        workers[1].increment_load();
    }
    let mut one_queued = expected_wait_load(10, 0.1, 100.0);
    one_queued.loads[0].num_waiting_reqs = 1;
    let mut idle = expected_wait_load(0, 0.1, 100.0);
    idle.loads[0].num_running_reqs = 0;
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&HashMap::from([
        (workers[0].url().to_string(), one_queued),
        (workers[1].url().to_string(), idle),
    ]));
    for text in ["alpha", "bravo", "charlie", "delta", "echo"] {
        assert_eq!(
            route_text(&policy, &workers, text),
            Some(0),
            "{text}: the miss went to the worker whose report hides its load"
        );
    }
    let (_, credited_tokens, credited_requests) =
        policy.load_scorer.load_state_for_test(workers[0].url());
    assert_eq!((credited_tokens, credited_requests), (5 * 1024, 5));
}

#[test]
fn a_request_the_report_already_counts_is_not_priced_again() {
    let (policy, workers) = initialised_pair();
    for _ in 0..3 {
        workers[0].increment_load();
    }
    let mut running = expected_wait_load(0, 0.1, 100.0);
    running.loads[0].num_running_reqs = 3;
    let mut queued = expected_wait_load(3_100, 0.1, 100.0);
    queued.loads[0].num_running_reqs = 0;
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&HashMap::from([
        (workers[0].url().to_string(), running),
        (workers[1].url().to_string(), queued),
    ]));
    assert_eq!(route_text(&policy, &workers, "alpha"), Some(0));

    let (policy, workers) = initialised_pair();
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&HashMap::from([
        (
            workers[0].url().to_string(),
            expected_wait_load(0, 0.1, 100.0),
        ),
        (
            workers[1].url().to_string(),
            expected_wait_load(3_100, 0.1, 100.0),
        ),
    ]));
    for text in ["bravo", "charlie", "delta"] {
        assert_eq!(route_text(&policy, &workers, text), Some(0));
        workers[0].increment_load();
    }
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[0].url()),
        (true, 3 * 1024, 3)
    );
    assert_eq!(
        route_text(&policy, &workers, "echo"),
        Some(0),
        "requests the credit carries were charged again"
    );
}

#[test]
fn a_report_the_snapshot_dropped_is_no_longer_scored() {
    let (policy, workers) = initialised_pair();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    feed.publish(&HashMap::from([
        (
            workers[0].url().to_string(),
            expected_wait_load(0, 0.1, 100.0),
        ),
        (
            workers[1].url().to_string(),
            expected_wait_load(1_000, 0.1, 100.0),
        ),
    ]));

    for _ in 0..5 {
        workers[0].increment_load();
    }
    feed.publish(&HashMap::from([(
        workers[1].url().to_string(),
        expected_wait_load(1_000, 0.1, 100.0),
    )]));

    let selected = route_text(&policy, &workers, "snapshot-pruning miss");
    assert_eq!(
        selected,
        Some(1),
        "a report the snapshot dropped must not stay scoreable"
    );
    assert_only_final_worker_credited(&policy, &workers, 1, 1024);
}

#[test]
fn the_shared_snapshot_is_the_score_source() {
    let (policy, workers) = initialised_pair();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    feed.publish(&HashMap::from([
        (
            workers[0].url().to_string(),
            expected_wait_load(10_000, 0.1, 100.0),
        ),
        (
            workers[1].url().to_string(),
            expected_wait_load(0, 0.1, 100.0),
        ),
    ]));
    assert_eq!(
        route_text(&policy, &workers, "alpha snapshot miss"),
        Some(1)
    );

    feed.publish(&HashMap::from([
        (
            workers[0].url().to_string(),
            expected_wait_load(0, 0.1, 100.0),
        ),
        (
            workers[1].url().to_string(),
            expected_wait_load(10_000, 0.1, 100.0),
        ),
    ]));
    assert_eq!(route_text(&policy, &workers, "zulu snapshot miss"), Some(0));
}

#[test]
fn cache_aware_reset_discards_the_in_flight_credit() {
    let (policy, workers) = initialised_pair();
    update_expected_wait_loads(&policy, &workers, &[100_000, 0]);

    let first = SelectWorkerInfo {
        request_text: Some("alpha reset miss"),
        ..Default::default()
    };
    assert_eq!(policy.select_worker(&workers, &first), Some(1));
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[1].url()),
        (true, 1024, 1)
    );

    policy.reset();
    for worker in &workers {
        assert_eq!(
            policy.load_scorer.load_state_for_test(worker.url()),
            (true, 0, 0),
            "reset must clear the in-flight credit and leave the feed alone"
        );
    }
    let second = SelectWorkerInfo {
        request_text: Some("zulu reset miss"),
        ..Default::default()
    };
    assert_eq!(policy.select_worker(&workers, &second), Some(1));
}

#[test]
fn cache_aware_worker_removal_prunes_expected_wait_state() {
    let (policy, workers) = initialised_pair();
    for _ in 0..5 {
        workers[1].increment_load();
    }
    // Both reports sampled before the dispatch below, so republishing w2's
    // report releases nothing.
    let sampled_at = Instant::now();
    let mut loads: HashMap<String, WorkerLoadResponse> = workers
        .iter()
        .zip([100_000, 0])
        .map(|(worker, queued)| {
            let mut load = expected_wait_load(queued, 0.1, 100.0);
            load.sampled_at = Some(sampled_at);
            (worker.url().to_string(), load)
        })
        .collect();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    feed.publish(&loads);

    let first = SelectWorkerInfo {
        request_text: Some("alpha removal miss"),
        ..Default::default()
    };
    assert_eq!(policy.select_worker(&workers, &first), Some(1));

    loads.remove(workers[0].url());
    feed.publish(&loads);
    LoadBalancingPolicy::remove_worker(&policy, workers[0].url());
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[0].url()),
        (false, 0, 0),
        "worker removal must prune the in-flight credit"
    );
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[1].url()),
        (true, 1024, 1),
        "worker removal must preserve other workers' state"
    );
    let picked_removed = (0..50).any(|i| {
        let text = format!("{i} removal miss");
        let miss = SelectWorkerInfo {
            request_text: Some(&text),
            ..Default::default()
        };
        policy.select_worker(&workers, &miss) == Some(0)
    });
    assert!(
        picked_removed,
        "removed worker's stale heavy snapshot must not survive cleanup"
    );
}

fn seed_string_tenants(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    text: &str,
    tenant_urls: &[&str],
) -> Arc<Tree> {
    policy.init_workers(workers);
    let model_key = normalize_model_key(workers[0].model_id()).to_string();
    let tree = policy.trees.string_tree(&model_key).unwrap();
    for url in tenant_urls {
        tree.insert_text(text, url);
    }
    tree
}

fn seed_token_tenants(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: &[u32],
    tenant_urls: &[&str],
) -> Arc<TokenTree> {
    policy.init_workers(workers);
    let model_key = normalize_model_key(workers[0].model_id()).to_string();
    let tree = policy.trees.token_tree(&model_key).unwrap();
    for url in tenant_urls {
        tree.insert_tokens(tokens, url);
    }
    tree
}

#[test]
fn string_tree_unique_hit_keeps_affinity_and_credits_expected_wait() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let cached = "alpha unique cached prompt";
    seed_string_tenants(&policy, &workers, cached, &["http://w1:8000"]);
    workers[1].increment_load();
    update_expected_wait_loads(&policy, &workers, &[1_000, 0]);

    let hit = SelectWorkerInfo {
        request_text: Some(cached),
        ..Default::default()
    };
    assert_eq!(policy.select_worker(&workers, &hit), Some(0));
    assert_only_final_worker_credited(&policy, &workers, 0, 1024);
}

#[test]
fn prefill_miss_ignores_generation_rate() {
    for generated in [0.0, 0.5, 10_000.0] {
        let policy = CacheAwarePolicy::with_config(test_config());
        let workers: Vec<Arc<dyn Worker>> = ["http://p1:8000", "http://p2:8000"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Prefill))
            .collect();
        policy.init_workers(&workers);
        let feed = TestFeed::attached_to(|rx| policy.load_scorer.set_load_receiver(rx));
        feed.publish(&HashMap::from([
            (
                workers[0].url().to_string(),
                expected_wait_load(2_000, 0.0, generated),
            ),
            (
                workers[1].url().to_string(),
                expected_wait_load(4_000, 0.0, 2_000.0),
            ),
        ]));
        assert_eq!(route_text(&policy, &workers, "new prefill prompt"), Some(0));
    }
}

#[test]
fn string_tree_miss_uses_expected_wait_and_records_final_worker() {
    let (policy, workers) = initialised_pair();
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0]);
    let text = "novel string-tree miss with no shared prefix";

    let selected = route_text(&policy, &workers, text).unwrap();
    assert_eq!(selected, 1, "expected wait must beat raw request count");
    assert_only_final_worker_credited(&policy, &workers, 1, 1024);

    let model = normalize_model_key(workers[0].model_id());
    let tree = policy.trees.string_tree(model).unwrap();
    let matched = tree.match_prefix_with_counts(text);
    assert!(matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[1].url()));
    assert!(!matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[0].url()));
}

#[test]
fn string_tree_spill_uses_expected_wait_and_records_only_final_worker() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let text = "shared string prefix that must spill";
    let tree = seed_string_tenants(&policy, &workers, text, &["http://w1:8000"]);
    for _ in 0..100 {
        workers[0].increment_load();
    }
    for _ in 0..10 {
        workers[2].increment_load();
    }
    update_expected_wait_loads_counting_held(&policy, &workers, &[20_000, 10_000, 1_000]);

    let selected = route_text(&policy, &workers, text).unwrap();
    assert_only_final_worker_credited(&policy, &workers, 2, 1024);
    assert_eq!(selected, 2, "spill must use expected wait over the fleet");

    let matched = tree.match_prefix_with_counts(text);
    assert!(matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[2].url()));
    assert!(!matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[1].url()));
}

#[test]
fn string_tree_equal_affinity_tie_uses_expected_wait_only_among_holders() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let text = "equal string affinity";
    seed_string_tenants(
        &policy,
        &workers,
        text,
        &["http://w1:8000", "http://w2:8000"],
    );
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0, 0]);

    let selected = route_text(&policy, &workers, text).unwrap();
    assert_eq!(selected, 1);
    assert_only_final_worker_credited(&policy, &workers, 1, 1024);
}

#[test]
fn token_tree_unique_hit_keeps_affinity_and_credits_expected_wait() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let cached: Vec<u32> = (0..8).collect();
    seed_token_tenants(&policy, &workers, &cached, &["http://w1:8000"]);
    workers[1].increment_load();
    update_expected_wait_loads(&policy, &workers, &[1_000, 0]);

    let hit = SelectWorkerInfo {
        tokens: Some(&cached),
        ..Default::default()
    };
    assert_eq!(policy.select_worker(&workers, &hit), Some(0));
    assert_only_final_worker_credited(&policy, &workers, 0, 8);
}

#[test]
fn token_tree_miss_uses_expected_wait_and_records_final_worker() {
    let (policy, workers) = initialised_pair();
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0]);
    let tokens: Vec<u32> = (100..108).collect();

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1, "expected wait must beat raw request count");
    assert_only_final_worker_credited(&policy, &workers, 1, 8);

    let model = normalize_model_key(workers[0].model_id());
    let tree = policy.trees.token_tree(model).unwrap();
    let matched = tree.match_prefix_with_counts(&tokens);
    assert!(matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[1].url()));
    assert!(!matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[0].url()));
}

#[test]
fn token_tree_spill_uses_expected_wait_and_records_only_final_worker() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let tokens: Vec<u32> = (0..8).collect();
    let tree = seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    for _ in 0..100 {
        workers[0].increment_load();
    }
    for _ in 0..10 {
        workers[2].increment_load();
    }
    update_expected_wait_loads_counting_held(&policy, &workers, &[20_000, 10_000, 1_000]);

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 2, "spill must use expected wait over the fleet");
    assert_only_final_worker_credited(&policy, &workers, 2, 8);

    let matched = tree.match_prefix_with_counts(&tokens);
    assert!(matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[2].url()));
    assert!(!matched
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == workers[1].url()));
}

#[test]
fn token_tree_equal_affinity_tie_uses_expected_wait_only_among_holders() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let tokens: Vec<u32> = (0..8).collect();
    seed_token_tenants(
        &policy,
        &workers,
        &tokens,
        &["http://w1:8000", "http://w2:8000"],
    );
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0, 0]);

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1);
    assert_only_final_worker_credited(&policy, &workers, 1, 8);
}

#[test]
fn cache_hit_prefers_least_loaded_matched_tenant() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(
        &policy,
        &workers,
        &tokens,
        &["http://w1:8000", "http://w2:8000"],
    );
    for _ in 0..5 {
        workers[0].increment_load();
    }

    let idx = route_tokens(&policy, &workers, &tokens);
    assert_eq!(idx, 1, "least-loaded matched tenant, not any idle worker");
}

#[test]
fn gated_hot_tenant_spills_to_expected_wait_and_replicates() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    let tree = seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    for _ in 0..100 {
        workers[0].increment_load();
    }

    let idx = route_tokens(&policy, &workers, &tokens);
    assert_eq!(idx, 1, "gated selection must spill to expected wait");

    let result = tree.match_prefix_with_counts(&tokens);
    assert!(
        result
            .matched_tenants
            .iter()
            .any(|tenant| tenant.as_ref() == "http://w2:8000"),
        "spill target must become a tenant of the hot prefix"
    );
}

#[test]
#[traced_test]
fn token_tree_selection_emits_decision_line() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);

    route_tokens(&policy, &workers, &tokens);
    assert!(logs_contain("Cache-aware selection"));
    assert!(logs_contain("tree_match"));

    let novel: Vec<u32> = (1000..1064).collect();
    route_tokens(&policy, &workers, &novel);
    assert!(logs_contain("expected_wait_fallback"));
}

#[test]
fn token_tree_selection_records_branch_and_match_ratio_metrics() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    let novel: Vec<u32> = (1000..1064).collect();
    let decile: Vec<u32> = (0..320).collect();

    let recorder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Full(String::from("smg_cache_aware_match_ratio")),
            CACHE_AWARE_MATCH_RATIO_BUCKETS,
        )
        .unwrap()
        .build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        for request in [&tokens, &novel, &decile] {
            route_tokens(&policy, &workers, request);
        }
    });
    let rendered = handle.render();

    for series in [
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"tree_match\"} 1",
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"expected_wait_fallback\"} 2",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"0\"} 1",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"0.1\"} 2",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"0.9\"} 2",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"1\"} 3",
        "smg_cache_aware_match_ratio_count{selection=\"cache-aware-default\"} 3",
        "smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"miss\"} 1",
    ] {
        assert!(
            rendered.lines().any(|l| l == series),
            "{series} missing; rendered:\n{rendered}"
        );
    }
    let decisions: u64 = rendered
        .lines()
        .filter(|line| line.starts_with("smg_selection_decisions_total{"))
        .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
        .sum();
    assert_eq!(decisions, 3, "{rendered}");
    assert!(
        rendered.lines().any(|l| l.starts_with("smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"deepest_holder\"}")),
        "{rendered}"
    );
}

#[test]
fn count_spread_elsewhere_keeps_cache_affinity() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    for _ in 0..50 {
        workers[1].increment_load();
    }

    let idx = route_tokens(&policy, &workers, &tokens);
    assert_eq!(
        idx, 0,
        "a deep queue on another worker must not break this request's affinity"
    );
}

fn affinity_pick(config: CacheAwareConfig, w1_load: usize, w2_load: usize) -> usize {
    let policy = CacheAwarePolicy::with_config(config);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    for _ in 0..w1_load {
        workers[0].increment_load();
    }
    for _ in 0..w2_load {
        workers[1].increment_load();
    }
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        ..Default::default()
    };
    policy.select_worker(&workers, &info).unwrap()
}

#[test]
fn candidate_gate_requires_both_margins() {
    assert_eq!(affinity_pick(test_config(), 7, 3), 0);
    assert_eq!(affinity_pick(test_config(), 12, 0), 1);
    let rel_only = CacheAwareConfig {
        balance_abs_threshold: 0,
        ..test_config()
    };
    assert_eq!(affinity_pick(rel_only, 7, 3), 1);
}

fn launcher_defaults() -> CacheAwareConfig {
    CacheAwareConfig {
        balance_abs_threshold: 64,
        balance_rel_threshold: 1.5,
        ..test_config()
    }
}

#[test]
fn a_small_pool_spills_a_worker_holding_the_relative_margin_more_than_its_peer() {
    assert_eq!(affinity_pick(launcher_defaults(), 25, 7), 1);
    assert_eq!(affinity_pick(launcher_defaults(), 19, 13), 0);
}

#[test]
fn the_absolute_margin_is_capped_at_the_counts_swing_and_floored_at_four() {
    let policy = CacheAwarePolicy::with_config(launcher_defaults());
    for (avg_load, margin) in [
        (0.0, 4.0),
        (1.0, 4.0),
        (4.0, 4.0),
        (5.0, 5.0),
        (16.0, 8.0),
        (64.0, 16.0),
        (128.0, 23.0),
        (400.0, 40.0),
        (1024.0, 64.0),
        (2000.0, 64.0),
    ] {
        assert_eq!(
            policy.absolute_margin(avg_load, 0.0),
            margin,
            "mean {avg_load}"
        );
    }
    let rel_only = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_abs_threshold: 0,
        ..launcher_defaults()
    });
    assert_eq!(rel_only.absolute_margin(16.0, 0.0), 0.0);
}

#[test]
fn the_gate_opens_at_the_load_the_pools_mean_sets() {
    let policy = CacheAwarePolicy::with_config(launcher_defaults());
    for (workers, in_flight, opens_at) in [
        (2, 4, None),
        (2, 8, None),
        (2, 32, Some(25)),
        (2, 128, Some(97)),
        (8, 4, None),
        (8, 8, Some(6)),
        (8, 32, Some(9)),
        (8, 128, Some(25)),
        (29, 4, None),
        (29, 8, Some(5)),
        (29, 32, Some(6)),
        (29, 128, Some(10)),
    ] {
        let avg_load = f64::from(in_flight) / f64::from(workers);
        let first = (0..=in_flight)
            .find(|&load| policy.over_count_pressure_gate(f64::from(load), avg_load, 0.0));
        assert_eq!(first, opens_at, "{workers} workers, {in_flight} in flight");
    }
    assert!(!policy.over_count_pressure_gate(290.0, 200.0, 0.0));
    assert!(policy.over_count_pressure_gate(301.0, 200.0, 0.0));
}

fn priced_defaults() -> CacheAwareConfig {
    CacheAwareConfig {
        balance_prefix_margin_tokens: 1_024,
        ..launcher_defaults()
    }
}

fn held_prompt_pick(
    config: CacheAwareConfig,
    prompt_tokens: u32,
    w1_load: usize,
    w2_load: usize,
) -> usize {
    held_prompt_pick_as(config, WorkerRole::Single, prompt_tokens, w1_load, w2_load)
}

fn held_prompt_pick_as(
    config: CacheAwareConfig,
    role: WorkerRole,
    prompt_tokens: u32,
    w1_load: usize,
    w2_load: usize,
) -> usize {
    let policy = CacheAwarePolicy::with_config(config);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..prompt_tokens).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    for _ in 0..w1_load {
        workers[0].increment_load();
    }
    for _ in 0..w2_load {
        workers[1].increment_load();
    }
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        role,
        ..Default::default()
    };
    policy.select_worker(&workers, &info).unwrap()
}

#[test]
fn a_deep_prefix_keeps_its_holder_at_a_skew_the_swing_margin_spills() {
    assert_eq!(held_prompt_pick(priced_defaults(), 65_536, 25, 7), 0);
    let unpriced = CacheAwareConfig {
        balance_prefix_margin_tokens: 0,
        ..priced_defaults()
    };
    assert_eq!(held_prompt_pick(unpriced, 65_536, 25, 7), 1);
}

#[test]
fn held_prefixes_are_unpriced_by_default() {
    assert_eq!(CacheAwareConfig::default().balance_prefix_margin_tokens, 0);
    assert_eq!(held_prompt_pick(launcher_defaults(), 65_536, 25, 7), 1);
}

#[test]
fn a_decode_pick_keeps_the_swing_margin_whatever_is_held() {
    assert_eq!(
        held_prompt_pick_as(priced_defaults(), WorkerRole::Decode, 65_536, 25, 7),
        1
    );
    assert_eq!(
        held_prompt_pick_as(priced_defaults(), WorkerRole::Prefill, 65_536, 25, 7),
        0
    );
}

#[test]
fn a_pick_the_price_keeps_counts_as_prefix_margin_held_alone() {
    for (price, held) in [(1_024, true), (0, false)] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let config = CacheAwareConfig {
            balance_prefix_margin_tokens: price,
            ..priced_defaults()
        };
        let pick =
            metrics::with_local_recorder(&recorder, || held_prompt_pick(config, 65_536, 25, 7));
        assert_eq!(pick, if held { 0 } else { 1 }, "price {price}");
        let rendered = handle.render();
        assert_eq!(
            rendered
                .lines()
                .any(|l| l == "smg_cache_aware_prefix_margin_held_total 1"),
            held,
            "price {price}; rendered:\n{rendered}"
        );
        assert!(
            !rendered.contains("prefix_margin_held\""),
            "no branch label; rendered:\n{rendered}"
        );
    }
}

#[test]
fn the_absolute_margin_weighs_the_held_prefix() {
    let policy = CacheAwarePolicy::with_config(priced_defaults());
    for (avg_load, held_tokens, margin) in [
        (16.0, 0.0, 8.0),
        (16.0, 8_192.0, 8.0),
        (16.0, 20_480.0, 20.0),
        (16.0, 100_000.0, 64.0),
        (4.0, 2_048.0, 4.0),
    ] {
        assert_eq!(
            policy.absolute_margin(avg_load, held_tokens),
            margin,
            "mean {avg_load}, held {held_tokens}"
        );
    }
    let unpriced = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_prefix_margin_tokens: 0,
        ..priced_defaults()
    });
    assert_eq!(unpriced.absolute_margin(16.0, 100_000.0), 8.0);
    let rel_only = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_abs_threshold: 0,
        ..priced_defaults()
    });
    for (avg_load, held_tokens) in [(16.0, 0.0), (16.0, 100_000.0), (400.0, 1_000_000.0)] {
        assert_eq!(rel_only.absolute_margin(avg_load, held_tokens), 0.0);
    }
}

#[test]
fn a_deep_prefix_keeps_a_two_worker_pools_gate_shut_up_to_128_in_flight() {
    let policy = CacheAwarePolicy::with_config(priced_defaults());
    for (in_flight, shallow_opens_at) in [(32, Some(25)), (72, Some(55)), (128, Some(97))] {
        let avg_load = f64::from(in_flight) / 2.0;
        let opens_at = |held_tokens: f64| {
            (0..=in_flight).find(|&load| {
                policy.over_count_pressure_gate(f64::from(load), avg_load, held_tokens)
            })
        };
        assert_eq!(opens_at(4_096.0), shallow_opens_at, "{in_flight} in flight");
        assert_eq!(opens_at(100_000.0), None, "{in_flight} in flight");
    }
}

#[test]
fn the_configured_absolute_threshold_caps_the_held_prefix() {
    let tuned = CacheAwareConfig {
        balance_abs_threshold: 16,
        ..priced_defaults()
    };
    assert_eq!(held_prompt_pick(tuned, 65_536, 40, 0), 1);
}

#[test]
fn the_string_tree_prices_a_held_prefix_at_four_characters_a_token() {
    for (chars, expected) in [(262_144usize, 0usize), (32_768, 1)] {
        let policy = CacheAwarePolicy::with_config(priced_defaults());
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let text = "a".repeat(chars);
        seed_string_tenants(&policy, &workers, &text, &["http://w1:8000"]);
        for _ in 0..25 {
            workers[0].increment_load();
        }
        for _ in 0..7 {
            workers[1].increment_load();
        }
        assert_eq!(
            route_text(&policy, &workers, &text),
            Some(expected),
            "{chars} chars"
        );
    }
}

/// The 87,382-char, mixed and marked texts are sized so that counting chars instead of UTF-8
/// bytes, or counting the leading `\u{1}` markers, picks the other worker. The 10,923-char text
/// spills either way.
#[test]
fn the_string_tree_prices_multibyte_utf8_prefixes_in_bytes() {
    let cfg = CacheAwareConfig {
        balance_prefix_margin_tokens: 4_096,
        ..priced_defaults()
    };
    for (cjk_chars, expected) in [(87_382usize, 0usize), (10_923, 1)] {
        let policy = CacheAwarePolicy::with_config(cfg.clone());
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let text = "語".repeat(cjk_chars);
        seed_string_tenants(&policy, &workers, &text, &["http://w1:8000"]);
        for _ in 0..25 {
            workers[0].increment_load();
        }
        for _ in 0..7 {
            workers[1].increment_load();
        }
        assert_eq!(
            route_text(&policy, &workers, &text),
            Some(expected),
            "{cjk_chars} CJK chars"
        );
    }

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_threshold: 0.5,
        ..launcher_defaults()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let prefix = "語".repeat(2_000);
    seed_string_tenants(&policy, &workers, &prefix, &["http://w1:8000"]);
    workers[0].increment_load();
    let mixed = format!("{prefix}{}", "a".repeat(2_500));
    assert_eq!(route_text(&policy, &workers, &mixed), Some(0));

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_threshold: 0.5,
        ..launcher_defaults()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let stripped_prefix = format!("{}語語", "a".repeat(20));
    seed_string_tenants(&policy, &workers, &stripped_prefix, &["http://w1:8000"]);
    workers[0].increment_load();
    let delimited = format!("\u{1}\u{1}\u{1}\u{1}{stripped_prefix}{}", "b".repeat(24));
    assert_eq!(route_text(&policy, &workers, &delimited), Some(0));
}

#[test]
fn an_event_index_holder_of_a_deep_prefix_keeps_it() {
    let tokens: Vec<u32> = (0..65_536).collect();
    let chunks: Vec<&[u32]> = tokens.chunks(4).collect();
    for (price, expected) in [(1_024, 0usize), (0, 1)] {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            balance_prefix_margin_tokens: price,
            ..launcher_defaults()
        });
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        policy.init_workers(&workers);
        let monitor = Arc::new(KvEventMonitor::new());
        monitor.indexers.insert(
            "unknown".to_string(),
            setup_indexer_with_blocks("http://w1:8000", &chunks),
        );
        policy.set_kv_event_monitor(Some(monitor));
        for _ in 0..25 {
            workers[0].increment_load();
        }
        for _ in 0..7 {
            workers[1].increment_load();
        }
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        assert_eq!(
            policy.select_worker(&workers, &info),
            Some(expected),
            "price {price}"
        );
    }
}

#[test]
fn a_hash_index_holder_is_priced_at_its_boundary() {
    for (boundary, expected) in [(65_536usize, 0usize), (4_096, 1)] {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            balance_prefix_margin_tokens: 1_024,
            ..hash_config(&[boundary])
        });
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let model = normalize_model_key(workers[0].model_id());
        let tokens: Vec<u32> = (0..boundary as u32).collect();
        policy.record_placement(
            model,
            None,
            &tokens,
            &[boundary],
            workers[0].url(),
            Instant::now(),
        );
        for _ in 0..25 {
            workers[0].increment_load();
        }
        for _ in 0..7 {
            workers[1].increment_load();
        }
        assert_eq!(
            route_tokens(&policy, &workers, &tokens),
            expected,
            "boundary {boundary}"
        );
    }
}

fn cold_pick_after_cached_hits(balance_uncached_credit: bool) -> usize {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_uncached_credit,
        ..test_config()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let context: Vec<u32> = (0..99_000).collect();
    seed_token_tenants(&policy, &workers, &context, &["http://w1:8000"]);
    update_expected_wait_loads(&policy, &workers, &[0, 0]);
    for turn in 0..5u32 {
        let mut prompt = context.clone();
        prompt.extend(1_000_000 + turn * 1_000..1_000_000 + (turn + 1) * 1_000);
        assert_eq!(
            route_tokens(&policy, &workers, &prompt),
            0,
            "hit {turn} stays with its holder"
        );
    }
    let first_cold: Vec<u32> = (2_000_000..2_020_000).collect();
    assert_eq!(
        route_tokens(&policy, &workers, &first_cold),
        1,
        "the first cold prompt takes the idle worker"
    );
    let second_cold: Vec<u32> = (3_000_000..3_010_000).collect();
    route_tokens(&policy, &workers, &second_cold)
}

fn credit_booked_for_a_hit(
    balance_uncached_credit: bool,
    role: WorkerRole,
    prompt_len: u32,
    held_len: u32,
) -> u64 {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_uncached_credit,
        ..test_config()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let prompt: Vec<u32> = (0..prompt_len).collect();
    seed_token_tenants(
        &policy,
        &workers,
        &prompt[..held_len as usize],
        &["http://w1:8000"],
    );
    let info = SelectWorkerInfo {
        tokens: Some(&prompt),
        role,
        ..Default::default()
    };
    assert_eq!(
        policy.select_worker(&workers, &info),
        Some(0),
        "the holder takes it"
    );
    policy.load_scorer.load_state_for_test("http://w1:8000").1
}

#[test]
fn uncached_credit_never_books_more_than_the_whole_prompt() {
    assert_eq!(
        credit_booked_for_a_hit(true, WorkerRole::Single, 512, 384),
        512
    );
    assert_eq!(
        credit_booked_for_a_hit(false, WorkerRole::Single, 512, 384),
        512
    );
    assert_eq!(
        credit_booked_for_a_hit(true, WorkerRole::Single, 100_000, 99_000),
        1_024
    );
    assert_eq!(
        credit_booked_for_a_hit(true, WorkerRole::Single, 100_000, 90_000),
        10_000
    );
}

#[test]
fn uncached_credit_leaves_a_decode_pick_booked_whole() {
    assert_eq!(
        credit_booked_for_a_hit(true, WorkerRole::Decode, 100_000, 99_000),
        100_000
    );
    assert_eq!(
        credit_booked_for_a_hit(true, WorkerRole::Prefill, 100_000, 99_000),
        1_024
    );
}

#[test]
fn uncached_credit_books_a_hit_at_the_prefill_it_still_needs() {
    assert_eq!(cold_pick_after_cached_hits(false), 1);
    assert_eq!(cold_pick_after_cached_hits(true), 0);
}

#[test]
fn kv_pressure_still_forces_expected_wait_fallback() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 4,
        ..kv_only_config(0.3, 0.95)
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    workers[0].increment_load();
    let _tx = inject_kv(&policy, &workers, &[0.9, 0.1]);

    let idx = route_tokens(&policy, &workers, &tokens);
    assert_eq!(idx, 1, "KV pressure must still override cache affinity");
}

#[test]
fn test_cache_aware_worker_removal() {
    let config = CacheAwareConfig {
        eviction_interval_secs: 0, // Disable eviction thread
        ..Default::default()
    };
    let policy = CacheAwarePolicy::with_config(config);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    policy.init_workers(&workers);

    route_text(&policy, &workers, "test1");
    route_text(&policy, &workers, "test2");

    policy.remove_worker_by_url("http://w1:8000");
    workers[0].set_status(WorkerStatus::NotReady);

    let idx = route_text(&policy, &workers, "test1").unwrap();
    assert_eq!(idx, 1);
}

#[test]
fn test_remove_worker_purges_tree_tenants() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);

    let model_key = normalize_model_key(workers[0].model_id()).to_string();
    let string_tree = policy.trees.string_tree(&model_key).unwrap();
    let token_tree = policy.trees.token_tree(&model_key).unwrap();
    string_tree.insert_text("purge me please", workers[0].url());
    string_tree.insert_text("keep me around", workers[1].url());
    let tokens_a: Vec<u32> = (0..32).collect();
    let tokens_b: Vec<u32> = (1000..1032).collect();
    token_tree.insert_tokens(&tokens_a, workers[0].url());
    token_tree.insert_tokens(&tokens_b, workers[1].url());

    let char_counts = string_tree.get_tenant_char_count();
    let token_counts = token_tree.get_tenant_token_counts();
    for url in ["http://w1:8000", "http://w2:8000"] {
        assert!(char_counts.contains_key(url), "precondition: {url} routed");
        assert!(token_counts.contains_key(url), "precondition: {url} routed");
    }

    policy.remove_worker(workers[0].as_ref());

    let char_counts = string_tree.get_tenant_char_count();
    assert!(!char_counts.contains_key("http://w1:8000"));
    assert!(char_counts.contains_key("http://w2:8000"));
    let token_counts = token_tree.get_tenant_token_counts();
    assert!(!token_counts.contains_key("http://w1:8000"));
    assert!(token_counts.contains_key("http://w2:8000"));

    policy.remove_worker_by_url("http://w2:8000");
    assert!(string_tree.get_tenant_char_count().is_empty());
    assert!(token_tree.get_tenant_token_counts().is_empty());
}

#[test]
fn test_remove_workers_from_model_does_not_mutate_other_models() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_boundaries: vec![16],
        ..Default::default()
    });
    let worker_url = "http://shared-url:8000";
    let tokens: Vec<u32> = (0..32).collect();

    for model_id in ["retired-model", "active-model"] {
        let string_tree = policy.trees.string_tree_or_new(model_id);
        string_tree.insert_text("shared prefix", worker_url);

        let token_tree = policy.trees.token_tree_or_new(model_id);
        token_tree.insert_tokens(&tokens, worker_url);

        policy.record_placement(model_id, None, &tokens, &[16], worker_url, Instant::now());
    }

    policy.remove_workers_from_model("retired-model", &HashSet::from([worker_url.to_string()]));

    let retired_string = policy.trees.string_tree("retired-model").unwrap();
    let retired_token = policy.trees.token_tree("retired-model").unwrap();
    assert!(!retired_string
        .get_tenant_char_count()
        .contains_key(worker_url));
    assert!(!retired_token
        .get_tenant_token_counts()
        .contains_key(worker_url));
    assert!(policy
        .placement_index
        .get("retired-model")
        .is_some_and(|placements| placements.is_empty()));

    let active_string = policy.trees.string_tree("active-model").unwrap();
    let active_token = policy.trees.token_tree("active-model").unwrap();
    assert!(active_string
        .get_tenant_char_count()
        .contains_key(worker_url));
    assert!(active_token
        .get_tenant_token_counts()
        .contains_key(worker_url));
    assert!(policy
        .placement_index
        .get("active-model")
        .is_some_and(|placements| !placements.is_empty()));
}

#[test]
fn clear_worker_cache_purges_trees_and_hash_placements_without_dropping_load_tally() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: 16,
        cache_boundaries: vec![16],
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens_a: Vec<u32> = (0..32).collect();
    let tokens_b: Vec<u32> = (1000..1032).collect();

    policy.select_worker(
        &workers[..1],
        &SelectWorkerInfo {
            tokens: Some(&tokens_a),
            ..Default::default()
        },
    );
    policy.select_worker(
        &workers[..1],
        &SelectWorkerInfo {
            request_text: Some("flushed worker text"),
            ..Default::default()
        },
    );
    policy.select_worker(
        &workers[1..],
        &SelectWorkerInfo {
            tokens: Some(&tokens_b),
            ..Default::default()
        },
    );
    policy.select_worker(
        &workers[1..],
        &SelectWorkerInfo {
            request_text: Some("kept worker text"),
            ..Default::default()
        },
    );
    policy.record_placement(
        model,
        None,
        &tokens_a,
        &[16],
        workers[0].url(),
        Instant::now(),
    );
    policy.record_placement(
        model,
        None,
        &tokens_b,
        &[16],
        workers[1].url(),
        Instant::now(),
    );
    let w1_tally_before = policy.load_scorer.load_state_for_test(workers[0].url());
    assert!(w1_tally_before.2 > 0, "precondition: dispatch credited");

    policy.clear_worker_cache(workers[0].url());

    let string_tree = policy.trees.string_tree(model).unwrap();
    let token_tree = policy.trees.token_tree(model).unwrap();
    assert!(!string_tree
        .get_tenant_char_count()
        .contains_key(workers[0].url()));
    assert!(string_tree
        .get_tenant_char_count()
        .contains_key(workers[1].url()));
    assert!(!token_tree
        .get_tenant_token_counts()
        .contains_key(workers[0].url()));
    assert!(token_tree
        .get_tenant_token_counts()
        .contains_key(workers[1].url()));
    let placements = policy.placement_index.get(model).unwrap();
    assert_eq!(placements.len(), 1);
    assert!(placements.iter().all(|entry| entry
        .value()
        .iter()
        .all(|h| h.worker_url == workers[1].url())));
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[0].url()),
        w1_tally_before,
        "flush must preserve load-scorer tallies for live workers"
    );
}

#[test]
fn clear_worker_cache_drops_optimistic_predictions_without_dropping_bookings_or_load() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: 4,
        selection_accounting_ttl_ms: 60_000,
        balance_abs_threshold: 32,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w2:8000", &[&[90, 91, 92, 93]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));
    let accounting = policy.accounting.as_ref().expect("accounting enabled");

    let tokens_w1 = [1, 2, 3, 4, 5, 6, 7, 8];
    let tokens_w2 = [11, 12, 13, 14, 15, 16, 17, 18];
    assert_eq!(route_tokens(&policy, &workers[..1], &tokens_w1), 0);
    assert_eq!(route_tokens(&policy, &workers[1..], &tokens_w2), 0);

    let hashes_w1: Vec<u64> = request_prefix_hashes(&compute_request_content_hashes(&tokens_w1, 4))
        .into_iter()
        .map(|hash| hash.0)
        .collect();
    let hashes_w2: Vec<u64> = request_prefix_hashes(&compute_request_content_hashes(&tokens_w2, 4))
        .into_iter()
        .map(|hash| hash.0)
        .collect();

    workers[0].increment_load();
    workers[0].increment_load();
    assert_eq!(
        route_tokens(&policy, &workers, &tokens_w1),
        0,
        "precondition: unexpired prediction steers to loaded w1"
    );
    let w1_booked_before = accounting.pending_prefill_tokens(workers[0].url());
    let w1_tally_before = policy.load_scorer.load_state_for_test(workers[0].url());
    assert!(w1_booked_before > 0, "precondition: prefill booked");
    assert!(w1_tally_before.2 > 0, "precondition: dispatch credited");

    policy.clear_worker_cache(workers[0].url());

    assert!(
        accounting.predicted_overlaps(&hashes_w1).is_empty(),
        "flushed worker's optimistic predictions must be cleared"
    );
    assert_eq!(
        accounting.pending_prefill_tokens(workers[0].url()),
        w1_booked_before,
        "flush must preserve in-flight prefill bookings"
    );
    assert_eq!(
        policy.load_scorer.load_state_for_test(workers[0].url()),
        w1_tally_before,
        "flush must preserve load-scorer tallies"
    );
    let kept = accounting.predicted_overlaps(&hashes_w2);
    assert_eq!(kept.len(), 1);
    assert_eq!(&*kept[0].0, workers[1].url());
    assert_eq!(
        route_tokens(&policy, &workers, &tokens_w1),
        1,
        "post-flush request must not prefer loaded w1 via stale prediction"
    );
}

#[test]
fn test_apply_known_remote_insert_round_trip() {
    let config = CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    };
    let policy = CacheAwarePolicy::with_config(config);

    let text = "remote_text";
    // One page of tokens: a shorter sequence is never inserted, so no node could carry its hash.
    let tokens: Vec<u32> = (1..=16).collect();
    let string_page = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: "model1".to_string(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![RepairEntry::String {
            path: text.to_string(),
            tenants: vec![(Arc::from("http://w1"), 1)],
        }],
        next_cursor: None,
        is_last: true,
        idle_secs: Vec::new(),
    };
    assert_eq!(policy.apply_repair_page(&string_page), 1);

    let token_page = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: "model1".to_string(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens.clone(),
            tenants: vec![(Arc::from("http://w1"), 1)],
        }],
        next_cursor: None,
        is_last: true,
        idle_secs: Vec::new(),
    };
    assert_eq!(policy.apply_repair_page(&token_page), 1);

    let text_hash = kv_index::hash_node_path(text);
    let token_hash = kv_index::hash_token_path(&tokens);

    assert!(policy.apply_known_remote_insert("model1", TreeKind::String, text_hash, "http://w2",));
    assert!(policy.apply_known_remote_insert("model1", TreeKind::Token, token_hash, "http://w2",));

    assert!(!policy.apply_known_remote_insert("model1", TreeKind::Token, text_hash, "http://w2",));

    assert!(!policy.apply_known_remote_insert(
        "model1",
        TreeKind::String,
        0xDEAD_BEEF,
        "http://w2",
    ));
    assert!(!policy.apply_known_remote_insert(
        "unknown_model",
        TreeKind::String,
        text_hash,
        "http://w2",
    ));
}

#[test]
fn a_repaired_path_resolves_until_the_tree_evicts_it() {
    let config = CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    };
    let policy = CacheAwarePolicy::with_config(config);
    let text = "repaired text";
    let tokens = vec![1u32; 16];

    let string_page = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: "model1".to_string(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![RepairEntry::String {
            path: text.to_string(),
            tenants: vec![(Arc::from("http://w1"), 1)],
        }],
        next_cursor: None,
        is_last: true,
        idle_secs: Vec::new(),
    };
    assert_eq!(policy.apply_repair_page(&string_page), 1);
    assert!(policy.apply_known_remote_insert(
        "model1",
        TreeKind::String,
        kv_index::hash_node_path(text),
        "http://w2",
    ));

    let token_page = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: "model1".to_string(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![RepairEntry::Token {
            tokens: tokens.clone(),
            tenants: vec![(Arc::from("http://w1"), 1)],
        }],
        next_cursor: None,
        is_last: true,
        idle_secs: Vec::new(),
    };
    assert_eq!(policy.apply_repair_page(&token_page), 1);
    assert!(policy.apply_known_remote_insert(
        "model1",
        TreeKind::Token,
        kv_index::hash_token_path(&tokens),
        "http://w2",
    ));

    let string_tree = policy.trees.string_tree("model1").unwrap();
    let token_tree = policy.trees.token_tree("model1").unwrap();
    assert_eq!(
        (string_tree.hashed_paths(), token_tree.hashed_paths()),
        (1, 1)
    );
    policy.evict_cache(tokens.len() - 1);
    assert_eq!(token_tree.hashed_paths(), 0);
    assert!(!policy.apply_known_remote_insert(
        "model1",
        TreeKind::Token,
        kv_index::hash_token_path(&tokens),
        "http://w3",
    ));
    assert_eq!(string_tree.hashed_paths(), 0);
    assert!(!policy.apply_known_remote_insert(
        "model1",
        TreeKind::String,
        kv_index::hash_node_path(text),
        "http://w3",
    ));
}

#[test]
fn test_apply_known_remote_insert_from_request_hot_path() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    policy.set_mesh_attached_for_test(true);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);

    let text = "the quick brown fox jumps over the lazy dog";
    route_text(&policy, &workers, text).unwrap();
    let text_hash = kv_index::hash_node_path(text);

    let tokens: Vec<u32> = (0..32).collect();
    route_tokens(&policy, &workers, &tokens);
    let token_hash = kv_index::hash_token_path(&tokens);

    assert!(policy.apply_known_remote_insert("", TreeKind::String, text_hash, "http://remote",));
    assert!(policy.apply_known_remote_insert("", TreeKind::Token, token_hash, "http://remote",));
}

#[test]
fn a_peer_delta_attaches_the_worker_along_the_whole_request() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    policy.set_mesh_attached_for_test(true);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let first = format!("turn 0: {}", "x".repeat(1_000));
    let second = format!("{first} turn 1: {}", "y".repeat(1_000));
    route_text(&policy, &workers, &first).unwrap();
    route_text(&policy, &workers, &second).unwrap();

    assert!(policy.apply_known_remote_insert(
        model,
        TreeKind::String,
        kv_index::hash_node_path(&second),
        "http://remote",
    ));
    let tree = policy.trees.string_tree(model).unwrap();
    assert_eq!(
        tree.tenant_char_size(&Arc::<str>::from("http://remote")),
        second.chars().count() + 2 * 1024
    );
}

#[test]
fn a_peer_delta_for_a_recent_request_resolves_after_eviction() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    policy.set_mesh_attached_for_test(true);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let converse = |name: &str| {
        let mut conversation = String::new();
        for turn in 0..3 {
            conversation.push_str(&format!("{name} turn {turn}: {} ", "x".repeat(1_000)));
            route_text(&policy, &workers, &conversation).unwrap();
        }
        kv_index::hash_node_path(&conversation)
    };

    let older = converse("first");
    let tree = policy.trees.string_tree(model).unwrap();
    let one_conversation = tree.total_char_size();
    let newer = converse("second");
    policy.evict_cache(one_conversation * 3 / 2);

    assert!(policy.apply_known_remote_insert(model, TreeKind::String, newer, "http://remote"));
    assert!(!policy.apply_known_remote_insert(model, TreeKind::String, older, "http://remote"));
}

#[test]
fn every_turn_of_a_conversation_resolves_while_the_tree_keeps_it() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    policy.set_mesh_attached_for_test(true);
    let workers = make_workers(&["http://w1:8000"]);
    policy.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let (mut text, mut tokens) = (String::new(), Vec::new());
    let mut turns: Vec<(u64, u64)> = Vec::new();
    for turn in 0..5 {
        text.push_str(&format!("turn {turn}: {} ", "x".repeat(1_000)));
        tokens.extend((0..64).map(|i| turn * 1_000 + i));
        route_text(&policy, &workers, &text).unwrap();
        route_tokens(&policy, &workers, &tokens);
        turns.push((
            kv_index::hash_node_path(&text),
            kv_index::hash_token_path(&tokens),
        ));
    }
    let string_tree = policy.trees.string_tree(model).unwrap();
    let token_tree = policy.trees.token_tree(model).unwrap();
    assert_eq!(
        (string_tree.hashed_paths(), token_tree.hashed_paths()),
        (5, 5)
    );

    string_tree.evict_tenant_by_size(string_tree.total_char_size() - 1);
    token_tree.evict_tenant_by_size(token_tree.total_token_size() - 1);
    assert_eq!(
        (string_tree.hashed_paths(), token_tree.hashed_paths()),
        (4, 4)
    );
    for (turn, (text_hash, token_hash)) in turns.iter().enumerate() {
        let kept = turn < 4;
        assert_eq!(
            policy.apply_known_remote_insert(model, TreeKind::String, *text_hash, "http://remote"),
            kept,
            "string turn {turn}"
        );
        assert_eq!(
            policy.apply_known_remote_insert(model, TreeKind::Token, *token_hash, "http://remote"),
            kept,
            "token turn {turn}"
        );
    }
}

#[test]
fn nothing_is_hashed_without_the_mesh() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let text = "the quick brown fox jumps over the lazy dog";
    let tokens: Vec<u32> = (0..32).collect();
    route_text(&policy, &workers, text).unwrap();
    route_tokens(&policy, &workers, &tokens);
    assert_eq!(policy.trees.string_tree(model).unwrap().hashed_paths(), 0);
    assert_eq!(policy.trees.token_tree(model).unwrap().hashed_paths(), 0);
    assert!(!policy.apply_known_remote_insert(
        model,
        TreeKind::String,
        kv_index::hash_node_path(text),
        "http://remote",
    ));
    assert!(!policy.apply_known_remote_insert(
        model,
        TreeKind::Token,
        kv_index::hash_token_path(&tokens),
        "http://remote",
    ));
}

#[test]
fn a_token_prompt_under_one_page_is_not_hashed() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: 16,
        ..Default::default()
    });
    policy.set_mesh_attached_for_test(true);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let short: Vec<u32> = (0..15).collect();
    route_tokens(&policy, &workers, &short);
    assert_eq!(policy.trees.token_tree(model).unwrap().hashed_paths(), 0);
    let page: Vec<u32> = (0..16).collect();
    route_tokens(&policy, &workers, &page);
    assert_eq!(policy.trees.token_tree(model).unwrap().hashed_paths(), 1);
}

#[test]
fn a_routed_tailed_prompt_and_a_repair_page_name_the_node_by_its_aligned_hash() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: 16,
        ..Default::default()
    });
    policy.set_mesh_attached_for_test(true);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let tailed: Vec<u32> = (0..17).collect();
    route_tokens(&policy, &workers, &tailed);
    assert_eq!(policy.trees.token_tree(model).unwrap().hashed_paths(), 1);

    let aligned: Vec<u32> = (0..16).collect();
    let never_routed: Vec<u32> = (100..116).collect();
    let page = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: model.to_string(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries: vec![
            RepairEntry::Token {
                tokens: aligned.clone(),
                tenants: vec![(Arc::from("http://peer-w"), 1)],
            },
            RepairEntry::Token {
                tokens: never_routed.clone(),
                tenants: vec![(Arc::from("http://peer-w"), 1)],
            },
        ],
        next_cursor: None,
        is_last: true,
        idle_secs: Vec::new(),
    };
    assert_eq!(policy.apply_repair_page(&page), 2);

    let resolves = |tokens: &[u32]| {
        policy.apply_known_remote_insert(
            model,
            TreeKind::Token,
            kv_index::hash_token_path(tokens),
            "http://peer-x",
        )
    };
    assert!(
        !resolves(&tailed),
        "no peer publishes the hash of an unaligned sequence"
    );
    assert!(
        resolves(&aligned),
        "the routed prompt and the repair name the node by its aligned hash"
    );
    assert!(
        resolves(&never_routed),
        "a repaired path the gateway never routed answers to its hash"
    );
    assert_eq!(policy.trees.token_tree(model).unwrap().hashed_paths(), 2);
}

#[test]
fn a_repaired_prompt_counts_as_last_used_when_the_peer_last_used_it() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: 16,
        ..Default::default()
    });
    let tenants = || vec![(Arc::from("http://w1"), 1), (Arc::from("http://w2"), 1)];
    let prompt = |base: u32| (base..base + 16).collect::<Vec<u32>>();
    let page = |tree_kind, entries| TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: "m".to_string(),
        tree_kind,
        page_index: 0,
        entries,
        next_cursor: None,
        is_last: true,
        idle_secs: vec![vec![3_600, 60]],
    };
    let text = |path: &str| RepairEntry::String {
        path: path.to_string(),
        tenants: tenants(),
    };
    let token = |base| RepairEntry::Token {
        tokens: prompt(base),
        tenants: tenants(),
    };
    // The page of an older gateway tells no age, and so does a second entry it does not cover.
    policy.apply_repair_page(&page(TreeKind::String, vec![text("aged"), text("no age")]));
    policy.apply_repair_page(&page(TreeKind::Token, vec![token(0), token(100)]));

    let held = |kind| -> Vec<usize> {
        let entries = policy.open_repair_stream("m", kind).unwrap();
        entries
            .filter_map(|(entry, idle)| {
                let (path, aged, tenants) = match entry {
                    RepairEntry::String { path, tenants } => (path.len(), path == "aged", tenants),
                    RepairEntry::Token { tokens, tenants } => {
                        (tokens.len(), tokens.first() == Some(&0), tenants)
                    }
                };
                assert_eq!(idle.len(), tenants.len());
                if path == 0 {
                    return None;
                }
                for ((worker, _), idle) in tenants.iter().zip(idle) {
                    let peer = match (aged, worker.ends_with("w1")) {
                        (false, _) => 0,
                        (true, true) => 3_600,
                        (true, false) => 60,
                    };
                    assert!((peer..peer + 30).contains(&idle), "{worker}: {idle} s");
                }
                Some(tenants.len())
            })
            .collect()
    };
    assert_eq!(
        (held(TreeKind::String), held(TreeKind::Token)),
        (vec![2, 2], vec![2, 2])
    );

    let now = Instant::now() + Duration::from_secs(3_605);
    policy.trees.evict_idle(Duration::from_secs(7_200), now);
    assert_eq!(
        (held(TreeKind::String), held(TreeKind::Token)),
        (vec![1, 2], vec![1, 2])
    );
}

#[test]
fn without_a_ttl_a_repaired_prompt_is_evicted_by_its_last_use_and_relayed_no_younger() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_ttl_secs: Some(u64::from(u32::MAX)),
        ..Default::default()
    });
    let tree = policy.trees.string_tree_or_new("m");
    tree.insert_text("local", "http://w1");
    let one_prompt = tree.total_char_size();
    let repair = |tree_kind, entry, idle| {
        policy.apply_repair_page(&TreeRepairPage {
            session_id: uuid::Uuid::now_v7(),
            model_id: "m".to_string(),
            tree_kind,
            page_index: 0,
            entries: vec![entry],
            next_cursor: None,
            is_last: true,
            idle_secs: vec![vec![idle]],
        })
    };
    let tenants = || vec![(Arc::from("http://w1"), 1)];
    let text = |path: &str| RepairEntry::String {
        path: path.to_string(),
        tenants: tenants(),
    };

    // A peer reports 1 s or more, so this gateway has to be up for that long.
    std::thread::sleep(Duration::from_millis(1_100));
    repair(TreeKind::String, text("fresh"), 1);
    policy.trees.evict_string_trees(one_prompt, |_, _| {});
    let left: Vec<String> = tree.iter_entries().map(|(path, _)| path).collect();
    assert!(left.contains(&"fresh".to_string()), "{left:?}");
    assert!(!left.contains(&"local".to_string()), "{left:?}");

    let tokens = RepairEntry::Token {
        tokens: (0..16).collect(),
        tenants: tenants(),
    };
    repair(TreeKind::String, text("older"), 540);
    repair(TreeKind::Token, tokens, 540);
    for kind in [TreeKind::String, TreeKind::Token] {
        let relayed = policy.open_repair_stream("m", kind).unwrap();
        let ages: Vec<u32> = relayed
            .filter(|(entry, _)| match entry {
                RepairEntry::String { path, .. } => path == "older",
                RepairEntry::Token { tokens, .. } => !tokens.is_empty(),
            })
            .flat_map(|(_, idle)| idle)
            .collect();
        assert!(matches!(ages[..], [540..=570]), "{kind:?}: {ages:?}");
    }
}

#[test]
fn peers_resolve_every_tail_of_a_shared_prefix() {
    let new_policy = || {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            block_size: 16,
            ..Default::default()
        });
        policy.set_mesh_attached_for_test(true);
        policy
    };
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let (a, b) = (new_policy(), new_policy());
    a.init_workers(&workers);
    b.init_workers(&workers);
    let model = normalize_model_key(workers[0].model_id());
    let prefix: Vec<u32> = (0..48).collect();
    let prompts: Vec<Vec<u32>> = (0..6u32)
        .map(|turn| {
            let mut prompt = prefix.clone();
            prompt.extend((0..=turn).map(|i| 1_000 + turn * 10 + i));
            prompt
        })
        .collect();
    let published = |prompt: &[u32]| kv_index::hash_token_path(&prompt[..prompt.len() / 16 * 16]);

    for prompt in &prompts {
        route_tokens(&a, &workers, prompt);
    }
    assert_eq!(a.trees.token_tree(model).unwrap().hashed_paths(), 1);
    route_tokens(&b, &workers, &prompts[0]);
    let resolved = prompts
        .iter()
        .filter(|prompt| {
            b.apply_known_remote_insert(model, TreeKind::Token, published(prompt), "http://w1:8000")
        })
        .count();
    assert_eq!(
        resolved,
        prompts.len(),
        "every tail's delta resolves on the peer"
    );

    let (entries, idle_secs) = a
        .open_repair_stream(model, TreeKind::Token)
        .expect("a has a token tree")
        .unzip();
    let page = TreeRepairPage {
        session_id: uuid::Uuid::now_v7(),
        model_id: model.to_string(),
        tree_kind: TreeKind::Token,
        page_index: 0,
        entries,
        next_cursor: None,
        is_last: true,
        idle_secs,
    };
    assert_eq!(page.entries.len(), 2);
    assert_eq!(b.apply_repair_page(&page), 2);
    let resolved_after = prompts
        .iter()
        .filter(|prompt| {
            b.apply_known_remote_insert(model, TreeKind::Token, published(prompt), "http://w2:8000")
        })
        .count();
    assert_eq!(resolved_after, prompts.len());
    assert_eq!(b.trees.token_tree(model).unwrap().hashed_paths(), 1);
}

#[test]
fn test_cache_aware_without_mesh() {
    let config = CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    };
    let policy = CacheAwarePolicy::with_config(config);

    let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
        BasicWorkerBuilder::new("http://w1:8000")
            .worker_type(WorkerType::Regular)
            .api_key("test_api_key")
            .health_config(no_health_check())
            .build(),
    )];

    policy.init_workers(&workers);

    let idx = route_text(&policy, &workers, "test request").unwrap();
    assert_eq!(idx, 0);
}

fn setup_indexer_with_blocks(worker_url: &str, token_chunks: &[&[u32]]) -> Arc<KvIndex> {
    let indexer = Arc::new(KvIndex::chain());
    let worker_id = indexer.intern_worker(worker_url).unwrap();
    let mut wb = WorkerBlocks::default();
    let blocks: Vec<StoredBlock> = token_chunks
        .iter()
        .enumerate()
        .map(|(i, tokens)| StoredBlock {
            seq_hash: SequenceHash(i as u64 + 1),
            content_hash: compute_content_hash(tokens),
        })
        .collect();
    indexer
        .apply_stored(worker_id, &blocks, None, &mut wb)
        .unwrap();
    indexer
}

fn test_config() -> CacheAwareConfig {
    CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: 4, // small block size for easy test setup
        ..Default::default()
    }
}

#[test]
fn test_overlap_affinity_group_selects_best_match() {
    let (_policy, workers) = initialised_pair();

    let indexer = setup_indexer_with_blocks(
        "http://w1:8000",
        &[
            &[1, 2, 3, 4],
            &[5, 6, 7, 8],
            &[9, 10, 11, 12],
            &[13, 14, 15, 16],
        ],
    );

    let result = overlap_affinity_group(
        &workers,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        &[0, 1],
        &indexer,
        4,
        &default_tuning(),
    );
    assert_eq!(result, vec![0]); // w1
}

#[test]
fn test_equal_overlap_forms_one_affinity_group() {
    let (workers, indexer) = equal_overlap_fixture();
    assert_eq!(
        overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 1],
            &indexer,
            4,
            &default_tuning(),
        ),
        vec![0, 1]
    );
}

fn hybrid_worker(
    indexer: &KvIndex,
    url: &str,
    tokens: &[u32],
    seq_base: u64,
    window: u32,
    retained: &[usize],
    state: &[usize],
) -> u32 {
    let worker = indexer.intern_worker(url).unwrap();
    store_blocks(indexer, worker, tokens, 4, seq_base);
    let named: Vec<(SequenceHash, ContentHash)> = tokens
        .chunks(4)
        .enumerate()
        .map(|(i, chunk)| {
            (
                SequenceHash(seq_base + i as u64),
                compute_content_hash(chunk),
            )
        })
        .collect();
    let view = indexer.groups().get_or_create(worker);
    view.main_stored(None, &named);
    view.learn(1, Some(GroupKind::SlidingWindow { window }), 4);
    let hashes: Vec<SequenceHash> = retained
        .iter()
        .map(|&at| SequenceHash(seq_base + at as u64))
        .collect();
    view.group_stored(1, &hashes);
    if !state.is_empty() {
        view.learn(2, Some(GroupKind::State), 4);
        let hashes: Vec<SequenceHash> = state
            .iter()
            .map(|&at| SequenceHash(seq_base + at as u64))
            .collect();
        view.group_stored(2, &hashes);
    }
    worker
}

#[test]
fn hybrid_holders_are_ranked_at_what_their_groups_can_serve() {
    let tokens: Vec<u32> = (1..=40).collect();
    type Cell<'a> = (
        &'a [usize],
        &'a [usize],
        &'a [usize],
        &'a [usize],
        &'a [usize],
        &'a str,
    );
    let cells: [Cell; 6] = [
        (
            &[6, 7, 8, 9],
            &[9],
            &[4, 5, 6, 7],
            &[7],
            &[0],
            "w1 serves all ten, w2 eight",
        ),
        (
            &[6, 7, 8],
            &[9],
            &[4, 5, 6, 7],
            &[7],
            &[1],
            "w1's tail is short: nothing; w2 eight",
        ),
        (
            &[0, 1],
            &[1],
            &[0, 1, 2],
            &[2],
            &[1],
            "leading runs of two and three",
        ),
        (
            &[6, 7, 8, 9],
            &[9],
            &[6, 7, 8, 9],
            &[9],
            &[0, 1],
            "equal: one affinity group",
        ),
        (
            &[6, 7, 8, 9],
            &[5],
            &[2, 3, 4, 5],
            &[5],
            &[1],
            "w1's state at 5 strands its tail; w2 six",
        ),
        (
            &[],
            &[],
            &[],
            &[],
            &[0, 1],
            "nothing placed: the rule cannot read the groups, both hold the index's ten",
        ),
    ];
    for (w1_window, w1_state, w2_window, w2_state, want, note) in cells {
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        let indexer = Arc::new(KvIndex::chain());
        hybrid_worker(
            &indexer,
            "http://w1:8000",
            &tokens,
            100,
            16,
            w1_window,
            w1_state,
        );
        hybrid_worker(
            &indexer,
            "http://w2:8000",
            &tokens,
            200,
            16,
            w2_window,
            w2_state,
        );
        let group =
            overlap_affinity_group(&workers, &tokens, &[0, 1], &indexer, 4, &default_tuning());
        assert_eq!(group, want, "{note}");
    }
}

#[test]
fn a_plain_worker_keeps_the_index_overlap_beside_a_hybrid_one() {
    let tokens: Vec<u32> = (1..=40).collect();
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let indexer = Arc::new(KvIndex::chain());
    hybrid_worker(
        &indexer,
        "http://w1:8000",
        &tokens,
        100,
        16,
        &[4, 5, 6, 7],
        &[],
    );
    let plain = indexer.intern_worker("http://w2:8000").unwrap();
    store_blocks(&indexer, plain, &tokens[..32], 4, 200);
    let group = overlap_affinity_group(&workers, &tokens, &[0, 1], &indexer, 4, &default_tuning());
    assert_eq!(group, vec![0, 1], "eight blocks each");
    store_blocks(&indexer, plain, &tokens, 4, 200);
    let group = overlap_affinity_group(&workers, &tokens, &[0, 1], &indexer, 4, &default_tuning());
    assert_eq!(
        group,
        vec![1],
        "the plain worker's ten beat the capped eight"
    );
}

fn equal_overlap_fixture() -> (Vec<Arc<dyn Worker>>, Arc<KvIndex>) {
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let chunks: [&[u32]; 2] = [&[1, 2, 3, 4], &[5, 6, 7, 8]];
    let indexer = setup_indexer_with_blocks("http://w1:8000", &chunks);
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerBlocks::default();
    let blocks: Vec<StoredBlock> = chunks
        .iter()
        .enumerate()
        .map(|(i, tokens)| StoredBlock {
            seq_hash: SequenceHash(100 + i as u64),
            content_hash: compute_content_hash(tokens),
        })
        .collect();
    indexer.apply_stored(w2, &blocks, None, &mut wb2).unwrap();
    (workers, indexer)
}

#[test]
fn test_overlap_decay_prefers_less_backlogged_worker() {
    let (workers, indexer) = equal_overlap_fixture();
    let waiting = LoadSnapshot::from_loads_for_test(vec![
        ("http://w1:8000".to_string(), waiting_load(0)),
        ("http://w2:8000".to_string(), waiting_load(8)),
    ]);
    let tuning = OverlapTuning {
        overlap_decay: 4.0,
        selection_temperature: 0.0,
        waiting_prefill_tokens: Some(&waiting),
    };
    assert_eq!(
        overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 1],
            &indexer,
            4,
            &tuning,
        ),
        vec![0],
        "backlogged worker must lose its affinity edge"
    );
}

#[test]
fn test_overlap_decay_missing_load_data_never_decays() {
    let (workers, indexer) = equal_overlap_fixture();
    let waiting =
        LoadSnapshot::from_loads_for_test(vec![("http://w1:8000".to_string(), waiting_load(0))]);
    let tuning = OverlapTuning {
        overlap_decay: 4.0,
        selection_temperature: 0.0,
        waiting_prefill_tokens: Some(&waiting),
    };
    assert_eq!(
        overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 1],
            &indexer,
            4,
            &tuning,
        ),
        vec![0, 1],
        "workers without load data must not be decayed"
    );
}

fn unequal_overlap_fixture() -> (Vec<Arc<dyn Worker>>, Arc<KvIndex>) {
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
    let w2 = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb2 = WorkerBlocks::default();
    let blocks = vec![StoredBlock {
        seq_hash: SequenceHash(100),
        content_hash: compute_content_hash(&[1, 2, 3, 4]),
    }];
    indexer.apply_stored(w2, &blocks, None, &mut wb2).unwrap();
    (workers, indexer)
}

#[test]
fn test_selection_temperature_spreads_but_favors_better_score() {
    let (workers, indexer) = unequal_overlap_fixture();
    for _ in 0..50 {
        let group = overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 1],
            &indexer,
            4,
            &default_tuning(),
        );
        assert_eq!(group, vec![0], "temperature 0 must be exact argmax");
    }

    let tuning = OverlapTuning {
        overlap_decay: 0.0,
        selection_temperature: 1.0,
        waiting_prefill_tokens: None,
    };
    let mut counts = [0usize; 2];
    for _ in 0..300 {
        let group = overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 1],
            &indexer,
            4,
            &tuning,
        );
        assert_eq!(group.len(), 1, "unequal scores select one score band");
        counts[group[0]] += 1;
    }
    assert!(
        counts[1] > 0,
        "temperature must spread picks to the weaker scorer"
    );
    assert!(
        counts[0] > counts[1],
        "better score must keep the majority: {counts:?}"
    );
}

#[test]
fn test_selection_temperature_preserves_equal_score_group() {
    let (workers, indexer) = equal_overlap_fixture();
    let tuning = OverlapTuning {
        overlap_decay: 0.0,
        selection_temperature: 0.5,
        waiting_prefill_tokens: None,
    };
    assert_eq!(
        overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0, 1],
            &indexer,
            4,
            &tuning,
        ),
        vec![0, 1]
    );
}

#[test]
fn test_overlap_affinity_group_no_match_is_empty() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000"]);
    policy.init_workers(&workers);

    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);

    let result = overlap_affinity_group(
        &workers,
        &[100, 200, 300, 400, 500, 600, 700, 800],
        &[0],
        &indexer,
        4,
        &default_tuning(),
    );
    assert!(result.is_empty());
}

#[test]
fn test_raw_load_does_not_break_equal_affinity() {
    let policy = CacheAwarePolicy::with_config(test_config());

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    for _ in 0..10 {
        workers[0].increment_load();
    }

    policy.init_workers(&workers);

    let indexer = Arc::new(KvIndex::chain());
    let w1_id = indexer.intern_worker("http://w1:8000").unwrap();
    let w2_id = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb1 = WorkerBlocks::default();
    let mut wb2 = WorkerBlocks::default();
    let blocks = vec![StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: compute_content_hash(&[1, 2, 3, 4]),
    }];
    indexer
        .apply_stored(w1_id, &blocks, None, &mut wb1)
        .unwrap();
    let blocks2 = vec![StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: compute_content_hash(&[1, 2, 3, 4]),
    }];
    indexer
        .apply_stored(w2_id, &blocks2, None, &mut wb2)
        .unwrap();

    let result = overlap_affinity_group(
        &workers,
        &[1, 2, 3, 4],
        &[0, 1],
        &indexer,
        4,
        &default_tuning(),
    );
    assert_eq!(result, vec![0, 1]);
}

#[test]
fn test_tree_size_does_not_break_equal_affinity() {
    let (_policy, workers) = initialised_pair();

    let indexer = Arc::new(KvIndex::chain());
    let w1_id = indexer.intern_worker("http://w1:8000").unwrap();
    let w2_id = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb1 = WorkerBlocks::default();
    let mut wb2 = WorkerBlocks::default();

    let block = vec![StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: compute_content_hash(&[1, 2, 3, 4]),
    }];
    indexer.apply_stored(w1_id, &block, None, &mut wb1).unwrap();

    let block2 = vec![StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: compute_content_hash(&[1, 2, 3, 4]),
    }];
    indexer
        .apply_stored(w2_id, &block2, None, &mut wb2)
        .unwrap();
    let extra = vec![StoredBlock {
        seq_hash: SequenceHash(2),
        content_hash: compute_content_hash(&[5, 6, 7, 8]),
    }];
    indexer
        .apply_stored(w2_id, &extra, Some(SequenceHash(1)), &mut wb2)
        .unwrap();

    assert_eq!(
        overlap_affinity_group(
            &workers,
            &[1, 2, 3, 4],
            &[0, 1],
            &indexer,
            4,
            &default_tuning(),
        ),
        vec![0, 1]
    );
}

#[test]
fn test_overlap_affinity_group_short_request_is_empty() {
    let workers = make_workers(&["http://w1:8000"]);

    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);

    let result = overlap_affinity_group(&workers, &[1, 2, 3], &[0], &indexer, 4, &default_tuning());
    assert!(result.is_empty());
}

#[test]
fn test_overlap_affinity_group_prefers_deeper_partial_match() {
    let (_policy, workers) = initialised_pair();

    let indexer = Arc::new(KvIndex::chain());
    let w1_id = indexer.intern_worker("http://w1:8000").unwrap();
    let w2_id = indexer.intern_worker("http://w2:8000").unwrap();
    let mut wb1 = WorkerBlocks::default();
    let mut wb2 = WorkerBlocks::default();

    let blocks_w1: Vec<StoredBlock> = (0..4)
        .map(|i| StoredBlock {
            seq_hash: SequenceHash(i as u64 + 1),
            content_hash: compute_content_hash(&[
                (i * 4 + 1) as u32,
                (i * 4 + 2) as u32,
                (i * 4 + 3) as u32,
                (i * 4 + 4) as u32,
            ]),
        })
        .collect();
    indexer
        .apply_stored(w1_id, &blocks_w1, None, &mut wb1)
        .unwrap();

    let blocks_w2: Vec<StoredBlock> = (0..2)
        .map(|i| StoredBlock {
            seq_hash: SequenceHash(i as u64 + 1),
            content_hash: compute_content_hash(&[
                (i * 4 + 1) as u32,
                (i * 4 + 2) as u32,
                (i * 4 + 3) as u32,
                (i * 4 + 4) as u32,
            ]),
        })
        .collect();
    indexer
        .apply_stored(w2_id, &blocks_w2, None, &mut wb2)
        .unwrap();

    let result = overlap_affinity_group(
        &workers,
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        &[0, 1],
        &indexer,
        4,
        &default_tuning(),
    );
    assert_eq!(result, vec![0]); // w1 (higher overlap)
}

#[test]
fn an_event_driven_decision_observes_its_match_ratio() {
    let (policy, workers) = initialised_pair();
    update_expected_wait_loads(&policy, &workers, &[0, 0]);
    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let recorder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Full(String::from("smg_cache_aware_match_ratio")),
            CACHE_AWARE_MATCH_RATIO_BUCKETS,
        )
        .unwrap()
        .build_recorder();
    let handle = recorder.handle();
    let cached = [1, 2, 3, 4, 5, 6, 7, 8];
    let novel = [101, 102, 103, 104, 105, 106, 107, 108];
    metrics::with_local_recorder(&recorder, || {
        for request in [&cached, &novel] {
            route_tokens(&policy, &workers, request);
        }
    });
    let rendered = handle.render();
    for series in [
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"event_hit\"} 1",
        "smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"event_miss\"} 1",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"0\"} 1",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"0.9\"} 1",
        "smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"1\"} 2",
        "smg_cache_aware_match_ratio_count{selection=\"cache-aware-default\"} 2",
        "smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"deepest_holder\"} 1",
        "smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"miss\"} 1",
    ] {
        assert!(
            rendered.lines().any(|line| line == series),
            "missing {series} in:\n{rendered}"
        );
    }
}

#[tokio::test]
async fn a_prefill_pick_tags_the_request_and_a_decode_pick_records_nothing() {
    let (policy, workers) = initialised_pair();
    update_expected_wait_loads(&policy, &workers, &[0, 0]);
    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let cached = [1, 2, 3, 4, 5, 6, 7, 8];
    let pick = |role| {
        metrics::with_local_recorder(&recorder, || {
            let info = SelectWorkerInfo {
                tokens: Some(&cached),
                role,
                ..Default::default()
            };
            policy.select_worker(&workers, &info).expect("a worker")
        })
    };
    let (decode, prefill) = selection_tag::scope(async {
        let decode = pick(WorkerRole::Decode);
        let after_decode = selection_tag::class_for(workers[decode].as_ref());
        let prefill = pick(WorkerRole::Prefill);
        (
            (decode, after_decode),
            (prefill, selection_tag::class_for(workers[prefill].as_ref())),
        )
    })
    .await;
    assert_eq!(decode, (0, None), "the decode pick tags nothing");
    let deepest = PickClass {
        selection: cost::DEFAULT_POLICY,
        outcome: selection_tag::DEEPEST_HOLDER,
    };
    assert_eq!(prefill, (0, Some(deepest)));
    let rendered = handle.render();
    let decisions: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_selection_decisions_total{"))
        .collect();
    assert_eq!(
        decisions,
        ["smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"deepest_holder\"} 1"],
        "{rendered}"
    );
}

#[test]
fn event_unique_hit_keeps_affinity_and_credits_expected_wait() {
    let (policy, workers) = initialised_pair();
    workers[1].increment_load();
    update_expected_wait_loads(&policy, &workers, &[1_000, 0]);

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let cached = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(
        policy.select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(&cached),
                ..Default::default()
            }
        ),
        Some(0)
    );
    assert_only_final_worker_credited(&policy, &workers, 0, 8);
}

#[test]
fn a_worker_with_an_emptied_index_gets_the_warm_up_slice_whatever_its_age() {
    let (policy, workers) = initialised_pair();
    update_expected_wait_loads(&policy, &workers, &[0, 0]);
    let held: Vec<u32> = (1..=4_400).collect();
    let monitor = Arc::new(KvEventMonitor::new());
    // Stored as 1,100 blocks of four, as the index receives them; as one 4,400-token block the
    // fleet level would be one and no worker would be thin.
    let indexer = Arc::new(KvIndex::chain());
    let holder = indexer.intern_worker("http://w1:8000").unwrap();
    indexer.intern_worker("http://w2:8000").unwrap();
    store_blocks(&indexer, holder, &held, 4, 1);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));
    let mut request: Vec<u32> = (1..=4).collect();
    request.extend(90_000..90_044);
    let recorder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Full(String::from("smg_cache_aware_match_ratio")),
            CACHE_AWARE_MATCH_RATIO_BUCKETS,
        )
        .unwrap()
        .build_recorder();
    let handle = recorder.handle();
    let picks: Vec<usize> = metrics::with_local_recorder(&recorder, || {
        (0..8)
            .map(|_| route_tokens(&policy, &workers, &request))
            .collect()
    });
    assert!(
        picks.contains(&1),
        "the emptied worker got its slice of the thin-overlap requests: {picks:?}"
    );
    assert!(picks.contains(&0), "the holder kept the rest: {picks:?}");
    let sliced = picks.iter().filter(|&&pick| pick == 1).count();
    let rendered = handle.render();
    assert!(
        rendered.lines().any(|line| line
            .starts_with("smg_cache_aware_policy_branch_total{selection=\"cache-aware-default\",branch=\"warmup_slice\"} ")),
        "no warm-up slice decision in:\n{rendered}"
    );
    for series in [
        format!("smg_cache_aware_match_ratio_bucket{{selection=\"cache-aware-default\",le=\"0\"}} {sliced}"),
        String::from("smg_cache_aware_match_ratio_bucket{selection=\"cache-aware-default\",le=\"0.1\"} 8"),
        String::from("smg_cache_aware_match_ratio_count{selection=\"cache-aware-default\"} 8"),
    ] {
        assert!(
            rendered.lines().any(|line| line == series),
            "missing {series} in:\n{rendered}"
        );
    }
}

#[test]
fn a_thin_worker_that_holds_more_than_the_gate_allows_gets_no_slice() {
    let HolderFleet {
        policy,
        workers,
        heads,
        ..
    } = fleet_with_holders(7);
    for _ in 0..100 {
        workers[7].increment_load();
    }
    let mut request: Vec<u32> = heads[0][..4].to_vec();
    request.extend(90_000..90_044);
    let picks: Vec<usize> = (0..8)
        .map(|_| route_tokens(&policy, &workers, &request))
        .collect();
    assert_eq!(
        picks,
        vec![0; 8],
        "the slice fed the thin worker that holds more than the gate allows"
    );
}

fn store_blocks(indexer: &KvIndex, worker: u32, tokens: &[u32], block: usize, seq_base: u64) {
    let mut wb = WorkerBlocks::default();
    let blocks: Vec<StoredBlock> = tokens
        .chunks(block)
        .enumerate()
        .map(|(i, chunk)| StoredBlock {
            seq_hash: SequenceHash(seq_base + i as u64),
            content_hash: compute_content_hash(chunk),
        })
        .collect();
    indexer
        .apply_stored(worker, &blocks, None, &mut wb)
        .unwrap();
}

struct HolderFleet {
    policy: CacheAwarePolicy,
    workers: Vec<Arc<dyn Worker>>,
    indexer: Arc<KvIndex>,
    heads: Vec<Vec<u32>>,
}

fn fleet_with_holders(holders: usize) -> HolderFleet {
    fleet_with_holders_of(holders, 1_100)
}

fn fleet_with_holders_of(holders: usize, blocks: usize) -> HolderFleet {
    let urls: Vec<String> = (0..8).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    fleet_of(make_workers(&refs), holders, blocks)
}

fn fleet_of(workers: Vec<Arc<dyn Worker>>, holders: usize, blocks: usize) -> HolderFleet {
    fleet_with_config(workers, holders, blocks, test_config())
}

fn fleet_with_config(
    workers: Vec<Arc<dyn Worker>>,
    holders: usize,
    blocks: usize,
    config: CacheAwareConfig,
) -> HolderFleet {
    let policy = CacheAwarePolicy::with_config(config);
    policy.init_workers(&workers);
    update_expected_wait_loads(&policy, &workers, &[0, 0, 0, 0, 0, 0, 0, 0]);
    let indexer = Arc::new(KvIndex::chain());
    let mut prefixes = Vec::new();
    for (h, worker) in workers.iter().enumerate() {
        let id = indexer.intern_worker(worker.url()).unwrap();
        if h >= holders {
            continue;
        }
        let tokens: Vec<u32> = (0..blocks as u32 * 4)
            .map(|i| (h as u32 + 1) * 100_000 + i)
            .collect();
        store_blocks(&indexer, id, &tokens, 4, (h as u64 + 1) * 1_000_000);
        prefixes.push(tokens[..240].to_vec());
    }
    let monitor = Arc::new(KvEventMonitor::new());
    monitor
        .indexers
        .insert("unknown".to_string(), Arc::clone(&indexer));
    policy.set_kv_event_monitor(Some(monitor));
    HolderFleet {
        policy,
        workers,
        indexer,
        heads: prefixes,
    }
}

const MAXIMAL_DIVERSION_PERIOD_CHILD: &str = "SMG_TEST_MAXIMAL_CACHE_AWARE_DIVERSION_PERIOD";

/// Liveness budgets are first-set-wins process globals, so a child contains this test's value.
/// The child's output is captured: its lines stay out of this run's own, and a failure shows them.
#[test]
fn a_maximal_cache_aware_diversion_period_does_not_overflow() {
    if std::env::var_os(MAXIMAL_DIVERSION_PERIOD_CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "policies::cache_aware::tests::a_maximal_cache_aware_diversion_period_does_not_overflow",
            ])
            .env(MAXIMAL_DIVERSION_PERIOD_CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "isolated regression test failed: {}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        // A name that matches no test also exits with success: the child
        // must have run this one case.
        assert!(
            stdout.contains("test result: ok. 1 passed;"),
            "the isolated child ran no test:\n{stdout}"
        );
        return;
    }

    let mut budgets = liveness::budgets();
    budgets.warmup_divert_every = (1_u64 << 63) + 1;
    liveness::configure_from(budgets);
    assert_eq!(liveness::warmup().divert_every, (1_u64 << 63) + 1);

    let urls: Vec<String> = (0..8).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let fleet = fleet_with_config(
        make_workers(&refs),
        7,
        1_100,
        CacheAwareConfig {
            cache_threshold: 0.25,
            ..test_config()
        },
    );
    let mut shallow = fleet.heads[0][..32].to_vec();
    shallow.extend(90_000_000..90_000_048);
    for _ in 0..2 {
        assert_eq!(route_tokens(&fleet.policy, &fleet.workers, &shallow), 0);
    }
    fleet.policy.divert_hits.store(u64::MAX, Ordering::Relaxed);
    assert_eq!(route_tokens(&fleet.policy, &fleet.workers, &shallow), 0);
}

#[test]
fn a_maximal_cache_aware_diversion_period_does_not_overflow_filter_guard() {
    assert!(
        std::env::var_os(MAXIMAL_DIVERSION_PERIOD_CHILD).is_none(),
        "the isolated child also ran a sibling test"
    );
}

#[test]
fn an_emptied_worker_gets_its_share_of_hits_until_it_refills() {
    let HolderFleet {
        policy,
        workers,
        indexer,
        heads,
    } = fleet_with_holders(7);
    for holder in &workers[..7] {
        holder.increment_load();
    }
    let emptied = indexer.worker_id("http://w7:8000").unwrap();
    let request = |i: usize| -> Vec<u32> {
        let mut tokens = heads[i % 7].clone();
        tokens.extend((0..16).map(|t| 90_000_000 + i as u32 * 16 + t));
        tokens
    };
    let mut decisions = 0usize;
    let mut first = None;
    let mut received = 0usize;
    while decisions < 1_000 && indexer.worker_block_count(emptied) < 550 {
        let tokens = request(decisions);
        let idx = route_tokens(&policy, &workers, &tokens);
        decisions += 1;
        if idx == 7 {
            received += 1;
            first.get_or_insert(decisions);
            store_blocks(
                &indexer,
                emptied,
                &tokens,
                4,
                9_000_000 + decisions as u64 * 100,
            );
        }
    }
    assert!(
        first.is_some_and(|first| first <= 8),
        "the emptied worker is served within the first eight hits, was {first:?}"
    );
    assert!(
        indexer.worker_block_count(emptied) >= 550,
        "refilled to the ratio: {} blocks after {decisions} decisions",
        indexer.worker_block_count(emptied)
    );
    assert!(
        decisions <= 40 * 8 + 16,
        "about forty requests of 64 blocks (seven heads of 60, then tails of 4) at one in eight: \
         {decisions} decisions, {received} received"
    );
    assert_ne!(workers[7].divert_until_ms(), 0, "a hit was diverted to w7");
    workers[7].note_diverted(0);
    for i in 0..32 {
        let tokens = request(decisions + i);
        route_tokens(&policy, &workers, &tokens);
    }
    assert_eq!(
        workers[7].divert_until_ms(),
        0,
        "no diversion once the worker is no longer thin"
    );
}

#[test]
fn a_thin_worker_keeps_its_share_past_the_warm_up_blocks_until_the_ratio() {
    let HolderFleet {
        policy,
        workers,
        indexer,
        heads,
    } = fleet_with_holders_of(7, 4_096);
    for holder in &workers[..7] {
        for _ in 0..20 {
            holder.increment_load();
        }
    }
    let thin = indexer.worker_id("http://w7:8000").unwrap();
    // Built before the regrowth, so the growth baselines date from the empty worker.
    policy.pool_table(&workers, None, &indexer, liveness::now_ms());
    let regrown: Vec<u32> = (0..4_400).map(|i| 80_000_000 + i).collect();
    store_blocks(&indexer, thin, &regrown, 4, 8_000_000);
    assert_eq!(indexer.worker_block_count(thin), 1_100);
    let request = |i: usize| -> Vec<u32> {
        let mut tokens = heads[i % 7].clone();
        tokens.extend((0..16).map(|t| 90_000_000 + i as u32 * 16 + t));
        tokens
    };
    let mut rebuilds = 1u64;
    let mut decisions = 0usize;
    let mut first = None;
    let mut received = 0usize;
    while decisions < 2_000 && indexer.worker_block_count(thin) < 2_048 {
        if decisions.is_multiple_of(8) {
            rebuilds += 1;
            policy.pool_table(
                &workers,
                None,
                &indexer,
                liveness::now_ms() + rebuilds * POOL_TABLE_REFRESH_MS,
            );
        }
        let tokens = request(decisions);
        let idx = route_tokens(&policy, &workers, &tokens);
        decisions += 1;
        if idx != 7 {
            continue;
        }
        received += 1;
        store_blocks(
            &indexer,
            thin,
            &tokens,
            4,
            9_000_000 + decisions as u64 * 100,
        );
        workers[7].increment_load();
        if first.is_none() {
            first = Some(decisions);
            let hits = policy.divert_hits.load(Ordering::Relaxed);
            for i in 0..16 {
                route_tokens(&policy, &workers, &request(10_000 + i));
            }
            assert_eq!(
                policy.divert_hits.load(Ordering::Relaxed),
                hits + 16,
                "no second diversion inside the window while the first is in flight"
            );
        }
        workers[7].note_diverted(0);
    }
    assert!(
        first.is_some_and(|first| first <= 8),
        "the thin worker is served within the first eight hits although it \
         regrew past the warm-up blocks, was {first:?}"
    );
    assert!(
        indexer.worker_block_count(thin) >= 2_048,
        "refilled to the ratio across the rebuilds: {} blocks after {decisions} decisions",
        indexer.worker_block_count(thin)
    );
    assert!(
        received >= 15 && decisions <= 140 * 8 + 32,
        "one hit in eight all the way (seven heads of 60 blocks, then tails of 4): \
         {decisions} decisions, {received} received, {} in flight",
        workers[7].load()
    );
    let table = policy.pool_table(
        &workers,
        None,
        &indexer,
        liveness::now_ms() + (rebuilds + 1) * POOL_TABLE_REFRESH_MS,
    );
    let thin_rows = &table.rows().thin;
    assert!(thin_rows.is_empty(), "no longer thin: {thin_rows:?}");
    let hits = policy.divert_hits.load(Ordering::Relaxed);
    for i in 0..32 {
        route_tokens(&policy, &workers, &request(20_000 + i));
    }
    assert_eq!(
        policy.divert_hits.load(Ordering::Relaxed),
        hits,
        "no hit counted, let alone diverted, once no worker is thin"
    );
}

#[test]
fn a_deep_continuation_stays_with_its_idle_holder() {
    let HolderFleet {
        policy,
        workers,
        heads,
        ..
    } = fleet_with_holders(7);
    let request = |i: usize| -> Vec<u32> {
        let mut tokens = heads[i % 7].clone();
        tokens.extend((0..16).map(|t| 90_000_000 + i as u32 * 16 + t));
        tokens
    };
    for i in 0..64 {
        assert_eq!(
            route_tokens(&policy, &workers, &request(i)),
            i % 7,
            "a deep hit left its idle holder for the thin worker (decision {i})"
        );
    }
    for holder in &workers[..7] {
        holder.increment_load();
    }
    assert_eq!(
        route_tokens(&policy, &workers, &request(64)),
        7,
        "with busy holders a due deep hit goes to the thin worker"
    );
}

#[test]
fn a_fleet_without_a_thin_worker_sees_no_diversion() {
    let fleet = fleet_with_holders(8);
    for i in 0..64 {
        let holder = i % 8;
        let idx = fleet
            .policy
            .select_worker(
                &fleet.workers,
                &SelectWorkerInfo {
                    tokens: Some(&fleet.heads[holder]),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            idx, holder,
            "every hit stays with its holder (decision {i})"
        );
    }
}

#[test]
fn event_no_overlap_uses_expected_wait() {
    let (policy, workers) = initialised_pair();
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0]);

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let novel = [100, 200, 300, 400];
    let selected = route_tokens(&policy, &workers, &novel);
    assert_eq!(selected, 1, "expected wait must beat raw request count");
    assert_only_final_worker_credited(&policy, &workers, 1, 4);
}

#[test]
fn event_spill_credits_only_expected_wait_final_worker() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    policy.init_workers(&workers);
    for _ in 0..100 {
        workers[0].increment_load();
    }
    for _ in 0..10 {
        workers[2].increment_load();
    }
    update_expected_wait_loads_counting_held(&policy, &workers, &[20_000, 10_000, 1_000]);

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let tokens = [1, 2, 3, 4];
    let selected = route_tokens(&policy, &workers, &tokens);
    assert_only_final_worker_credited(&policy, &workers, 2, 4);
    assert_eq!(selected, 2, "spill must use expected wait over the fleet");
}

const ADDRESS_SECRET: &str = "s3cret";

fn workers_with_a_credential(hosts: &[&str]) -> Vec<Arc<dyn Worker>> {
    hosts
        .iter()
        .map(|host| {
            make_worker(&format!(
                "http://user:{ADDRESS_SECRET}@{host}:8000/v1?token={ADDRESS_SECRET}"
            ))
        })
        .collect()
}

#[tokio::test]
async fn no_row_of_the_cache_trace_carries_a_registered_address_whole() {
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let select = |policy: Arc<dyn LoadBalancingPolicy>,
                  workers: &[Arc<dyn Worker>],
                  info: &SelectWorkerInfo| {
        registry
            .select_worker_for_model(&policy, "unknown", workers, info)
            .expect("a worker is selected");
    };
    let (rows, header) = cache_trace::scope(true, async {
        let workers = workers_with_a_credential(&["a", "b"]);
        let plain = SelectWorkerInfo::default();
        select(Arc::new(LeastLoadPolicy::new()), &workers, &plain);
        let resident = PowerOfTwoLoadMetric::ResidentTokens { request_tokens: 1 };
        let power_of_two = PowerOfTwoPolicy::with_load_metric(resident);
        select(Arc::new(power_of_two), &workers, &plain);
        let policy = Arc::new(CacheAwarePolicy::with_config(test_config()));
        let workers = workers_with_a_credential(&["w1", "w2", "w3", "w4"]);
        workers[3].set_overloaded(true);
        let text = "shared string prefix that must spill";
        seed_string_tenants(&policy, &workers, text, &[workers[0].url()]);
        for _ in 0..100 {
            workers[0].increment_load();
        }
        for _ in 0..10 {
            workers[2].increment_load();
        }
        update_expected_wait_loads_counting_held(&policy, &workers, &[20_000, 10_000, 1_000]);
        let info = SelectWorkerInfo {
            request_text: Some(text),
            ..Default::default()
        };
        select(policy, &workers, &info);

        let rows = cache_trace::captured_selections();
        let header = cache_trace::dispatch(Some("root"), 1, Vec::new(), true, "regular");
        (rows, header)
    })
    .await;

    let mut named = Vec::new();
    for row in &rows {
        named.push(("selected".to_string(), &row["worker"]));
        for candidate in row["candidates"].as_array().into_iter().flatten() {
            named.push(("candidate".to_string(), &candidate["worker"]));
        }
        for score in row["scores"].as_array().into_iter().flatten() {
            let source = score["source"].as_str().unwrap_or_default();
            named.push((format!("score {source}"), &score["worker"]));
        }
        for gate in row["gates"].as_array().into_iter().flatten() {
            let kind = if gate["phase"] == "eligibility" {
                "gate eligibility"
            } else {
                "gate spill"
            };
            named.push((kind.to_string(), &gate["worker"]));
        }
    }
    let mut unmasked: Vec<String> = named
        .iter()
        .filter(|(_, worker)| {
            let worker = worker.as_str().unwrap_or_default();
            !(worker.starts_with("http://***@") && worker.ends_with(":8000/v1"))
        })
        .map(|(kind, worker)| format!("{kind}: {worker}"))
        .collect();
    unmasked.sort_unstable();
    unmasked.dedup();
    assert!(
        unmasked.is_empty(),
        "rows that do not name their worker masked, with its host and port: {unmasked:#?}"
    );
    let mut kinds: Vec<&str> = named.iter().map(|(kind, _)| kind.as_str()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    assert_eq!(
        kinds,
        [
            "candidate",
            "gate eligibility",
            "gate spill",
            "score approximate_tree",
            "score expected_wait",
            "score policy_affinity",
            "score resident_work",
            "selected",
        ],
        "the row kinds the selections wrote"
    );
    let written = serde_json::to_string(&rows).expect("the rows are JSON");
    assert!(
        !written.contains(ADDRESS_SECRET),
        "a trace row carries the credential: {written}"
    );
    let header = header.expect("the request asked for its header");
    assert!(
        !header.contains(ADDRESS_SECRET),
        "the trace header carries the credential: {header}"
    );
}

/// No debug line of a cache-aware decision carries a worker's registered
/// address whole. The workers are registered with a password and a query
/// token, and every line that names a worker is written by a decision of its
/// own: the fallback under KV pressure, the released bookings, the tree
/// decision, the event-driven decision, the warm-up slice and diversion, and
/// both hash decisions. Each names its worker masked.
#[test]
fn no_debug_line_of_a_decision_carries_a_registered_address_whole() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const LINES: [(&str, &[&str]); 8] = [
        (
            "the fallback under KV pressure",
            &["kv_pressure_expected_wait"],
        ),
        ("the released bookings", &["Released bookings"]),
        ("the tree decision", &["tree_match"]),
        ("the event-driven decision", &["Event-driven routing"]),
        ("the warm-up slice", &["warmup_slice"]),
        ("the warm-up diversion", &["warmup_divert"]),
        ("the hash hit", &["hash_hit"]),
        ("the hash fallback", &["hash", "expected_wait_fallback"]),
    ];

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 4,
        ..kv_only_config(0.3, 0.95)
    });
    let workers = workers_with_a_credential(&["w1", "w2"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &[workers[0].url()]);
    workers[0].increment_load();
    let _tx = inject_kv(&policy, &workers, &[0.9, 0.1]);
    route_tokens(&policy, &workers, &tokens);

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        selection_accounting_ttl_ms: 60_000,
        ..test_config()
    });
    let accounting = policy.accounting.as_ref().expect("accounting enabled");
    accounting.record_dispatch(workers[0].url(), 100, &[]);
    accounting.record_dispatch(workers[0].url(), 200, &[]);
    policy.reconcile_in_flight(workers[0].url(), 1);

    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = workers_with_a_credential(&["w1", "w2"]);
    let text = "a prefix the tree holds for one worker";
    seed_string_tenants(&policy, &workers, text, &[workers[0].url()]);
    route_text(&policy, &workers, text);

    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = workers_with_a_credential(&["w1", "w2"]);
    policy.init_workers(&workers);
    update_expected_wait_loads(&policy, &workers, &[0, 0]);
    let held: Vec<u32> = (1..=4_400).collect();
    let indexer = Arc::new(KvIndex::chain());
    let holder = indexer.intern_worker(workers[0].url()).unwrap();
    indexer.intern_worker(workers[1].url()).unwrap();
    store_blocks(&indexer, holder, &held, 4, 1);
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));
    let mut request: Vec<u32> = (1..=4).collect();
    request.extend(90_000..90_044);
    for _ in 0..8 {
        route_tokens(&policy, &workers, &request);
    }

    let hosts = ["h0", "h1", "h2", "h3", "h4", "h5", "h6", "h7"];
    let HolderFleet {
        policy,
        workers,
        heads,
        ..
    } = fleet_of(workers_with_a_credential(&hosts), 7, 1_100);
    for holder in &workers[..7] {
        holder.increment_load();
    }
    for i in 0..8 {
        let mut tokens = heads[i % 7].clone();
        tokens.extend((0..16).map(|t| 90_000_000 + i as u32 * 16 + t));
        route_tokens(&policy, &workers, &tokens);
    }

    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = workers_with_a_credential(&["w1", "w2"]);
    let model = normalize_model_key(workers[0].model_id());
    let cached: Vec<u32> = (0..16).collect();
    policy.record_placement(
        model,
        None,
        &cached,
        &[16],
        workers[0].url(),
        Instant::now(),
    );
    update_expected_wait_loads(&policy, &workers, &[0, 0]);
    route_tokens(&policy, &workers, &cached);
    let novel: Vec<u32> = (100..116).collect();
    route_tokens(&policy, &workers, &novel);

    logs.assert(|lines: &[&str]| {
        let written = |told_by: &[&str]| -> Vec<&str> {
            lines
                .iter()
                .copied()
                .filter(|line| told_by.iter().all(|part| line.contains(part)))
                .collect()
        };
        let unwritten: Vec<&str> = LINES
            .iter()
            .filter(|(_, told_by)| written(told_by).is_empty())
            .map(|(line, _)| *line)
            .collect();
        if !unwritten.is_empty() {
            return Err(format!("lines no decision wrote: {unwritten:#?}"));
        }
        let whole: Vec<&str> = LINES
            .iter()
            .filter(|(_, told_by)| {
                written(told_by)
                    .iter()
                    .any(|line| !line.contains("http://***@") || line.contains(ADDRESS_SECRET))
            })
            .map(|(line, _)| *line)
            .collect();
        if !whole.is_empty() {
            return Err(format!(
                "lines that do not name their worker masked: {whole:#?}"
            ));
        }
        match lines.iter().find(|line| line.contains(ADDRESS_SECRET)) {
            Some(line) => Err(format!("another line carries the credential: {line}")),
            None => Ok(()),
        }
    });
}

#[test]
fn event_equal_overlap_tie_uses_expected_wait_only_among_holders() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let (mut workers, indexer) = equal_overlap_fixture();
    workers.push(make_workers(&["http://w3:8000"]).pop().unwrap());
    policy.init_workers(&workers);
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0, 0]);

    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1);
    assert_only_final_worker_credited(&policy, &workers, 1, 8);
}

#[test]
fn event_decay_keeps_strict_affinity_ahead_of_expected_wait() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        overlap_decay: 4.0,
        ..test_config()
    });
    let (workers, indexer) = equal_overlap_fixture();
    policy.init_workers(&workers);

    let overlap_loads = HashMap::from([
        (
            workers[0].url().to_string(),
            expected_wait_load(0, 0.9, 100.0),
        ),
        (
            workers[1].url().to_string(),
            expected_wait_load(8, 0.0, 1_000.0),
        ),
    ]);
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&overlap_loads);

    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 0, "strict decayed affinity must remain primary");
    assert_only_final_worker_credited(&policy, &workers, 0, 8);
}

#[test]
fn event_temperature_keeps_equal_score_group_for_expected_wait() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        selection_temperature: 0.5,
        ..test_config()
    });
    let (workers, indexer) = equal_overlap_fixture();
    policy.init_workers(&workers);
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0]);

    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1, "LeastLoad must break the sampled-score tie");
    assert_only_final_worker_credited(&policy, &workers, 1, 8);
}

#[test]
fn test_event_driven_overlap_selects_cached_worker() {
    let (policy, workers) = initialised_pair();

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let idx = route_tokens(&policy, &workers, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(idx, 0); // w1 (has cached blocks)
}

#[test]
fn test_event_driven_no_overlap_uses_dark_fleet_expected_wait() {
    let policy = CacheAwarePolicy::with_config(test_config());

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..3 {
        workers[0].increment_load();
    }

    policy.init_workers(&workers);

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let idx = route_tokens(&policy, &workers, &[100, 200, 300, 400]);
    assert_eq!(idx, 1); // w2 (dark-fleet expected wait), not token tree
}

#[test]
fn test_event_driven_gated_hot_winner_spills_to_expected_wait() {
    let policy = CacheAwarePolicy::with_config(test_config());

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..100 {
        workers[0].increment_load();
    }

    policy.init_workers(&workers);

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let idx = route_tokens(&policy, &workers, &[1, 2, 3, 4]);
    assert_eq!(idx, 1, "gated overlap winner must spill to expected wait");
}

#[test]
fn test_event_driven_short_request_uses_dark_fleet_expected_wait() {
    let policy = CacheAwarePolicy::with_config(test_config()); // block_size=4

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..3 {
        workers[0].increment_load();
    }

    policy.init_workers(&workers);

    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let idx = route_tokens(&policy, &workers, &[1, 2, 3]);
    assert_eq!(idx, 1); // w2 (dark-fleet expected wait)
}

#[test]
fn test_no_monitor_uses_token_tree() {
    let (policy, workers) = initialised_pair();

    assert!(!policy.has_event_indexer("unknown"));

    let idx = route_tokens(&policy, &workers, &[1, 2, 3, 4]);
    assert!(idx < 2); // valid worker selected
}

#[test]
fn test_set_kv_event_monitor() {
    let policy = CacheAwarePolicy::with_config(test_config());

    assert!(policy.kv_monitor.read().is_none());

    let monitor = Arc::new(KvEventMonitor::new());
    policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));
    assert!(policy.kv_monitor.read().is_some());

    assert!(monitor.get_indexer("nonexistent").is_none());

    policy.set_kv_event_monitor(None);
    assert!(policy.kv_monitor.read().is_none());
}

#[test]
fn test_event_driven_uses_monitor_block_size() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        block_size: 4, // config default
        eviction_interval_secs: 0,
        ..Default::default()
    });

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);

    let monitor = Arc::new(KvEventMonitor::new());

    let indexer = Arc::new(KvIndex::chain());
    let w1_id = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerBlocks::default();
    let block = vec![StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: compute_content_hash(&[1, 2, 3, 4, 5, 6, 7, 8]),
    }];
    indexer.apply_stored(w1_id, &block, None, &mut wb).unwrap();
    monitor
        .indexers
        .insert("unknown".to_string(), indexer.clone());

    monitor.set_block_size("unknown", 8);

    policy.set_kv_event_monitor(Some(monitor));

    let idx = route_tokens(&policy, &workers, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(idx, 0); // w1 has the cached block
}

#[test]
fn test_imbalanced_skips_event_driven() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_abs_threshold: 5,
        balance_rel_threshold: 2.0,
        eviction_interval_secs: 0,
        block_size: 4,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        ..Default::default()
    });

    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    for _ in 0..20 {
        workers[0].increment_load();
    }

    policy.init_workers(&workers);

    let monitor = Arc::new(KvEventMonitor::new());
    policy.set_kv_event_monitor(Some(monitor));

    let idx = route_tokens(&policy, &workers, &[1, 2, 3, 4]);
    assert_eq!(idx, 1); // w2 (expected wait), regardless of event data
}

#[test]
fn test_empty_indexer_falls_through_to_token_tree() {
    let (policy, workers) = initialised_pair();

    let monitor = Arc::new(KvEventMonitor::new());
    let empty_indexer = Arc::new(KvIndex::chain());
    monitor
        .indexers
        .insert("unknown".to_string(), empty_indexer);
    policy.set_kv_event_monitor(Some(monitor));

    assert!(!policy.has_event_indexer("unknown"));

    let tokens: Vec<u32> = (1..=16).collect();

    let idx = route_tokens(&policy, &workers, &tokens);
    assert!(idx < 2); // valid worker via token tree

    let idx2 = route_tokens(&policy, &workers, &tokens);
    assert_eq!(idx, idx2); // token tree cache affinity preserved
}

fn skewed_rate_loads(workers: &[Arc<dyn Worker>]) -> HashMap<String, WorkerLoadResponse> {
    HashMap::from([
        (
            workers[0].url().to_string(),
            expected_wait_load(0, 0.1, 10_000.0),
        ),
        (
            workers[1].url().to_string(),
            expected_wait_load(0, 0.1, 100.0),
        ),
    ])
}

fn gate_at_mean(config: CacheAwareConfig) -> CacheAwareConfig {
    CacheAwareConfig {
        balance_abs_threshold: 0,
        balance_rel_threshold: 1.0,
        ..config
    }
}

fn initialised_pair() -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    (policy, workers)
}

fn gated_pair(config: CacheAwareConfig) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let policy = CacheAwarePolicy::with_config(gate_at_mean(config));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&skewed_rate_loads(&workers));
    (policy, workers)
}

fn burst_picks(workers: &[Arc<dyn Worker>], mut route: impl FnMut(u32) -> usize) -> [usize; 2] {
    let mut picks = [0usize; 2];
    for i in 0..8 {
        let idx = route(i);
        workers[idx].increment_load();
        picks[idx] += 1;
    }
    picks
}

#[test]
fn miss_burst_is_bounded_by_the_count_pressure_gate() {
    let (policy, workers) = gated_pair(test_config());
    let picks = burst_picks(&workers, |i| {
        let text = format!("{i} novel prompt with nothing in common");
        route_text(&policy, &workers, &text).unwrap()
    });
    assert_eq!(picks, [4, 4]);
}

#[test]
fn event_miss_burst_is_bounded_by_the_count_pressure_gate() {
    let (policy, workers) = gated_pair(test_config());
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert(
        "unknown".to_string(),
        setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]),
    );
    policy.set_kv_event_monitor(Some(monitor));

    let picks = burst_picks(&workers, |i| {
        let novel = [100 + i, 200, 300, 400];
        route_tokens(&policy, &workers, &novel)
    });
    assert_eq!(picks, [4, 4]);
}

#[test]
fn hash_miss_burst_is_bounded_by_the_count_pressure_gate() {
    let (policy, workers) = gated_pair(hash_config(&[4]));
    let picks = burst_picks(&workers, |i| {
        let head = [i, i, i, i, 9];
        route_tokens(&policy, &workers, &head)
    });
    assert_eq!(picks, [4, 4]);
}

#[test]
fn hash_untokenized_burst_is_bounded_by_the_count_pressure_gate() {
    let (policy, workers) = gated_pair(hash_config(&[4]));
    let picks = burst_picks(&workers, |i| {
        let text = format!("{i} novel prompt with nothing in common");
        route_text(&policy, &workers, &text).unwrap()
    });
    assert_eq!(picks, [4, 4]);
}

#[test]
fn idle_rate_residual_does_not_herd_misses() {
    let (policy, workers) = initialised_pair();
    let idle = |gen_throughput| WorkerLoadResponse {
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: 0,
            gen_throughput,
            ..Default::default()
        }],
        ..Default::default()
    };
    TestFeed::attached_to(|rx| policy.set_load_receiver(rx)).publish(&HashMap::from([
        (workers[0].url().to_string(), idle(0.36)),
        (workers[1].url().to_string(), idle(0.0)),
    ]));

    let mut picks = [0usize; 2];
    for i in 0..8 {
        let text = format!("{i} novel prompt with nothing in common");
        let idx = route_text(&policy, &workers, &text).unwrap();
        picks[idx] += 1;
    }
    assert_eq!(picks, [4, 4]);
}

fn hash_config(boundaries: &[usize]) -> CacheAwareConfig {
    CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_index: CacheIndexKind::Hash,
        cache_boundaries: boundaries.to_vec(),
        ..Default::default()
    }
}

fn route_tokens(policy: &CacheAwarePolicy, workers: &[Arc<dyn Worker>], tokens: &[u32]) -> usize {
    policy
        .select_worker(
            workers,
            &SelectWorkerInfo {
                tokens: Some(tokens),
                ..Default::default()
            },
        )
        .unwrap()
}

#[test]
fn hash_unique_hit_keeps_affinity_and_credits_expected_wait() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let cached: Vec<u32> = (0..16).collect();
    policy.record_placement(
        model,
        None,
        &cached,
        &[16],
        workers[0].url(),
        Instant::now(),
    );
    workers[1].increment_load();
    update_expected_wait_loads(&policy, &workers, &[1_000, 0]);

    assert_eq!(route_tokens(&policy, &workers, &cached), 0);
    assert_only_final_worker_credited(&policy, &workers, 0, 16);
}

#[test]
fn hash_miss_uses_expected_wait_and_records_final_holder() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0]);
    let tokens: Vec<u32> = (0..16).collect();

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1, "expected wait must beat raw request count");
    assert_only_final_worker_credited(&policy, &workers, 1, 16);

    let model = normalize_model_key(workers[0].model_id());
    let placements = policy.placement_index.get(model).unwrap();
    let holders = placements
        .get(&(16, hash_token_head(None, &tokens)))
        .expect("final dispatch must be recorded");
    assert_eq!(holders.len(), 1);
    assert_eq!(holders[0].worker_url, workers[1].url());
}

#[test]
fn hash_spill_uses_expected_wait_and_records_only_final_holder() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens: Vec<u32> = (0..16).collect();
    policy.record_placement(
        model,
        None,
        &tokens,
        &[16],
        workers[0].url(),
        Instant::now(),
    );
    for _ in 0..100 {
        workers[0].increment_load();
    }
    for _ in 0..10 {
        workers[2].increment_load();
    }
    update_expected_wait_loads_counting_held(&policy, &workers, &[20_000, 10_000, 1_000]);

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 2, "spill must use expected wait over the fleet");
    assert_only_final_worker_credited(&policy, &workers, 2, 16);

    let placements = policy.placement_index.get(model).unwrap();
    let holders = placements
        .get(&(16, hash_token_head(None, &tokens)))
        .unwrap();
    let holder_urls: HashSet<&str> = holders
        .iter()
        .map(|holder| holder.worker_url.as_str())
        .collect();
    assert_eq!(
        holder_urls,
        HashSet::from([workers[0].url(), workers[2].url()])
    );
}

#[test]
fn hash_short_request_uses_expected_wait_without_recording() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0]);
    let tokens: Vec<u32> = (0..8).collect();

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1, "short fallback must use expected wait");
    assert_only_final_worker_credited(&policy, &workers, 1, 8);
    assert!(policy.placement_index.is_empty());
}

#[test]
fn hash_multiple_holders_use_expected_wait_only_within_affinity_set() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    policy.record_placement(model, None, &tokens, &[16], workers[0].url(), now);
    policy.record_placement(model, None, &tokens, &[16], workers[1].url(), now);
    for _ in 0..5 {
        workers[1].increment_load();
    }
    update_expected_wait_loads(&policy, &workers, &[10_000, 0, 0]);

    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 1, "non-holder w3 must not break cache affinity");
    assert_only_final_worker_credited(&policy, &workers, 1, 16);
}

#[test]
fn hash_mode_never_touches_trees() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    assert_eq!(policy.trees.string_tree_count(), 0);
    assert_eq!(policy.trees.token_tree_count(), 0);

    let tokens: Vec<u32> = (0..32).collect();
    route_tokens(&policy, &workers, &tokens);
    route_text(&policy, &workers, "a text prompt long enough to insert").unwrap();

    assert_eq!(policy.trees.string_tree_count(), 0);
    assert_eq!(policy.trees.token_tree_count(), 0);
    assert!(!policy.placement_index.is_empty());
}

#[test]
fn hash_mode_repeat_head_sticks_to_holder() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    let tokens: Vec<u32> = (0..32).collect();
    let first = route_tokens(&policy, &workers, &tokens);
    workers[first].increment_load();
    workers[first].increment_load();
    for _ in 0..5 {
        assert_eq!(route_tokens(&policy, &workers, &tokens), first);
    }

    let other: Vec<u32> = (1000..1032).collect();
    assert_ne!(route_tokens(&policy, &workers, &other), first);
}

#[test]
fn hash_mode_probes_deepest_boundary_first() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16, 32]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens: Vec<u32> = (0..40).collect();
    let now = Instant::now();

    policy.record_placement(model, None, &tokens, &[16], "http://w2:8000", now);
    policy.record_placement(model, None, &tokens, &[32], "http://w1:8000", now);
    workers[0].increment_load();

    assert_eq!(route_tokens(&policy, &workers, &tokens), 0);
}

#[test]
fn hash_mode_records_at_every_applicable_boundary() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16, 32, 64]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());

    let tokens: Vec<u32> = (0..40).collect();
    let selected = route_tokens(&policy, &workers, &tokens);

    let placements = policy.placement_index.get(model).unwrap();
    assert_eq!(placements.len(), 2);
    for boundary in [16usize, 32] {
        let key = (boundary, hash_token_head(None, &tokens[..boundary]));
        let holders = placements.get(&key).unwrap();
        assert_eq!(holders.len(), 1);
        assert_eq!(holders[0].worker_url, workers[selected].url());
    }
}

#[test]
fn hash_mode_short_request_stays_dark_fleet_expected_wait() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..3 {
        workers[0].increment_load();
    }

    let tokens: Vec<u32> = (0..8).collect();
    for _ in 0..5 {
        assert_eq!(route_tokens(&policy, &workers, &tokens), 1);
    }
    assert!(policy.placement_index.is_empty());
}

#[test]
fn hash_mode_untokenized_text_stays_dark_fleet_expected_wait() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..3 {
        workers[0].increment_load();
    }

    let info = SelectWorkerInfo {
        request_text: Some("system prompt plus a user question"),
        ..Default::default()
    };
    for _ in 0..5 {
        assert_eq!(policy.select_worker(&workers, &info), Some(1));
    }
    assert!(policy.placement_index.is_empty());
    assert_eq!(policy.trees.string_tree_count(), 0);
}

#[test]
fn hash_mode_ttl_expires_holders_on_read() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens: Vec<u32> = (0..16).collect();
    let t0 = Instant::now();
    let key = (16usize, hash_token_head(None, &tokens[..16]));

    policy.record_placement(model, None, &tokens, &[16], "http://w1:8000", t0);

    let url_to_idx = CacheAwarePolicy::healthy_url_index(&workers, &[0, 1]);
    let live_at = t0 + Duration::from_secs(179);
    assert_eq!(
        policy.live_holder_candidates(&url_to_idx, model, key, live_at),
        vec![0]
    );
    let expired_at = t0 + Duration::from_secs(181);
    assert_eq!(
        policy.live_holder_candidates(&url_to_idx, model, key, expired_at),
        Vec::<usize>::new()
    );
    assert!(policy
        .placement_index
        .get(model)
        .unwrap()
        .get(&key)
        .unwrap()
        .is_empty());
}

#[test]
fn hash_mode_expired_holder_falls_back_to_expected_wait() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_ttl_secs: Some(1),
        ..hash_config(&[16])
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

    let tokens: Vec<u32> = (0..16).collect();
    let first = route_tokens(&policy, &workers, &tokens);
    assert_eq!(route_tokens(&policy, &workers, &tokens), first);

    // Let the placement lapse, then load the former holder: a live
    // placement would still win, an expired one must load-balance away.
    std::thread::sleep(Duration::from_millis(1300));
    for _ in 0..3 {
        workers[first].increment_load();
    }
    assert_ne!(route_tokens(&policy, &workers, &tokens), first);
}

#[test]
fn hash_mode_holder_cap_evicts_stalest() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let tokens: Vec<u32> = (0..16).collect();
    let t0 = Instant::now();
    let key = (16usize, hash_token_head(None, &tokens[..16]));

    for (i, url) in [
        "http://w1:8000",
        "http://w2:8000",
        "http://w3:8000",
        "http://w4:8000",
    ]
    .iter()
    .enumerate()
    {
        policy.record_placement(
            "m",
            None,
            &tokens,
            &[16],
            url,
            t0 + Duration::from_secs(i as u64),
        );
    }

    let placements = policy.placement_index.get("m").unwrap();
    let holders = placements.get(&key).unwrap();
    assert_eq!(holders.len(), PLACEMENT_HOLDER_CAP);
    assert!(!holders.iter().any(|h| h.worker_url == "http://w1:8000"));
}

#[test]
fn hash_mode_gate_spills_and_replicates_placement() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens: Vec<u32> = (0..16).collect();
    let key = (16usize, hash_token_head(None, &tokens[..16]));

    policy.record_placement(
        model,
        None,
        &tokens,
        &[16],
        "http://w1:8000",
        Instant::now(),
    );
    for _ in 0..100 {
        workers[0].increment_load();
    }

    assert_eq!(route_tokens(&policy, &workers, &tokens), 1);
    let placements = policy.placement_index.get(model).unwrap();
    let holders = placements.get(&key).unwrap();
    assert!(holders.iter().any(|h| h.worker_url == "http://w2:8000"));
}

#[test]
fn hash_mode_kv_pressure_abandons_affinity() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        balance_token_usage_threshold: 0.3,
        overload_token_usage_threshold: 0.95,
        ..hash_config(&[16])
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let model = normalize_model_key(workers[0].model_id());
    let tokens: Vec<u32> = (0..16).collect();

    policy.record_placement(
        model,
        None,
        &tokens,
        &[16],
        "http://w1:8000",
        Instant::now(),
    );
    workers[0].increment_load();
    let _tx = inject_kv(&policy, &workers, &[0.9, 0.1]);

    assert_eq!(route_tokens(&policy, &workers, &tokens), 1);
}

#[test]
fn hash_mode_co_hashes_short_and_long_requests() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[2048]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

    let short: Vec<u32> = (0..3000).collect();
    let mut long: Vec<u32> = (0..2048).collect();
    long.extend(9_000_000..9_014_952);
    assert_eq!(long.len(), 17_000);

    let first = route_tokens(&policy, &workers, &short);
    assert_eq!(route_tokens(&policy, &workers, &long), first);
}

#[test]
fn hash_mode_removed_worker_is_purged_from_placements() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    policy.record_placement("m", None, &tokens, &[16], "http://w1:8000", now);
    policy.record_placement("m", None, &tokens, &[16], "http://w2:8000", now);

    policy.remove_worker_by_url("http://w1:8000");

    let placements = policy.placement_index.get("m").unwrap();
    let holders = placements
        .get(&(16usize, hash_token_head(None, &tokens[..16])))
        .unwrap();
    assert_eq!(holders.len(), 1);
    assert_eq!(holders[0].worker_url, "http://w2:8000");
}

#[test]
fn sweep_placement_index_drops_expired_and_empty_keys() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let fresh: Vec<u32> = (0..16).collect();
    let stale: Vec<u32> = (500..516).collect();
    let t0 = Instant::now();
    policy.record_placement("m", None, &stale, &[16], "http://w1:8000", t0);
    policy.record_placement(
        "m",
        None,
        &fresh,
        &[16],
        "http://w1:8000",
        t0 + Duration::from_secs(120),
    );

    let live = CacheAwarePolicy::sweep_placement_index(
        &policy.placement_index,
        Duration::from_secs(180),
        t0 + Duration::from_secs(200),
    );
    assert_eq!(live, 1);
    let placements = policy.placement_index.get("m").unwrap();
    assert_eq!(placements.len(), 1);
    assert!(placements
        .get(&(16usize, hash_token_head(None, &fresh[..16])))
        .is_some());
}

#[test]
fn the_sweep_sets_each_models_placement_gauge() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let one: Vec<u32> = (0..16).collect();
    let other: Vec<u32> = (500..516).collect();
    let t0 = Instant::now();
    for tokens in [&one, &other] {
        policy.record_placement("m", None, tokens, &[16], "http://w1:8000", t0);
    }
    policy.record_placement("n", None, &one, &[16], "http://w1:8000", t0);
    let ttl = Duration::from_secs(180);
    let rendered = render_with_recorder(|| {
        let live = CacheAwarePolicy::sweep_placement_index(&policy.placement_index, ttl, t0);
        assert_eq!(live, 3);
    });
    for (model, keys) in [("m", "2"), ("n", "1")] {
        let label = format!("model=\"{model}\"");
        let told = rendered.lines().any(|line| {
            line.starts_with("smg_cache_placement_entries{")
                && line.contains(&label)
                && line.ends_with(&format!(" {keys}"))
        });
        assert!(told, "no line of {label} at {keys}:\n{rendered}");
    }
}

#[test]
fn live_holder_resolution_skips_dead_holders_and_unknown_keys() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    let key = (16usize, hash_token_head(None, &tokens[..16]));
    policy.record_placement("m", None, &tokens, &[16], "http://w1:8000", now);
    policy.record_placement("m", None, &tokens, &[16], "http://w2:8000", now);

    let url_to_idx = CacheAwarePolicy::healthy_url_index(&workers, &[1]);
    assert_eq!(
        policy.live_holder_candidates(&url_to_idx, "m", key, now),
        vec![1]
    );
    let empty = CacheAwarePolicy::healthy_url_index(&workers, &[]);
    assert_eq!(
        policy.live_holder_candidates(&empty, "m", key, now),
        Vec::<usize>::new()
    );
    assert_eq!(
        policy.live_holder_candidates(&url_to_idx, "m", (32, 7), now),
        Vec::<usize>::new()
    );
}

#[test]
fn live_holder_resolution_names_every_healthy_row_of_a_shared_url() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let workers = make_workers(&["http://w1:8000", "http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    let key = (16usize, hash_token_head(None, &tokens[..16]));
    policy.record_placement("m", None, &tokens, &[16], "http://w1:8000", now);

    let url_to_idx = CacheAwarePolicy::healthy_url_index(&workers, &[0, 1, 2]);
    assert_eq!(
        policy.live_holder_candidates(&url_to_idx, "m", key, now),
        vec![0, 1]
    );
}

#[test]
fn healthy_url_index_preserves_duplicate_equal_affinity_candidates() {
    let workers = make_workers(&["http://w1:8000", "http://w1:8000", "http://w2:8000"]);
    workers[0].increment_load();

    let url_to_idx = CacheAwarePolicy::healthy_url_index(&workers, &[0, 1, 2]);
    assert_eq!(url_to_idx.len(), 2);
    assert_eq!(url_to_idx["http://w1:8000"], vec![0, 1]);
    assert_eq!(url_to_idx["http://w2:8000"], vec![2]);

    let tied = make_workers(&["http://w1:8000", "http://w1:8000"]);
    assert_eq!(
        CacheAwarePolicy::healthy_url_index(&tied, &[0, 1])["http://w1:8000"],
        vec![0, 1]
    );
}

#[test]
fn concurrent_record_and_sweep_keeps_live_placements() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[16]));
    let now = Instant::now();
    let ttl = Duration::from_secs(180);

    std::thread::scope(|s| {
        for t in 0..8u32 {
            let policy = &policy;
            s.spawn(move || {
                for i in 0..50u32 {
                    let base = t * 1000 + i * 16;
                    let tokens: Vec<u32> = (base..base + 16).collect();
                    policy.record_placement("m", None, &tokens, &[16], "http://w1:8000", now);
                    CacheAwarePolicy::sweep_placement_index(&policy.placement_index, ttl, now);
                }
            });
        }
    });

    let placements = policy.placement_index.get("m").unwrap();
    assert_eq!(placements.len(), 400);
    for entry in placements.iter() {
        assert_eq!(entry.value().len(), 1);
        assert_eq!(entry.value()[0].worker_url, "http://w1:8000");
    }
}

#[test]
fn with_config_normalizes_boundaries() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[64, 16, 16, 0]));
    assert_eq!(policy.config.cache_boundaries, vec![16, 64]);
}

fn salted(salt: &str) -> Option<CacheNamespace> {
    CacheNamespace::derive(&openai_protocol::common::CachePartition {
        cache_salt: Some(salt),
        extra_key: None,
        lora_path: None,
    })
}

fn route_namespaced(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: &[u32],
    cache_namespace: Option<CacheNamespace>,
) -> usize {
    policy
        .select_worker(
            workers,
            &SelectWorkerInfo {
                tokens: Some(tokens),
                cache_namespace,
                ..Default::default()
            },
        )
        .unwrap()
}

#[test]
fn head_hash_is_unchanged_without_a_namespace_and_keys_like_the_tree_with_one() {
    let head = [5u32, 6, 7, 8];
    assert_eq!(
        hash_token_head(None, &head),
        xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(&head))
    );
    let tenant_a = salted("tenant-a").unwrap();
    let tenant_b = salted("tenant-b").unwrap();
    let mut keyed = tenant_a.token_marker().to_vec();
    keyed.extend_from_slice(&head);
    assert_eq!(
        hash_token_head(Some(tenant_a), &head),
        xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(&keyed))
    );
    assert_ne!(
        hash_token_head(Some(tenant_a), &head),
        hash_token_head(None, &head)
    );
    assert_ne!(
        hash_token_head(Some(tenant_a), &head),
        hash_token_head(Some(tenant_b), &head)
    );
}

#[test]
fn a_request_is_keyed_once_for_both_trees_and_the_marker_length_is_what_a_match_subtracts() {
    let block_size = 16;
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size,
        ..Default::default()
    });
    let tenant_a = salted("tenant-a").unwrap();
    let prompt: Vec<u32> = (100..132).collect();
    let text = "shared system prompt";
    let namespaced = SelectWorkerInfo {
        tokens: Some(&prompt),
        request_text: Some(text),
        cache_namespace: Some(tenant_a),
        ..Default::default()
    };
    let plain = SelectWorkerInfo {
        tokens: Some(&prompt),
        request_text: Some(text),
        ..Default::default()
    };

    let (keyed, marker_len) = policy.keyed_tokens(&namespaced, &prompt);
    assert_eq!(marker_len, CacheNamespace::token_marker_len(block_size));
    assert_eq!(
        &keyed[..],
        &tenant_a.prefixed_tokens(&prompt, block_size)[..]
    );
    assert_eq!(&keyed[marker_len..], &prompt[..]);
    let (plain_key, plain_len) = policy.keyed_tokens(&plain, &prompt);
    assert_eq!((&plain_key[..], plain_len), (&prompt[..], 0));

    let tree = policy.trees.token_tree_or_new("keyed-once");
    tree.insert_tokens(&keyed, "http://w1:8000");
    let hit = tree.match_and_insert(&keyed, "http://w1:8000");
    assert_eq!(hit.matched_token_count - marker_len, prompt.len());
    assert_eq!(hit.input_token_count - marker_len, prompt.len());
    let miss = tree.match_and_insert(&plain_key, "http://w2:8000");
    assert_eq!(miss.matched_token_count, 0);

    let (keyed_text, text_marker_len) = CacheAwarePolicy::keyed_text(&namespaced, text);
    assert_eq!(text_marker_len, TEXT_MARKER_LEN);
    assert_eq!(&*keyed_text, tenant_a.prefixed_text(text));
    assert_eq!(&keyed_text[text_marker_len..], text);
    let (plain_text, plain_text_len) = CacheAwarePolicy::keyed_text(&plain, text);
    assert_eq!((&*plain_text, plain_text_len), (text, 0));

    let string_tree = Tree::new();
    string_tree.insert_text(&keyed_text, "http://w1:8000");
    let hit = string_tree.match_and_insert(&keyed_text, "http://w1:8000");
    assert_eq!(
        hit.matched_char_count - text_marker_len,
        text.chars().count()
    );
    let miss = string_tree.match_and_insert(&plain_text, "http://w2:8000");
    assert_eq!(miss.matched_char_count, 0);
}

#[test]
fn hash_mode_keys_placements_under_the_cache_namespace() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[4]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let tokens = [1u32, 2, 3, 4, 5];
    let tenant_a = salted("tenant-a");
    let tenant_b = salted("tenant-b");

    workers[0].increment_load();
    assert_eq!(route_namespaced(&policy, &workers, &tokens, tenant_a), 1);
    workers[1].increment_load();
    workers[1].increment_load();
    assert_eq!(route_namespaced(&policy, &workers, &tokens, tenant_a), 1);
    assert_eq!(route_namespaced(&policy, &workers, &tokens, tenant_b), 0);
    assert_eq!(route_namespaced(&policy, &workers, &tokens, None), 0);
}

#[test]
fn imbalance_fallback_inserts_under_the_cache_namespace() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let prompt: Vec<u32> = (100..116).collect();
    let tenant_a = salted("tenant-a").unwrap();
    let model_id = normalize_model_key(workers[0].model_id());
    let seed: Vec<u32> = (1..17).collect();
    route_namespaced(&policy, &workers, &seed, None);

    let info = SelectWorkerInfo {
        tokens: Some(&prompt),
        cache_namespace: Some(tenant_a),
        ..Default::default()
    };
    policy
        .select_worker_fallback(&workers, &info, &[0, 1], model_id)
        .unwrap();

    let tree = policy.trees.token_tree(model_id).unwrap();
    assert!(tree.prefix_match_legacy(&prompt).0.is_empty());
    let keyed = tenant_a.prefixed_tokens(&prompt, policy.config.block_size);
    assert_eq!(tree.prefix_match_legacy(&keyed).0.len(), keyed.len());
}

#[test]
fn an_unpartitioned_request_cannot_forge_its_way_into_a_namespace() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_threshold: 0.5,
        ..Default::default()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let tenant_a = salted("tenant-a").unwrap();
    let prompt: Vec<u32> = (100..132).collect();

    workers[0].increment_load();
    assert_eq!(
        route_namespaced(&policy, &workers, &prompt, Some(tenant_a)),
        1
    );
    workers[1].increment_load();
    workers[1].increment_load();

    let forged = tenant_a.prefixed_tokens(&prompt, policy.config.block_size);
    assert_eq!(route_namespaced(&policy, &workers, &forged, None), 0);

    let text_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_threshold: 0.5,
        ..Default::default()
    });
    let text_workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    text_policy.init_workers(&text_workers);
    text_workers[0].increment_load();
    let text_info = SelectWorkerInfo {
        request_text: Some("shared system prompt"),
        cache_namespace: Some(tenant_a),
        ..Default::default()
    };
    assert_eq!(
        text_policy.select_worker(&text_workers, &text_info),
        Some(1)
    );
    text_workers[1].increment_load();
    text_workers[1].increment_load();
    let forged_text = tenant_a.prefixed_text("shared system prompt");
    let forged_info = SelectWorkerInfo {
        request_text: Some(&forged_text),
        ..Default::default()
    };
    assert_eq!(
        text_policy.select_worker(&text_workers, &forged_info),
        Some(0)
    );
}

#[test]
fn hash_mode_strips_marker_material_from_unpartitioned_heads() {
    let policy = CacheAwarePolicy::with_config(hash_config(&[4]));
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let tokens = [1u32, 2, 3, 4, 5];
    let tenant_a = salted("tenant-a").unwrap();

    workers[0].increment_load();
    assert_eq!(
        route_namespaced(&policy, &workers, &tokens, Some(tenant_a)),
        1
    );
    workers[1].increment_load();
    workers[1].increment_load();

    let mut forged = tenant_a.token_marker().to_vec();
    forged.extend_from_slice(&tokens);
    assert_eq!(route_namespaced(&policy, &workers, &forged, None), 0);
}

fn random_overlap_candidates(rng: &mut impl RngExt, workers: usize) -> Vec<OverlapCandidate> {
    let mut candidates = Vec::new();
    for idx in 0..workers {
        if rng.random::<f64>() >= 0.6 {
            continue;
        }
        let score = f64::from(rng.random_range(1..6u32)) * 1.5;
        let decayed = if rng.random::<f64>() < 0.3 {
            score / 1.5
        } else {
            score
        };
        candidates.push(OverlapCandidate {
            idx,
            raw_score: score,
            effective_score: decayed,
            group_cap: None,
        });
    }
    candidates
}

fn policy_inputs<'a>(
    candidates: &'a [OverlapCandidate],
    urls: &'a [String],
) -> Vec<CandidateInputs<'a>> {
    candidates
        .iter()
        .map(|candidate| CandidateInputs {
            idx: candidate.idx,
            url: &urls[candidate.idx],
            device_blocks: candidate.raw_score,
            effective_score: candidate.effective_score,
        })
        .collect()
}

#[test]
fn default_policy_reproduces_affinity_score_group_at_zero_temperature() {
    let policy = cost::build(cost::DEFAULT_POLICY, 0.0).unwrap();
    let urls: Vec<String> = (0..16).map(|i| format!("http://w{i:02}:8000")).collect();
    let request = RequestInputs {
        prompt_tokens: 64,
        block_size: 4,
        request_blocks: 16,
        avg_load: 0.0,
        prefix_hashes: None,
    };
    let mut rng = rand::rng();
    for _ in 0..2_000 {
        let candidates = random_overlap_candidates(&mut rng, urls.len());
        let mut reference = CacheAwarePolicy::affinity_score_group(&candidates, 0.0);
        reference.sort_unstable();
        let inputs = policy_inputs(&candidates, &urls);
        let mut group = match policy.select(&request, &inputs) {
            Pick::Group(rows) => rows.iter().map(|&row| inputs[row].idx).collect::<Vec<_>>(),
            Pick::None => Vec::new(),
            Pick::Final(_) => panic!("the default policy never returns a single pick"),
        };
        group.sort_unstable();
        assert_eq!(group, reference);
    }
}

#[test]
fn default_policy_temperature_groups_are_score_groups() {
    let policy = cost::build(cost::DEFAULT_POLICY, 0.5).unwrap();
    let urls: Vec<String> = (0..8).map(|i| format!("http://w{i}:8000")).collect();
    let candidates: Vec<OverlapCandidate> = (0..8)
        .map(|idx| OverlapCandidate {
            idx,
            raw_score: if idx < 4 { 8.0 } else { 2.0 },
            effective_score: if idx < 4 { 8.0 } else { 2.0 },
            group_cap: None,
        })
        .collect();
    let inputs = policy_inputs(&candidates, &urls);
    let request = RequestInputs {
        prompt_tokens: 32,
        block_size: 4,
        request_blocks: 8,
        avg_load: 0.0,
        prefix_hashes: None,
    };
    let mut saw_high = false;
    let mut saw_low = false;
    for _ in 0..400 {
        let Pick::Group(rows) = policy.select(&request, &inputs) else {
            panic!("expected a group");
        };
        let score = inputs[rows[0]].effective_score;
        assert!(rows.iter().all(|&row| inputs[row].effective_score == score));
        assert_eq!(rows.len(), 4, "a score group is every equal-score worker");
        if score == 8.0 {
            saw_high = true;
        } else {
            saw_low = true;
        }
    }
    assert!(
        saw_high && saw_low,
        "temperature must reach both score groups"
    );
}

#[test]
fn every_catalog_policy_routes_event_driven_hits_and_misses() {
    for name in cost::POLICY_NAMES {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            selection_policy: Some((*name).to_string()),
            ..test_config()
        });
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        policy.init_workers(&workers);
        let monitor = Arc::new(KvEventMonitor::new());
        let indexer = setup_indexer_with_blocks("http://w2:8000", &[&[1, 2, 3, 4], &[5, 6, 7, 8]]);
        monitor.indexers.insert("unknown".to_string(), indexer);
        policy.set_kv_event_monitor(Some(monitor));

        let hit = policy.select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(&[1, 2, 3, 4, 5, 6, 7, 8]),
                ..Default::default()
            },
        );
        assert_eq!(hit, Some(1), "{name}: the holder of every block must win");
        policy.on_request_complete("http://w2:8000");

        let miss = policy.select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(&[100, 200, 300, 400]),
                ..Default::default()
            },
        );
        assert!(miss.is_some(), "{name}: a miss must still route");
    }
}

#[test]
fn every_catalog_policy_routes_tree_matches() {
    for name in cost::POLICY_NAMES {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            selection_policy: Some((*name).to_string()),
            ..test_config()
        });
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        policy.init_workers(&workers);
        let text = "a shared system prompt that is long enough to match";
        let first = route_text(&policy, &workers, text).unwrap();
        policy.on_request_complete(workers[first].url());
        let second = route_text(&policy, &workers, text).unwrap();
        assert_eq!(first, second, "{name}: an idle holder keeps its prefix");
    }
}

#[test]
fn accounting_books_the_dispatch_until_completion() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        selection_accounting_ttl_ms: 60_000,
        ..test_config()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    policy.init_workers(&workers);
    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = setup_indexer_with_blocks("http://w1:8000", &[&[1, 2, 3, 4]]);
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));
    let accounting = policy.accounting.as_ref().expect("accounting enabled");

    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let selected = route_tokens(&policy, &workers, &tokens);
    assert_eq!(selected, 0);
    assert_eq!(accounting.pending_prefill_tokens("http://w1:8000"), 4);
    let hashes: Vec<u64> = request_prefix_hashes(&compute_request_content_hashes(&tokens, 4))
        .into_iter()
        .map(|hash| hash.0)
        .collect();
    let predicted = accounting.predicted_overlaps(&hashes);
    assert_eq!(predicted.len(), 1);
    assert_eq!(&*predicted[0].0, "http://w1:8000");
    assert_eq!(
        predicted[0].1, 2.0,
        "the whole two-block prefix is predicted resident"
    );

    let sibling: Vec<u64> = request_prefix_hashes(&compute_request_content_hashes(
        &[1, 2, 3, 4, 9, 9, 9, 9],
        4,
    ))
    .into_iter()
    .map(|hash| hash.0)
    .collect();
    assert_eq!(accounting.predicted_overlaps(&sibling)[0].1, 1.0);

    policy.on_request_complete("http://w1:8000");
    assert_eq!(accounting.pending_prefill_tokens("http://w1:8000"), 0);
}

/// The policy acts on a request's end only while it books dispatches. With
/// no accounting, the default, its hook does nothing and it says so, which
/// lets a registry report a request's end to no policy.
#[test]
fn the_policy_hears_a_request_end_only_while_it_books() {
    assert_eq!(CacheAwareConfig::default().selection_accounting_ttl_ms, 0);
    let quiet = CacheAwarePolicy::with_config(test_config());
    assert!(quiet.accounting.is_none());
    assert!(!quiet.hears_request_complete());

    let booking = CacheAwarePolicy::with_config(CacheAwareConfig {
        selection_accounting_ttl_ms: 60_000,
        ..test_config()
    });
    assert!(booking.hears_request_complete());
}

#[test]
fn reconciliation_releases_bookings_whose_completion_never_arrived() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        selection_accounting_ttl_ms: 60_000,
        ..test_config()
    });
    let accounting = policy.accounting.as_ref().expect("accounting enabled");
    accounting.record_dispatch("http://w1:8000", 100, &[]);
    accounting.record_dispatch("http://w1:8000", 200, &[]);
    accounting.record_dispatch("http://w1:8000", 400, &[]);

    policy.reconcile_in_flight("http://w1:8000", 3);
    assert_eq!(accounting.pending_prefill_tokens("http://w1:8000"), 700);

    policy.reconcile_in_flight("http://w1:8000", 1);
    assert_eq!(accounting.pending_prefill_tokens("http://w1:8000"), 400);

    policy.reconcile_in_flight("http://w2:8000", 0);
    CacheAwarePolicy::with_config(test_config()).reconcile_in_flight("http://w1:8000", 0);
}

#[test]
fn invalid_selection_policy_falls_back_to_the_default() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        selection_policy: Some("no-such-policy".to_string()),
        ..test_config()
    });
    assert_eq!(policy.selection.name(), cost::DEFAULT_POLICY);
}

#[test]
fn event_driven_salted_request_matches_only_its_namespace() {
    use kv_index::salt::{content_hash_with_seed, namespace_seed};
    use openai_protocol::common::CachePartition;

    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..3 {
        workers[0].increment_load();
    }
    policy.init_workers(&workers);

    let indexer = Arc::new(KvIndex::chain());
    let worker_id = indexer.intern_worker("http://w1:8000").unwrap();
    let mut wb = WorkerBlocks::default();
    let seed = namespace_seed(Some("adapter"), Some("tenant-a"));
    let blocks: Vec<StoredBlock> = [[1u32, 2, 3, 4], [5, 6, 7, 8]]
        .iter()
        .enumerate()
        .map(|(i, tokens)| StoredBlock {
            seq_hash: SequenceHash(i as u64 + 1),
            content_hash: content_hash_with_seed(tokens, seed),
        })
        .collect();
    indexer
        .apply_stored(worker_id, &blocks, None, &mut wb)
        .unwrap();
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));

    let namespace = |salt: &'static str| {
        CacheNamespace::derive(&CachePartition {
            cache_salt: Some(salt),
            extra_key: None,
            lora_path: Some("adapter"),
        })
    };
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
    let route = |cache_namespace: Option<CacheNamespace>| {
        policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    tokens: Some(&tokens),
                    cache_namespace,
                    ..Default::default()
                },
            )
            .unwrap()
    };
    assert_eq!(route(namespace("tenant-a")), 0, "same namespace hits w1");
    assert_eq!(route(namespace("tenant-b")), 1, "another salt misses");
    assert_eq!(route(None), 1, "a plain request misses salted blocks");
}

fn large_pool(
    count: usize,
    holder: usize,
    chunks: &[&[u32]],
    config: CacheAwareConfig,
) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let urls: Vec<String> = (0..count).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    let indexer = setup_indexer_with_blocks(&urls[holder], chunks);
    for (i, url) in urls.iter().enumerate() {
        if i != holder {
            indexer.intern_worker(url).unwrap();
        }
    }
    let policy = CacheAwarePolicy::with_config(config);
    policy.init_workers(&workers);
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    monitor.set_block_size("unknown", 4);
    policy.set_kv_event_monitor(Some(monitor));
    (policy, workers)
}

fn tokens_info(tokens: &[u32]) -> SelectWorkerInfo<'_> {
    SelectWorkerInfo {
        tokens: Some(tokens),
        ..Default::default()
    }
}

#[test]
fn a_large_pool_routes_to_the_holder_the_index_names() {
    let (policy, workers) = large_pool(40, 37, &[&[1, 2, 3, 4], &[5, 6, 7, 8]], test_config());
    for _ in 0..8 {
        let idx = policy
            .select_worker(&workers, &tokens_info(&[1, 2, 3, 4, 5, 6, 7, 8]))
            .unwrap();
        assert_eq!(
            idx, 37,
            "the holder sits outside any sample of {FLEET_SAMPLE}; the index places it"
        );
    }
}

#[test]
fn a_large_pool_miss_finds_the_one_eligible_worker_the_sample_missed() {
    let (policy, workers) = large_pool(40, 0, &[&[1, 2, 3, 4]], test_config());
    for worker in &workers[..39] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let idx = policy.select_worker(&workers, &tokens_info(&[9, 9, 9, 9, 8, 8, 8, 8]));
    assert_eq!(idx, Some(39));
}

#[test]
fn a_large_pool_miss_spreads_over_the_pool() {
    let (policy, workers) = large_pool(40, 0, &[&[1, 2, 3, 4]], test_config());
    let mut picked = HashSet::new();
    for turn in 0..200u32 {
        let tokens = [turn + 100, 9, 9, 9, 8, 8, 8, 8];
        let idx = policy
            .select_worker(&workers, &tokens_info(&tokens))
            .unwrap();
        picked.insert(idx);
        policy.on_request_complete(workers[idx].url());
    }
    assert!(
        picked.len() > 2 * FLEET_SAMPLE,
        "200 misses reached {} workers; a fresh sample per decision reaches the pool",
        picked.len()
    );
}

fn large_pool_on_the_tree(
    count: usize,
    holder: usize,
    tokens: &[u32],
) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let urls: Vec<String> = (0..count).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    let policy = CacheAwarePolicy::with_config(test_config());
    seed_token_tenants(&policy, &workers, tokens, &[refs[holder]]);
    policy.set_kv_event_monitor(Some(Arc::new(KvEventMonitor::new())));
    (policy, workers)
}

#[test]
fn a_large_pool_of_one_model_decides_as_the_scan_with_and_without_an_event_index() {
    let prompt: Vec<u32> = (1..=8).collect();
    for count in [2 * FLEET_SAMPLE + 1, 200] {
        let holder = count - 3;
        let (policy, workers) = large_pool(
            count,
            holder,
            &[&[1, 2, 3, 4], &[5, 6, 7, 8]],
            test_config(),
        );
        for _ in 0..8 {
            let info = tokens_info(&prompt);
            assert!(
                matches!(
                    policy.select_worker_sampled(&workers, &info),
                    Sampled::Decided(Some(idx)) if idx == holder
                ),
                "{count} workers with an index: the sample decides"
            );
            assert_eq!(policy.select_worker(&workers, &info), Some(holder));
            assert_eq!(policy.select_worker_scanned(&workers, &info), Some(holder));
        }

        let (policy, workers) = large_pool_on_the_tree(count, holder, &prompt);
        for _ in 0..8 {
            let info = tokens_info(&prompt);
            assert!(
                matches!(policy.select_worker_sampled(&workers, &info), Sampled::Scan),
                "{count} workers without an index: the scan decides"
            );
            assert_eq!(policy.select_worker(&workers, &info), Some(holder));
            assert_eq!(policy.select_worker_scanned(&workers, &info), Some(holder));
        }
    }
}

#[test]
fn a_mixed_pool_whose_first_worker_has_no_event_index_is_the_scans() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let (policy, mut workers) = large_pool(40, 37, &[&[1, 2, 3, 4], &[5, 6, 7, 8]], test_config());
    workers[0] = Arc::new(
        BasicWorkerBuilder::new("http://plain:8000")
            .model(ModelCard::new("plain"))
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    policy.init_workers(&workers);
    let prompt: Vec<u32> = (1..=8).collect();
    for _ in 0..8 {
        assert!(matches!(
            policy.select_worker_sampled(&workers, &tokens_info(&prompt)),
            Sampled::Scan
        ));
    }
}

#[test]
fn a_mixed_pool_whose_sampled_workers_have_no_event_index_is_the_scans() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let (policy, mut workers) = large_pool(40, 37, &[&[1, 2, 3, 4], &[5, 6, 7, 8]], test_config());
    workers[0].set_status(WorkerStatus::NotReady);
    for (i, worker) in workers.iter_mut().enumerate().skip(1) {
        *worker = Arc::new(
            BasicWorkerBuilder::new(format!("http://plain{i}:8000").as_str())
                .model(ModelCard::new("plain"))
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .build(),
        );
    }
    policy.init_workers(&workers);
    let prompt: Vec<u32> = (1..=8).collect();
    let info = tokens_info(&prompt);
    assert!(!info.admits(workers[0].routing_state()));
    assert!(info.admits(workers[1].routing_state()));
    for _ in 0..8 {
        assert!(matches!(
            policy.select_worker_sampled(&workers, &info),
            Sampled::Scan
        ));
    }
}

#[test]
fn pool_table_places_ids_and_rejects_a_worker_swapped_in_at_the_position() {
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let indexer = setup_indexer_with_blocks("http://w3:8000", &[&[1, 2, 3, 4]]);
    let w3 = indexer.worker_id("http://w3:8000").unwrap();
    let built = Arc::new(WorkersTable::build(&workers, &indexer, liveness::now_ms()));
    assert!(built.describes(&workers, &indexer));
    assert!(built.rows.fresh(liveness::now_ms()));
    let table = PoolTable::Workers(Arc::clone(&built));
    assert_eq!(table.candidate(w3, &workers), Some(2));
    assert_eq!(built.rows.id_at, vec![None, None, Some(w3)]);
    assert_eq!(
        table.candidate(w3 + 100, &workers),
        None,
        "an id never interned"
    );
    let mut swapped = workers.clone();
    swapped[2] = make_workers(&["http://w3:8000"]).remove(0);
    assert_eq!(table.candidate(w3, &swapped), None);
    assert!(built.rows.warming.is_empty());
    assert!(!built.rows.fresh(liveness::now_ms() + POOL_TABLE_REFRESH_MS));
}

fn two_lists(held: [&[u32]; 8], busy: usize) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let policy = CacheAwarePolicy::with_config(test_config());
    let urls: Vec<String> = (0..8).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    policy.init_workers(&workers);
    let mut queued = [0; 8];
    queued[busy] = 1_000;
    update_expected_wait_loads(&policy, &workers, &queued);
    let indexer = Arc::new(KvIndex::chain());
    for (i, url) in urls.iter().enumerate() {
        let id = indexer.intern_worker(url).unwrap();
        if !held[i].is_empty() {
            store_blocks(&indexer, id, held[i], 4, (i as u64 + 1) * 1_000_000);
        }
    }
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));
    (policy, workers)
}

#[test]
fn a_second_list_at_the_first_lists_address_keeps_its_own_holder() {
    let first: Vec<u32> = (1..=16).collect();
    let second: Vec<u32> = (101..=116).collect();
    let mut held: [&[u32]; 8] = [&[]; 8];
    held[1] = &first;
    held[6] = &second;
    let (policy, workers) = two_lists(held, 6);
    let mut list: Vec<Arc<dyn Worker>> = workers[..4].to_vec();
    assert_eq!(route_tokens(&policy, &list, &first), 1);
    list.clone_from_slice(&workers[4..]);
    assert_eq!(
        route_tokens(&policy, &list, &second),
        2,
        "the second list's holder, at its own position"
    );
}

#[test]
fn a_second_models_pool_at_the_first_models_address_keeps_its_own_holder() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let pool = |model: &str| -> Vec<Arc<dyn Worker>> {
        (0..4)
            .map(|i| ready_worker(&format!("http://{model}{i}:8000"), model))
            .collect()
    };
    let (a, b) = (pool("a"), pool("b"));
    let prompt: Vec<u32> = (1..=16).collect();
    let monitor = Arc::new(KvEventMonitor::new());
    let both: Vec<Arc<dyn Worker>> = a.iter().chain(&b).cloned().collect();
    policy.init_workers(&both);
    update_expected_wait_loads(&policy, &both, &[0, 0, 0, 0, 0, 1_000, 0, 0]);
    for (model, workers, order) in [("a", &a, [0, 1, 2, 3]), ("b", &b, [3, 2, 1, 0])] {
        let indexer = Arc::new(KvIndex::chain());
        for i in order {
            let id = indexer.intern_worker(workers[i].url()).unwrap();
            if i == 1 {
                store_blocks(&indexer, id, &prompt, 4, 1_000_000);
            }
        }
        monitor.indexers.insert(model.to_string(), indexer);
    }
    policy.set_kv_event_monitor(Some(monitor));
    let mut list = a.clone();
    assert_eq!(route_tokens(&policy, &list, &prompt), 1);
    list.clone_from_slice(&b);
    assert_eq!(
        route_tokens(&policy, &list, &prompt),
        1,
        "the second model's holder, by its own index"
    );
}

#[test]
fn a_second_list_at_the_first_lists_address_reads_its_own_warm_up_facts() {
    let cached: Vec<Vec<u32>> = (0..8u32)
        .map(|i| (0..4_400).map(|t| (i + 1) * 100_000 + t).collect())
        .collect();
    let mut held: [&[u32]; 8] = [&[]; 8];
    for (i, tokens) in cached.iter().enumerate() {
        if i != 6 {
            held[i] = tokens;
        }
    }
    let (policy, workers) = two_lists(held, 6);
    let novel = |turn: u32| -> Vec<u32> { (0..16).map(|t| 90_000_000 + turn * 16 + t).collect() };
    let mut list: Vec<Arc<dyn Worker>> = workers[..4].to_vec();
    route_tokens(&policy, &list, &novel(0));
    assert_eq!(policy.warmup_misses.load(Ordering::Relaxed), 0);
    list.clone_from_slice(&workers[4..]);
    assert_eq!(
        route_tokens(&policy, &list, &novel(1)),
        2,
        "the emptied worker of the second list takes the slice's miss"
    );
}

#[test]
fn a_pool_table_describes_its_own_workers_at_any_address() {
    let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
    let indexer = setup_indexer_with_blocks("http://w3:8000", &[&[1, 2, 3, 4]]);
    let weak_handles = Arc::weak_count(&workers[1]);
    let table = WorkersTable::build(&workers, &indexer, liveness::now_ms());
    let copy = workers.clone();
    assert!(
        table.describes(&copy, &indexer),
        "the same workers in another buffer"
    );
    let mut other = workers.clone();
    other[1] = make_workers(&["http://w2:8000"]).remove(0);
    assert!(
        !table.describes(&other, &indexer),
        "another worker at one position"
    );
    assert!(!table.describes(&workers[..2], &indexer), "a shorter list");
    let mut buffer = workers.clone();
    let address = buffer.as_ptr();
    buffer.clone_from_slice(&other);
    assert_eq!(buffer.as_ptr(), address);
    assert!(!table.describes(&buffer, &indexer));
    let another = setup_indexer_with_blocks("http://w3:8000", &[&[1, 2, 3, 4]]);
    assert!(
        !table.describes(&copy, &another),
        "the same workers under another index"
    );
    assert_eq!(Arc::strong_count(&indexer), 1);
    assert_eq!(Arc::weak_count(&indexer), 1);
    assert_eq!(Arc::weak_count(&workers[1]), weak_handles + 1);
    let second = Arc::downgrade(&workers[1]);
    drop((workers, copy));
    assert!(
        second.upgrade().is_none(),
        "the table keeps no worker alive"
    );
    assert!(!table.describes(&other, &indexer));
    drop(second);
    let mut after = other.clone();
    after[1] = make_workers(&["http://w2:8000"]).remove(0);
    assert!(
        !table.describes(&after, &indexer),
        "a worker made after the drop"
    );
}

fn mixed_primaries() -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>, [Vec<u32>; 2]) {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers: Vec<Arc<dyn Worker>> = ["a", "b", "a", "b"]
        .iter()
        .enumerate()
        .map(|(i, model)| ready_worker(&format!("http://w{i}:8000"), model))
        .collect();
    policy.init_workers(&workers);
    update_expected_wait_loads(&policy, &workers, &[0, 0, 0, 1_000]);
    let prompts: [Vec<u32>; 2] = [(1..=16).collect(), (101..=116).collect()];
    let monitor = Arc::new(KvEventMonitor::new());
    for (model, members, holder, prompt) in
        [("a", [0, 2], 0, &prompts[0]), ("b", [1, 3], 3, &prompts[1])]
    {
        let indexer = Arc::new(KvIndex::chain());
        for i in members {
            let id = indexer.intern_worker(workers[i].url()).unwrap();
            if i == holder {
                store_blocks(&indexer, id, prompt, 4, 1_000_000);
            }
        }
        monitor.indexers.insert(model.to_string(), indexer);
    }
    policy.set_kv_event_monitor(Some(monitor));
    (policy, workers, prompts)
}

#[test]
fn a_list_whose_first_worker_fails_reads_the_next_index() {
    let (policy, workers, prompts) = mixed_primaries();
    assert_eq!(route_tokens(&policy, &workers, &prompts[0]), 0);
    workers[0].set_status(WorkerStatus::NotReady);
    assert_eq!(
        route_tokens(&policy, &workers, &prompts[1]),
        3,
        "the second index's holder, by its own ids"
    );
}

#[test]
fn a_second_slice_of_the_same_workers_reads_its_own_index() {
    let (policy, workers, prompts) = mixed_primaries();
    let first = workers.clone();
    assert_eq!(route_tokens(&policy, &first, &prompts[0]), 0);
    workers[0].set_status(WorkerStatus::NotReady);
    let second = workers.clone();
    assert_eq!(
        route_tokens(&policy, &second, &prompts[1]),
        3,
        "the second index's holder, by its own ids"
    );
}

#[test]
fn a_build_for_a_new_list_leaves_a_running_rebuild_its_flag() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let name = NamedList {
        list: &list,
        positions: None,
    };
    let indexer = Arc::new(KvIndex::chain());
    let now = liveness::now_ms();
    for named in [None, Some(&name)] {
        policy.pool_table_building.store(true, Ordering::Release);
        policy.pool_table(&workers, named, &indexer, now);
        assert!(
            policy.pool_table_building.load(Ordering::Acquire),
            "a first build is no rebuild"
        );
        policy.pool_table_building.store(false, Ordering::Release);
        policy.pool_table(&workers, named, &indexer, now + POOL_TABLE_REFRESH_MS);
        assert!(!policy.pool_table_building.load(Ordering::Acquire));
    }
    assert_eq!(policy.pool_tables.load().len(), 1);
    assert_eq!(policy.named_tables.load().len(), 1);
}

#[test]
fn a_list_has_one_kept_table_and_the_ninth_list_takes_the_oldest_place() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let urls: Vec<String> = (0..8).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    let indexer = Arc::new(KvIndex::chain());
    let now = liveness::now_ms();
    let first = policy.workers_table(&workers[..4], &indexer, now);
    let copy = workers[..4].to_vec();
    assert!(
        Arc::ptr_eq(&first, &policy.workers_table(&copy, &indexer, now)),
        "the same list in another buffer reads the kept table"
    );
    let rebuilt = policy.workers_table(&copy, &indexer, now + POOL_TABLE_REFRESH_MS);
    assert!(!Arc::ptr_eq(&first, &rebuilt), "rebuilt past the period");
    assert_eq!(
        policy.pool_tables.load().len(),
        1,
        "in the stale one's place"
    );
    let another = Arc::new(KvIndex::chain());
    let under_another = policy.workers_table(&copy, &another, now + POOL_TABLE_REFRESH_MS);
    assert!(!Arc::ptr_eq(&rebuilt, &under_another));
    assert_eq!(policy.pool_tables.load().len(), 2);
    for (i, worker) in workers.iter().enumerate() {
        let list = [Arc::clone(worker)];
        policy.workers_table(&list, &indexer, now + POOL_TABLE_REFRESH_MS + 1 + i as u64);
    }
    let kept = policy.pool_tables.load();
    assert_eq!(kept.len(), POOL_TABLES_KEPT);
    assert!(
        kept.iter().all(|table| !table.describes(&copy, &indexer)),
        "the oldest table went"
    );
}

fn route_named(
    policy: &CacheAwarePolicy,
    list: &Arc<[Arc<dyn Worker>]>,
    positions: &[usize],
    tokens: &[u32],
) -> usize {
    let workers: Vec<Arc<dyn Worker>> = positions.iter().map(|&at| Arc::clone(&list[at])).collect();
    policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(tokens),
                named: Some(NamedList {
                    list,
                    positions: Some(positions),
                }),
                ..Default::default()
            },
        )
        .unwrap()
}

#[test]
fn a_named_list_has_one_table_whatever_part_of_it_is_open() {
    let HolderFleet {
        policy,
        workers,
        heads,
        ..
    } = fleet_with_holders(8);
    update_expected_wait_loads(&policy, &workers, &[0, 0, 0, 0, 0, 1_000, 0, 0]);
    let list: Arc<[Arc<dyn Worker>]> = workers.into();
    for positions in [&[0, 1, 2][..], &[0, 3, 5, 7], &[0]] {
        assert_eq!(
            route_named(&policy, &list, positions, &heads[0]),
            0,
            "the holder among {positions:?}"
        );
    }
    assert_eq!(
        route_named(&policy, &list, &[2, 5, 7], &heads[5]),
        1,
        "the holder's place among the candidates, not its row"
    );
    assert_eq!(
        policy.named_tables.load().len(),
        1,
        "one table for the list"
    );
    assert!(
        policy.pool_tables.load().is_empty(),
        "and none by the workers of an open set"
    );
}

#[test]
fn a_holder_outside_the_open_set_is_skipped_not_misplaced() {
    let HolderFleet {
        policy,
        workers,
        heads,
        ..
    } = fleet_with_holders(8);
    update_expected_wait_loads(&policy, &workers, &[0, 1_000, 0, 0, 0, 0, 0, 0]);
    let list: Arc<[Arc<dyn Worker>]> = workers.into();
    assert_eq!(
        route_named(&policy, &list, &[0, 1, 2], &heads[1]),
        1,
        "the queued holder keeps its request while it is open"
    );
    let picked = route_named(&policy, &list, &[1, 2, 3], &heads[0]);
    assert_ne!(
        picked, 0,
        "row 0 is closed: the worker at candidate 0 is not its holder"
    );
    assert_eq!(
        policy.misplaced.load(Ordering::Relaxed),
        0,
        "a closed holder is no mismatch: nothing is counted"
    );
}

#[test]
fn positions_that_do_not_match_their_workers_lose_the_holder_and_are_counted() {
    let HolderFleet {
        policy,
        workers,
        indexer,
        heads,
    } = fleet_with_holders(8);
    update_expected_wait_loads(&policy, &workers, &[0, 10_000, 0, 0, 0, 0, 0, 0]);
    let list: Arc<[Arc<dyn Worker>]> = workers.into();
    let candidates = list[1..4].to_vec();
    let picked = policy
        .select_worker(
            &candidates,
            &SelectWorkerInfo {
                tokens: Some(&heads[0]),
                named: Some(NamedList {
                    list: &list,
                    positions: Some(&[0, 1, 2]),
                }),
                ..Default::default()
            },
        )
        .unwrap();
    assert_ne!(
        picked, 0,
        "the queued worker at candidate 0 is not the holder"
    );
    assert_eq!(policy.named_tables.load().len(), 1);
    assert_eq!(
        policy.misplaced.load(Ordering::Relaxed),
        1,
        "the lost holder is read and counted once"
    );
    policy.named_table(&list, &indexer, liveness::now_ms() + POOL_TABLE_REFRESH_MS);
    assert_eq!(policy.misplaced.load(Ordering::Relaxed), 0);
}

#[test]
fn the_warm_up_reads_the_level_of_the_pool_not_of_the_open_workers() {
    let request = |heads: &[Vec<u32>], i: usize| -> Vec<u32> {
        let mut tokens = heads[0].clone();
        tokens.extend((0..16).map(|t| 90_000_000 + i as u32 * 16 + t));
        tokens
    };
    let open = [0usize, 4, 5, 6];

    let HolderFleet {
        policy,
        workers,
        heads,
        ..
    } = fleet_with_holders(4);
    workers[0].increment_load();
    let candidates: Vec<Arc<dyn Worker>> =
        open.iter().map(|&at| Arc::clone(&workers[at])).collect();
    for i in 0..32 {
        assert_eq!(
            route_tokens(&policy, &candidates, &request(&heads, i)),
            0,
            "no thin worker against a level of nothing"
        );
    }

    let HolderFleet {
        policy,
        workers,
        indexer,
        heads,
    } = fleet_with_holders(4);
    workers[0].increment_load();
    let list: Arc<[Arc<dyn Worker>]> = workers.into();
    let diverted = (0..32)
        .map(|i| route_named(&policy, &list, &open, &request(&heads, i)))
        .filter(|&candidate| candidate != 0)
        .count();
    assert!(diverted >= 1, "a hit goes to a new worker: {diverted}");
    let table = policy.named_table(&list, &indexer, liveness::now_ms());
    assert_eq!(table.rows.fleet_level, 1_100);
    assert_eq!(
        table.rows.thin,
        vec![4, 5, 6, 7],
        "the pool's thin workers, open or not"
    );
    let miss: Vec<u32> = (0..64).map(|t| 95_000_000 + t).collect();
    assert_eq!(policy.warmup_misses.load(Ordering::Relaxed), 0);
    assert_ne!(
        route_named(&policy, &list, &open, &miss),
        0,
        "a miss goes to a new worker"
    );
    assert_eq!(
        policy.warmup_misses.load(Ordering::Relaxed),
        1,
        "through the warm-up slice"
    );
}

#[test]
fn a_named_table_lives_as_long_as_its_list() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let indexer = Arc::new(KvIndex::chain());
    let now = liveness::now_ms();
    let named = |list: &Arc<[Arc<dyn Worker>]>, indexer: &Arc<KvIndex>| {
        policy.named_table(list, indexer, now)
    };
    let mut lists: Vec<Arc<[Arc<dyn Worker>]>> = (0..9)
        .map(|i| make_workers(&[format!("http://w{i}:8000").as_str()]).into())
        .collect();
    let tables: Vec<Arc<NamedTable>> = lists.iter().map(|list| named(list, &indexer)).collect();
    assert_eq!(policy.named_tables.load().len(), 9);
    assert!(policy.pool_tables.load().is_empty());
    for (list, table) in lists.iter().zip(&tables) {
        assert!(
            Arc::ptr_eq(table, &named(list, &indexer)),
            "each list reads its own table"
        );
    }
    let another = Arc::new(KvIndex::chain());
    assert!(!Arc::ptr_eq(&tables[0], &named(&lists[0], &another)));
    assert_eq!(policy.named_tables.load().len(), 10);
    assert_eq!(Arc::strong_count(&lists[8]), 1);
    assert_eq!(Arc::strong_count(&another), 1);
    drop(tables);
    drop(lists.pop());
    drop(another);
    let fresh: Arc<[Arc<dyn Worker>]> = make_workers(&["http://w9:8000"]).into();
    named(&fresh, &indexer);
    assert_eq!(
        policy.named_tables.load().len(),
        9,
        "eight live lists and the new one"
    );
}

#[test]
fn a_stale_table_is_rebuilt_by_one_decision_while_the_others_read_it() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let indexer = Arc::new(KvIndex::chain());
    let now = liveness::now_ms();
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let list: Arc<[Arc<dyn Worker>]> = workers.clone().into();
    let name = NamedList {
        list: &list,
        positions: None,
    };
    for named in [None, Some(&name)] {
        let first = policy.pool_table(&workers, named, &indexer, now);
        policy.pool_table_building.store(true, Ordering::Release);
        let read = policy.pool_table(&workers, named, &indexer, now + POOL_TABLE_REFRESH_MS);
        assert!(
            std::ptr::eq(first.rows(), read.rows()),
            "the stale table serves while it is rebuilt"
        );
        policy.pool_table_building.store(false, Ordering::Release);
        let rebuilt = policy.pool_table(&workers, named, &indexer, now + POOL_TABLE_REFRESH_MS);
        assert!(
            !std::ptr::eq(first.rows(), rebuilt.rows()),
            "the next one rebuilds it"
        );
        assert!(
            !policy.pool_table_building.load(Ordering::Acquire),
            "and gives the flag back"
        );
    }
    assert_eq!(policy.pool_tables.load().len(), 1);
    assert_eq!(policy.named_tables.load().len(), 1);
}

struct IdHandOver {
    policy: CacheAwarePolicy,
    workers: Vec<Arc<dyn Worker>>,
    indexer: Arc<KvIndex>,
    prompt: Vec<u32>,
    request: Vec<u32>,
    first: u32,
}

impl IdHandOver {
    fn new() -> (Self, WorkerBlocks) {
        let workers = make_workers(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let policy = CacheAwarePolicy::with_config(test_config());
        policy.init_workers(&workers);
        update_expected_wait_loads(&policy, &workers, &[0, 0, 0]);
        let indexer = Arc::new(KvIndex::chain());
        let first = indexer.intern_worker(workers[0].url()).unwrap();
        indexer.intern_worker(workers[1].url()).unwrap();
        let prompt: Vec<u32> = (0..4_400u32).map(|i| 100_000 + i).collect();
        let held = Self::store(&indexer, first, &prompt, 1_000_000);
        let monitor = Arc::new(KvEventMonitor::new());
        monitor
            .indexers
            .insert("unknown".to_string(), Arc::clone(&indexer));
        policy.set_kv_event_monitor(Some(monitor));
        let mut request: Vec<u32> = prompt[..240].to_vec();
        request.extend(90_000..90_016);
        let case = Self {
            policy,
            workers,
            indexer,
            prompt,
            request,
            first,
        };
        (case, held)
    }

    fn store(indexer: &KvIndex, id: u32, prompt: &[u32], seq_base: u64) -> WorkerBlocks {
        let blocks: Vec<StoredBlock> = prompt
            .chunks(4)
            .enumerate()
            .map(|(i, chunk)| StoredBlock {
                seq_hash: SequenceHash(seq_base + i as u64),
                content_hash: compute_content_hash(chunk),
            })
            .collect();
        let mut held = WorkerBlocks::default();
        indexer.apply_stored(id, &blocks, None, &mut held).unwrap();
        held
    }

    fn hand_on(&self, held: WorkerBlocks) -> u32 {
        self.indexer.remove_worker(self.first, held);
        let second = self.indexer.intern_worker(self.workers[2].url()).unwrap();
        Self::store(&self.indexer, second, &self.prompt, 2_000_000);
        second
    }
}

#[test]
fn an_id_handed_on_inside_the_rows_period_names_its_new_worker() {
    let (case, held) = IdHandOver::new();
    let before = route_tokens(&case.policy, &case.workers, &case.request);
    let second = case.hand_on(held);
    assert_eq!(case.first, second, "the id changed hands");
    let inside = route_tokens(&case.policy, &case.workers, &case.request);
    assert_eq!((before, inside), (0, 2));
}

#[test]
fn a_lookup_behind_a_handed_on_id_names_nobody_through_the_standing_rows() {
    let (case, held) = IdHandOver::new();
    let hashes = compute_request_content_hashes(&case.request, 4);
    let holders = |table: &PoolTable<'_>| -> Vec<usize> {
        CacheAwarePolicy::overlap_holders(
            &case.workers,
            &hashes,
            table,
            &case.indexer,
            4,
            Gather::All { cap: None },
            &SelectWorkerInfo::default(),
        )
        .iter()
        .map(|candidate| candidate.idx)
        .collect()
    };
    let table = case
        .policy
        .pool_table(&case.workers, None, &case.indexer, liveness::now_ms());
    assert_eq!(holders(&table), [0]);
    let second = case.hand_on(held);
    assert_eq!(case.first, second, "the id changed hands");
    assert!(
        holders(&table).is_empty(),
        "the standing rows name no holder by an id that changed hands"
    );
}

struct ThinThird {
    policy: CacheAwarePolicy,
    workers: Vec<Arc<dyn Worker>>,
    indexer: Arc<KvIndex>,
    third: u32,
}

impl ThinThird {
    const LEVEL: u32 = 1_100;
    const THIN: u32 = 100;

    fn new() -> (Self, WorkerBlocks) {
        let workers = make_workers(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let policy = CacheAwarePolicy::with_config(test_config());
        policy.init_workers(&workers);
        update_expected_wait_loads(&policy, &workers, &[0, 0, 0]);
        let indexer = Arc::new(KvIndex::chain());
        let ids: Vec<u32> = workers
            .iter()
            .map(|worker| indexer.intern_worker(worker.url()).unwrap())
            .collect();
        Self::fill(&indexer, ids[0], Self::LEVEL, 100_000);
        Self::fill(&indexer, ids[1], Self::LEVEL, 200_000);
        let held = Self::fill(&indexer, ids[2], Self::THIN, 300_000);
        let case = Self {
            policy,
            workers,
            indexer,
            third: ids[2],
        };
        (case, held)
    }

    fn fill(indexer: &KvIndex, id: u32, blocks: u32, base: u32) -> WorkerBlocks {
        let tokens: Vec<u32> = (base..base + 4 * blocks).collect();
        IdHandOver::store(indexer, id, &tokens, u64::from(base) * 10)
    }

    fn hand_on(&self, held: WorkerBlocks) {
        self.indexer.remove_worker(self.third, held);
        let taker = self.indexer.intern_worker("http://w9:8000").unwrap();
        assert_eq!(taker, self.third, "the id changed hands");
    }
}

#[test]
fn the_slice_through_standing_rows_books_no_count_of_a_handed_on_id() {
    let (case, held) = ThinThird::new();
    let thin = ThinThird::THIN as usize;
    let table = case
        .policy
        .pool_table(&case.workers, None, &case.indexer, liveness::now_ms());
    let grown_before = case.workers[2].warmup_growth(thin);
    case.hand_on(held);
    let slice = case.policy.warmup_slice(
        &case.workers,
        &table,
        &case.indexer,
        &SelectWorkerInfo::default(),
        SpillPoolContext::dark(0.0),
    );
    let grown_behind = case.workers[2].warmup_growth(thin);
    assert_eq!(
        (grown_before, grown_behind),
        (0, 0),
        "worker 2's baseline stays the count of its own blocks"
    );
    assert_eq!(
        slice, None,
        "the standing rows slice nothing by an id that changed hands"
    );
}

#[test]
fn the_diversion_through_standing_rows_reads_no_count_of_a_handed_on_id() {
    let (case, held) = ThinThird::new();
    let table = case
        .policy
        .pool_table(&case.workers, None, &case.indexer, liveness::now_ms());
    case.hand_on(held);
    let again = case.indexer.intern_worker(case.workers[2].url()).unwrap();
    assert_ne!(again, case.third, "worker 2 came back under another id");
    ThinThird::fill(&case.indexer, again, ThinThird::LEVEL, 900_000);
    let diverted: Vec<usize> = (0..liveness::warmup().divert_every)
        .filter_map(|_| {
            case.policy.warmup_divert(
                &case.workers,
                &table,
                &case.indexer,
                &SelectWorkerInfo::default(),
                &[],
                0.0,
            )
        })
        .collect();
    assert!(
        diverted.is_empty(),
        "the standing rows divert no hit by an id that changed hands: {diverted:?}"
    );
}

fn shared_prefix_pool(
    count: usize,
    deep: usize,
    config: CacheAwareConfig,
) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let urls: Vec<String> = (0..count).map(|i| format!("http://w{i}:8000")).collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    let indexer = Arc::new(KvIndex::chain());
    for (i, url) in urls.iter().enumerate() {
        let id = indexer.intern_worker(url).unwrap();
        let mut wb = WorkerBlocks::default();
        let mut blocks = vec![StoredBlock {
            seq_hash: SequenceHash(1),
            content_hash: compute_content_hash(&[1, 2, 3, 4]),
        }];
        if i == deep {
            blocks.push(StoredBlock {
                seq_hash: SequenceHash(2),
                content_hash: compute_content_hash(&[5, 6, 7, 8]),
            });
        }
        indexer.apply_stored(id, &blocks, None, &mut wb).unwrap();
    }
    let policy = CacheAwarePolicy::with_config(config);
    policy.init_workers(&workers);
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    monitor.set_block_size("unknown", 4);
    policy.set_kv_event_monitor(Some(monitor));
    (policy, workers)
}

#[test]
fn the_default_decision_takes_the_deepest_holder_among_a_fleet_sharing_the_head() {
    let (policy, workers) = shared_prefix_pool(64, 50, test_config());
    for _ in 0..4 {
        let idx = policy
            .select_worker(&workers, &tokens_info(&[1, 2, 3, 4, 5, 6, 7, 8]))
            .unwrap();
        assert_eq!(idx, 50);
    }
    workers[50].set_status(WorkerStatus::NotReady);
    let idx = policy
        .select_worker(&workers, &tokens_info(&[1, 2, 3, 4, 5, 6, 7, 8]))
        .unwrap();
    assert_ne!(idx, 50);
    assert!(workers[idx].is_healthy());
}

#[test]
fn a_fleet_wide_tie_is_drawn_from_not_scored_whole() {
    let (policy, workers) = shared_prefix_pool(64, 50, test_config());
    let mut picked = HashSet::new();
    for _ in 0..200 {
        let idx = policy
            .select_worker(&workers, &tokens_info(&[1, 2, 3, 4]))
            .unwrap();
        picked.insert(idx);
        policy.on_request_complete(workers[idx].url());
    }
    assert!(
        picked.len() > 2 * FLEET_SAMPLE,
        "200 decisions on a head every worker holds reached {} workers",
        picked.len()
    );
}

#[test]
fn merge_rows_unions_the_eligible_sample_with_the_holders_in_slice_order() {
    let candidates: Vec<OverlapCandidate> = [3usize, 7, 20]
        .iter()
        .map(|&idx| OverlapCandidate {
            idx,
            raw_score: 1.0,
            effective_score: 1.0,
            group_cap: None,
        })
        .collect();
    assert_eq!(
        CacheAwarePolicy::merge_rows(&[1, 3, 9, 30], &candidates),
        vec![1, 3, 7, 9, 20, 30]
    );
    assert_eq!(
        CacheAwarePolicy::merge_rows(&[], &candidates),
        vec![3, 7, 20]
    );
    assert_eq!(CacheAwarePolicy::merge_rows(&[2, 4], &[]), vec![2, 4]);
}

#[test]
fn prefill_miss_uses_input_capacity_without_generation_rate_bias() {
    for (less_rate, more_rate, expected) in [
        (None, None, 0),
        (Some(4_000.0), Some(4_000.0), 0),
        (Some(4_000.0), Some(40_000.0), 1),
        (None, Some(40_000.0), 0),
        (Some(40_000.0), None, 0),
    ] {
        for generated in [0.0, 0.5, 10_000.0] {
            let policy = CacheAwarePolicy::with_config(test_config());
            let workers: Vec<Arc<dyn Worker>> = ["http://p1:8000", "http://p2:8000"]
                .into_iter()
                .map(|url| worker_of(url, WorkerType::Prefill))
                .collect();
            policy.init_workers(&workers);
            let mut less_work = expected_wait_load(2_000, 0.0, generated);
            let mut more_work = expected_wait_load(4_000, 0.0, 2_000.0);
            less_work.loads[0].prefill_throughput = less_rate;
            more_work.loads[0].prefill_throughput = more_rate;
            let feed = TestFeed::attached_to(|rx| policy.load_scorer.set_load_receiver(rx));
            feed.publish(&HashMap::from([
                (workers[0].url().to_string(), less_work),
                (workers[1].url().to_string(), more_work),
            ]));
            assert_eq!(
                route_text(&policy, &workers, "new prefill prompt"),
                Some(expected)
            );
        }
    }
}

fn backend_queue_load(running: i32, waiting: i32, waiting_uncached: i32) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: waiting_uncached,
            gen_throughput: 1_000.0,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn backend_queue_load_at(
    running: i32,
    waiting: i32,
    waiting_uncached: i32,
    at: Instant,
) -> WorkerLoadResponse {
    let mut load = backend_queue_load(running, waiting, waiting_uncached);
    load.sampled_at = Some(at);
    load
}

fn rank_row(
    worker: Option<&str>,
    dp_rank: i32,
    running: i32,
    waiting: i32,
    waiting_uncached: i32,
    at: Instant,
) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        worker: worker.map(str::to_string),
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        num_waiting_uncached_tokens: waiting_uncached,
        sampled_at: Some(at),
        ..Default::default()
    }
}

fn dp_report(
    dp_rank_count: i32,
    sampled_at: Instant,
    loads: Vec<SchedulerLoadSnapshot>,
) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count,
        sampled_at: Some(sampled_at),
        loads,
        ..Default::default()
    }
}

struct SpillFixture {
    policy: CacheAwarePolicy,
    workers: Vec<Arc<dyn Worker>>,
    feed: TestFeed,
    prompt: Vec<u32>,
    role: WorkerRole,
}

impl SpillFixture {
    fn new(count: usize, role: WorkerRole, cached_len: usize, tail_len: usize) -> Self {
        Self::with_config(count, role, cached_len, tail_len, launcher_defaults())
    }

    fn with_config(
        count: usize,
        role: WorkerRole,
        cached_len: usize,
        tail_len: usize,
        config: CacheAwareConfig,
    ) -> Self {
        let worker_type = match role {
            WorkerRole::Single => WorkerType::Regular,
            WorkerRole::Prefill => WorkerType::Prefill,
            WorkerRole::Decode => WorkerType::Decode,
        };
        let workers: Vec<Arc<dyn Worker>> = (0..count)
            .map(|i| worker_of(&format!("http://p{i}:8000"), worker_type))
            .collect();
        let policy = CacheAwarePolicy::with_config(config);
        let cached: Vec<u32> = (0..cached_len as u32).collect();
        seed_token_tenants(&policy, &workers, &cached, &[workers[0].url()]);
        let mut prompt = cached;
        prompt.extend(100_000..100_000 + tail_len as u32);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        Self {
            policy,
            workers,
            feed,
            prompt,
            role,
        }
    }

    fn sampled_event_pool(count: usize, prompt_len: usize) -> Self {
        let workers: Vec<Arc<dyn Worker>> = (0..count)
            .map(|i| worker_of(&format!("http://p{i}:8000"), WorkerType::Prefill))
            .collect();
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            block_size: 16,
            ..launcher_defaults()
        });
        let prompt: Vec<u32> = (0..prompt_len as u32).collect();
        let monitor = Arc::new(KvEventMonitor::new());
        let indexer = Arc::new(KvIndex::chain());
        let holder = indexer.intern_worker(workers[0].url()).unwrap();
        store_blocks(&indexer, holder, &prompt, 16, 1);
        monitor.indexers.insert(
            normalize_model_key(workers[0].model_id()).to_string(),
            indexer,
        );
        policy.set_kv_event_monitor(Some(monitor));
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        Self {
            policy,
            workers,
            feed,
            prompt,
            role: WorkerRole::Prefill,
        }
    }

    fn info(&self) -> SelectWorkerInfo<'_> {
        SelectWorkerInfo {
            tokens: Some(&self.prompt),
            role: self.role,
            ..Default::default()
        }
    }

    fn select(&self) -> Option<usize> {
        self.policy.select_worker(&self.workers, &self.info())
    }

    fn add_load(&self, idx: usize, count: usize) {
        for _ in 0..count {
            self.workers[idx].increment_load();
        }
    }

    fn load_map(
        &self,
        base: Option<WorkerLoadResponse>,
        overrides: &[(usize, WorkerLoadResponse)],
    ) -> HashMap<String, WorkerLoadResponse> {
        let mut map: HashMap<String, WorkerLoadResponse> = match base {
            Some(default) => self
                .workers
                .iter()
                .map(|w| (w.url().to_string(), default.clone()))
                .collect(),
            None => HashMap::new(),
        };
        for (idx, load) in overrides {
            map.insert(self.workers[*idx].url().to_string(), load.clone());
        }
        map
    }

    fn publish_all(&self, base: WorkerLoadResponse, overrides: &[(usize, WorkerLoadResponse)]) {
        self.feed.publish(&self.load_map(Some(base), overrides));
    }

    fn publish_only(&self, entries: &[(usize, WorkerLoadResponse)]) {
        self.feed.publish(&self.load_map(None, entries));
    }

    fn publish_all_with_workers(
        &self,
        base: WorkerLoadResponse,
        overrides: &[(usize, WorkerLoadResponse)],
    ) {
        self.feed
            .publish_with_workers(&self.workers, &self.load_map(Some(base), overrides));
    }
}

#[test]
fn backend_spill_gate_decisions() {
    type Load = (i32, i32, i32);
    let (prefill, decode, idle) = (WorkerRole::Prefill, WorkerRole::Decode, (0, 0, 0));

    let dark = SpillFixture::new(12, prefill, 256, 0);
    dark.add_load(0, 1);
    assert_eq!(dark.select(), Some(0), "empty snapshot stays on dark path");
    dark.policy.set_load_receiver(None);
    assert_eq!(
        dark.select(),
        Some(0),
        "unwired receiver stays on dark path"
    );

    let run = |n,
               role,
               (cached, tail),
               local: &[(usize, usize)],
               base: Load,
               over: &[(usize, Load)],
               spill,
               msg| {
        let fx = SpillFixture::new(n, role, cached, tail);
        for &(idx, delta) in local {
            fx.add_load(idx, delta);
        }
        let map: Vec<_> = over
            .iter()
            .map(|&(i, (r, w, t))| (i, backend_queue_load(r, w, t)))
            .collect();
        fx.publish_all(backend_queue_load(base.0, base.1, base.2), &map);
        let picked = fx.select().unwrap();
        assert_eq!(picked != 0, spill, "{msg}: got worker {picked}");
    };

    run(
        12,
        prefill,
        (256, 0),
        &[(0, 1)],
        idle,
        &[(0, (5, 0, 0)), (1, (1, 0, 0)), (2, (1, 0, 0))],
        true,
        "multi-replica reported concurrency spills despite diluted local load",
    );
    run(
        12,
        prefill,
        (4_096, 0),
        &[(0, 1)],
        idle,
        &[(0, (1, 0, 0))],
        false,
        "no waiting queue below count floor holds affinity",
    );
    run(
        12,
        prefill,
        (4_096, 0),
        &[(0, 1)],
        idle,
        &[(0, (1, 1, 32_768))],
        true,
        "heavy waiting uncached tokens spill below four-request count floor",
    );
    run(
        4,
        prefill,
        (512, 0),
        &[],
        idle,
        &[(0, (1, 1, 0))],
        false,
        "reqs-only backend holds at one waiting request floor",
    );
    run(
        4,
        prefill,
        (512, 0),
        &[],
        idle,
        &[(0, (1, 2, 0))],
        true,
        "reqs-only backend spills past one waiting request",
    );
    run(
        2,
        prefill,
        (65_536, 0),
        &[],
        idle,
        &[(0, (1, 1, 4_096))],
        false,
        "deep 64K cached prefix resists smaller 4K waiting queue",
    );
    run(
        2,
        prefill,
        (65_536, 0),
        &[],
        idle,
        &[(0, (1, 2, 131_072))],
        true,
        "128K waiting queue spills past 64K cached prefix",
    );
    run(
        4,
        prefill,
        (1_024, 0),
        &[],
        (2, 2, 32_768),
        &[],
        false,
        "uniformly queueing pool keeps cache affinity",
    );
    run(
        2,
        decode,
        (65_536, 0),
        &[],
        (4, 0, 0),
        &[(0, (4, 2, 0))],
        true,
        "decode pick spills on backend queue regardless of held prefix",
    );
    run(
        2,
        prefill,
        (256, 0),
        &[],
        idle,
        &[(0, (0, 0, 8_192))],
        true,
        "positive waiting_uncached_tokens with waiting_reqs=0 still spills",
    );
    run(
        12,
        prefill,
        (24_576, 1_024),
        &[],
        idle,
        &[(0, (1, 5, 5_120))],
        false,
        "agentic 24K cached prefix resists short-tail waiting burst",
    );
    run(
        12,
        prefill,
        (24_576, 1_024),
        &[],
        idle,
        &[(0, (1, 3, 32_768))],
        true,
        "agentic 24K cached prefix spills when queued tokens exceed prefix",
    );
}

#[test]
fn freshness_partial_ranks_and_rollups_govern_spill_baselines() {
    let now = Instant::now();
    let stale_at = now - Duration::from_secs(10);
    let backoff_at = now - Duration::from_secs(4);
    let idle = backend_queue_load_at(0, 0, 0, now);
    let check = |r: &WorkerLoadResponse| {
        fresh_rank_load(r, None, now, now, None, SPILL_REPORT_MAX_AGE, false)
    };

    let partial_idle_rollup = dp_report(
        1,
        now,
        vec![rank_row(Some("http://downstream-0:8000"), 0, 0, 0, 0, now)],
    );
    let mixed_rollup = dp_report(
        2,
        now,
        vec![
            rank_row(Some("http://downstream-a:8000"), 0, 1, 2, 0, now),
            rank_row(Some("http://downstream-b:8000"), 0, 0, 1, 1, now),
        ],
    );
    let single_worker_two_ranks = dp_report(
        2,
        now,
        vec![
            rank_row(None, 0, 1, 1, 0, now),
            rank_row(None, 1, 0, 1, 1, now),
        ],
    );

    assert_eq!(
        check(&WorkerLoadResponse::default()),
        None,
        "empty report must not fabricate zero-backlog floor"
    );
    assert!(
        !check(&partial_idle_rollup)
            .expect("rollup contributes lower-bound stats")
            .all_fresh,
        "rollup cannot confirm completeness"
    );
    assert_eq!(
        check(&mixed_rollup).expect("mixed rollup").queued_tokens,
        2 * u64::from(DEFAULT_MEAN_PREFILL_TOKENS) + 1
    );
    assert_eq!(
        check(&single_worker_two_ranks)
            .expect("two-rank report")
            .queued_tokens,
        1
    );

    let run = |count, entries: &[(usize, WorkerLoadResponse)], expect_spill, msg| {
        let fx = SpillFixture::new(count, WorkerRole::Prefill, 512, 0);
        fx.publish_only(entries);
        let picked = fx.select().unwrap();
        assert_eq!(picked != 0, expect_spill, "{msg}: got worker {picked}");
    };

    run(
        3,
        &[
            (0, backend_queue_load_at(1, 1, 8_192, now)),
            (1, backend_queue_load_at(1, 1, 8_192, now)),
        ],
        false,
        "missing peer report does not drop queue baseline to zero",
    );
    run(
        2,
        &[
            (0, backend_queue_load_at(2, 2, 16_384, stale_at)),
            (1, backend_queue_load_at(0, 0, 0, stale_at)),
        ],
        false,
        "stale reports older than 6s are ignored",
    );
    run(
        2,
        &[
            (0, backend_queue_load_at(2, 2, 16_384, now)),
            (1, backend_queue_load_at(0, 0, 0, backoff_at)),
        ],
        true,
        "idle peer within 5s heartbeat backoff stays eligible as spill baseline",
    );
    run(
        2,
        &[
            (0, backend_queue_load_at(32, 0, 0, now)),
            (1, backend_queue_load_at(32, 0, 0, stale_at)),
        ],
        false,
        "expired peer report does not drag down fresh-reporter mean",
    );
    run(
        2,
        &[
            (
                0,
                dp_report(
                    2,
                    now,
                    vec![
                        rank_row(None, 0, 0, 0, 0, now),
                        rank_row(None, 1, 4, 2, 32_768, stale_at),
                    ],
                ),
            ),
            (1, idle.clone()),
        ],
        false,
        "stale busy DP rank does not stay alive behind a fresh idle rank",
    );
    run(
        2,
        &[
            (
                0,
                dp_report(
                    2,
                    now,
                    vec![
                        rank_row(None, 0, 2, 2, 32_768, now),
                        rank_row(None, 1, 0, 0, 0, stale_at),
                    ],
                ),
            ),
            (1, idle.clone()),
        ],
        true,
        "fresh busy DP rank spills as lower bound despite stale sibling rank",
    );
    run(
        2,
        &[(0, mixed_rollup), (1, idle.clone())],
        true,
        "mixed multi-worker rollup spills when per-worker queue exceeds floor",
    );
    run(
        2,
        &[(0, single_worker_two_ranks), (1, idle)],
        false,
        "single-worker DP ranks keep affinity when summed tokens fit under floor",
    );
    run(
        2,
        &[
            (0, backend_queue_load_at(2, 2, 32_768, now)),
            (
                1,
                dp_report(
                    4,
                    now,
                    vec![
                        rank_row(None, 0, 0, 0, 0, now),
                        rank_row(None, 1, 0, 0, 0, now),
                    ],
                ),
            ),
        ],
        false,
        "partial DP peer omitting ranks does not set pool min_backlog to zero",
    );
    run(
        2,
        &[
            (0, backend_queue_load_at(0, 5, 5_000, now)),
            (1, partial_idle_rollup),
        ],
        false,
        "partial idle nested-gateway rollup never sets pool min_backlog to zero",
    );
}

#[test]
fn a_queued_holder_does_not_spill_onto_a_peer_hiding_in_transit_requests() {
    let fx = SpillFixture::new(2, WorkerRole::Prefill, 512, 0);
    fx.add_load(1, 4);
    fx.publish_all(
        backend_queue_load(0, 0, 0),
        &[(0, backend_queue_load(1, 1, 2_048))],
    );
    assert_eq!(
        fx.select(),
        Some(0),
        "a peer's unaccounted local in-flight work floors the pool backlog baseline"
    );
}

#[test]
fn sampled_large_pool_spill_gate_respects_fresh_peer_reports() {
    let fx = SpillFixture::sampled_event_pool(40, 1_024);

    fx.publish_only(&[(0, backend_queue_load(10, 2, 32_768))]);
    for _ in 0..8 {
        assert_eq!(
            fx.select(),
            Some(0),
            "a sample with no fresh peer reports must not spill holder onto unmeasured peers"
        );
    }

    fx.publish_all(backend_queue_load(0, 0, 0), &[]);
    assert_eq!(
        fx.select(),
        Some(0),
        "idle holder wins cache hit before queueing"
    );
    fx.publish_all(
        backend_queue_load(0, 0, 0),
        &[(0, backend_queue_load(1, 2, 32_768))],
    );
    assert!(
        fx.select().is_some_and(|idx| idx != 0),
        "sampled large pools must spill a queueing holder using backend load reports"
    );
}

#[test]
fn completed_post_sample_requests_do_not_inflate_effective_load_or_backlog() {
    let fx = SpillFixture::new(12, WorkerRole::Prefill, 512, 0);
    fx.add_load(0, 10);
    fx.publish_all_with_workers(backend_queue_load(10, 0, 0), &[]);
    for _ in 0..8 {
        let picked = fx.select().unwrap();
        assert_eq!(
            picked, 0,
            "completed post-sample requests must not spill a balanced holder"
        );
        fx.workers[picked].increment_load();
        fx.workers[picked].decrement_load();
    }
    assert_eq!(fx.select(), Some(0), "holder concurrency stayed 10");

    let burst = SpillFixture::new(12, WorkerRole::Prefill, 512, 0);
    burst.publish_all_with_workers(backend_queue_load(10, 0, 0), &[]);
    let spilled = (0..10).any(|_| {
        let picked = burst.select().unwrap();
        burst.workers[picked].increment_load();
        picked != 0
    });
    assert!(
        spilled,
        "active post-sample local growth must stack and spill before the next poll"
    );

    let pair = SpillFixture::new(2, WorkerRole::Prefill, 512, 0);
    pair.publish_all(
        backend_queue_load(0, 0, 0),
        &[(0, backend_queue_load(1, 1, 2_048))],
    );
    let big_prompt: Vec<u32> = (10_000..26_384).collect();
    let big_info = SelectWorkerInfo {
        tokens: Some(&big_prompt),
        role: WorkerRole::Prefill,
        ..Default::default()
    };
    assert_eq!(pair.policy.select_worker(&pair.workers, &big_info), Some(1));
    assert_eq!(
        pair.select(),
        Some(1),
        "a finished post-sample request on an idle peer must not block a queued holder from spilling"
    );
}

#[test]
fn delayed_report_completions_between_sample_and_publish_do_not_spill_balanced_holder() {
    let fx = SpillFixture::new(12, WorkerRole::Prefill, 512, 0);
    fx.workers[0].enable_load_timeline();
    fx.add_load(0, 10);
    std::thread::sleep(Duration::from_millis(2));
    let sampled_at = Instant::now();
    std::thread::sleep(Duration::from_millis(2));
    for _ in 0..10 {
        fx.workers[0].decrement_load();
    }

    fx.publish_all_with_workers(backend_queue_load_at(10, 0, 0, sampled_at), &[]);
    assert_eq!(
        fx.policy
            .active_load_snapshot()
            .and_then(|s| s.report_for_worker(&fx.workers[0]).map(|r| r.2)),
        Some(Some(10)),
        "reconciled baseline at sampled_at must be Some(10), not None"
    );
    fx.add_load(0, 10);
    assert_eq!(
        fx.select(),
        Some(0),
        "completions between sampled_at and publish followed by replacements must not double-count"
    );

    let positive_baseline = FreshRankLoad {
        running_reqs: 20,
        waiting_reqs: 0,
        queued_tokens: 0,
        local_at_sample: Some(10),
        all_fresh: true,
    };
    assert_eq!(positive_baseline.effective_load(10, 0.0), 20);
    assert_eq!(positive_baseline.effective_load(15, 0.0), 25);
}

#[test]
fn discounted_waiting_reqs_do_not_inflate_comparison_mean_for_overloaded_holder() {
    let fx12 = SpillFixture::new(12, WorkerRole::Prefill, 16_384, 512);
    fx12.publish_all(
        backend_queue_load(0, 0, 0),
        &[(0, backend_queue_load(5, 7, 3_584))],
    );
    assert!(
        fx12.select().is_some_and(|idx| idx != 0),
        "adding cached waiting requests to an overloaded holder must not shut off spilling"
    );

    let fx4 = SpillFixture::new(4, WorkerRole::Prefill, 16_384, 512);
    fx4.add_load(0, 7);
    fx4.publish_all_with_workers(
        backend_queue_load(0, 0, 0),
        &[(0, backend_queue_load(2, 20, 10_240))],
    );
    assert!(
        fx4.select().is_some_and(|idx| idx != 0),
        "multi-replica holder with local=7 above idle peers must still spill under deep-prefix protection"
    );

    let partial = FreshRankLoad {
        running_reqs: 1,
        waiting_reqs: 5,
        queued_tokens: 5_120,
        local_at_sample: None,
        all_fresh: false,
    };
    assert_eq!(partial.effective_load(0, 24_576.0), 6);
    assert_eq!(
        FreshRankLoad {
            all_fresh: true,
            ..partial
        }
        .effective_load(0, 24_576.0),
        1
    );

    let priced_fx =
        SpillFixture::with_config(12, WorkerRole::Prefill, 24_576, 1_024, priced_defaults());
    priced_fx.publish_all(
        backend_queue_load(0, 0, 0),
        &[(0, backend_queue_load(1, 5, 5_120))],
    );
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    assert_eq!(
        metrics::with_local_recorder(&recorder, || priced_fx.select()),
        Some(0)
    );
    assert!(
        !handle
            .render()
            .contains("smg_cache_aware_prefix_margin_held_total"),
        "deep-prefix waiting-request protection must not be counted as prefix_margin_held"
    );
}

#[test]
fn unsampled_holder_does_not_subtract_its_waiting_queue_from_sampled_peer_mean() {
    let policy = CacheAwarePolicy::with_config(launcher_defaults());
    let sampled: Vec<usize> = (0..16).collect();
    let spill = SpillPoolContext {
        loads: None,
        avg_local_load: 0.0,
        reported: Some(ReportedPoolSummary {
            avg_load: 6.0,
            count: 16,
            min_backlog: 0,
            all_reported: true,
        }),
        sampled_indices: Some(&sampled),
    };
    let holder_fresh = FreshRankLoad {
        running_reqs: 6,
        waiting_reqs: 96,
        queued_tokens: 12_288,
        local_at_sample: Some(0),
        all_fresh: true,
    };
    assert!(
        !policy.over_dual_count_gate(20, 0, Some(holder_fresh), spill, 16_384.0, 0.0),
        "an unsampled holder must not subtract its discounted waiting_reqs from peers' sampled mean"
    );
}

#[tokio::test]
async fn buffered_burst_stays_fresh_by_receipt_time_while_keeping_uncapped_sample_anchor() {
    use smg_worker::{
        common_proto::EngineLoad, identity::basic::ConnectionMode, test_support::LoadReaders,
    };

    use crate::routers::{
        common::snapshot::{WorkerMonitor, WorkerRegistry},
        grpc::backend_client::BasicWorkerBuilder,
    };

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://burst-fresh:9000")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("register");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));

    let received_at = Instant::now();
    let sent_by = received_at
        .checked_sub(Duration::from_secs(7))
        .expect("monotonic clock past 7s");
    let zero_age = EngineLoad {
        running_requests: 4,
        waiting_requests: 1,
        age_ms: 0,
        dp_rank_count: Some(1),
        dp_rank_mask: Some(1),
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &zero_age, received_at, sent_by);
    monitor.flush_pushed_for_test();

    let snap = monitor.load_snapshot();
    let (_, sampled_at, _) = snap.report_for_worker(&worker).expect("published");
    assert!(
        sampled_at <= sent_by,
        "dispatch accounting anchor must stay uncapped: sampled_at={sampled_at:?}, sent_by={sent_by:?}"
    );
    let fresh = fresh_rank_load_for(&snap, received_at, &worker, true).expect(
        "freshly received report in a 7s continuous burst must not fail SPILL_REPORT_MAX_AGE",
    );
    assert_eq!(fresh.running_reqs, 4);
    assert_eq!(fresh.waiting_reqs, 1);

    // A genuinely stale engine sample (age_ms > 6s) must still age out even when received now.
    let stale_engine = EngineLoad {
        running_requests: 2,
        age_ms: 7_000,
        dp_rank_count: Some(1),
        dp_rank_mask: Some(1),
        ..Default::default()
    };
    let later = received_at + Duration::from_millis(10);
    monitor.apply_pushed_load_sent_by(&worker, 0, &stale_engine, later, later);
    monitor.flush_pushed_for_test();
    assert!(
        fresh_rank_load_for(&monitor.load_snapshot(), later, &worker, true).is_none(),
        "genuinely 7s-old engine report must still fail SPILL_REPORT_MAX_AGE"
    );

    // Multi-rank: a fresh burst push on rank 0 must not mask a genuinely stale rank 1.
    let two_rank: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://burst-two-rank:9000")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry.register(Arc::clone(&two_rank)).expect("register");
    let rank0 = EngineLoad {
        running_requests: 3,
        age_ms: 0,
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b11),
        ..Default::default()
    };
    let rank1_old = EngineLoad {
        running_requests: 9,
        age_ms: 0,
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b11),
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&two_rank, 1, &rank1_old, sent_by, sent_by);
    monitor.apply_pushed_load_sent_by(&two_rank, 0, &rank0, received_at, sent_by);
    monitor.flush_pushed_for_test();
    let two_snap = monitor.load_snapshot();
    assert!(
        fresh_rank_load_for(&two_snap, received_at, &two_rank, true).is_none(),
        "require_complete must still reject a stale sibling rank"
    );
    let partial = fresh_rank_load_for(&two_snap, received_at, &two_rank, false)
        .expect("fresh rank 0 remains usable when require_complete is false");
    assert_eq!(partial.running_reqs, 3);
    assert!(!partial.all_fresh);
}

#[test]
fn messages_with_distinct_images_spread_across_workers_and_keep_affinity() {
    use std::collections::HashSet;

    use openai_protocol::{common::GenerationRequest, messages::CreateMessageRequest};
    use serde_json::json;

    let make = |messages: serde_json::Value| -> CreateMessageRequest {
        serde_json::from_value(json!({
            "model": "claude-sonnet-4-5-20250929",
            "max_tokens": 16,
            "messages": messages,
        }))
        .unwrap()
    };
    let img = |id: usize| json!({"type": "image", "source": {"type": "url", "url": format!("https://example.com/img-{id}.png")}});

    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
        "http://w3:8000",
        "http://w4:8000",
        "http://w5:8000",
        "http://w6:8000",
        "http://w7:8000",
    ]);
    let mut seen_workers = HashSet::new();
    let mut in_flight = Vec::with_capacity(8);
    for i in 0..60 {
        let req = make(json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe what appears in this image."},
                img(i)
            ]
        }]));
        let key = req.routing_text();
        let chosen = policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(&key),
                    ..Default::default()
                },
            )
            .unwrap();
        seen_workers.insert(chosen);
        workers[chosen].increment_load();
        in_flight.push(chosen);
        if in_flight.len() == workers.len() {
            for idx in in_flight.drain(..) {
                workers[idx].decrement_load();
            }
        }
    }
    for idx in in_flight.drain(..) {
        workers[idx].decrement_load();
    }
    assert_eq!(seen_workers.len(), 8);

    let turn1 = make(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "summarize this chart"},
            img(999)
        ]
    }]));
    let turn1_key = turn1.routing_text();
    let first_worker = policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(&turn1_key),
                ..Default::default()
            },
        )
        .unwrap();
    let repeat_worker = policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(&turn1_key),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(repeat_worker, first_worker);

    let turn2 = make(json!([
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "summarize this chart"},
                img(999)
            ]
        },
        {
            "role": "assistant",
            "content": "It shows quarterly revenue."
        },
        {
            "role": "user",
            "content": "Which quarter peaked?"
        }
    ]));
    let turn2_key = turn2.routing_text();
    let followup_worker = policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(&turn2_key),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(followup_worker, first_worker);
}

#[test]
fn decisions_with_distinct_images_spread_across_workers_and_keep_affinity() {
    use std::collections::HashSet;

    use openai_protocol::{common::GenerationRequest, decisions::DecisionsRequest};
    use serde_json::json;

    let make = |input: serde_json::Value| -> DecisionsRequest {
        serde_json::from_value(json!({
            "model": "decision-model",
            "input": input,
            "questions": [{"type": "predicate", "instructions": "Is this acceptable?"}],
        }))
        .unwrap()
    };
    let img = |id: usize| {
        json!({
            "type": "input_image",
            "image_url": format!("data:image/png;base64,img{id:04}"),
        })
    };

    // 60 requests sharing one short prompt before distinct images spread across all 8 workers.
    // Increment each chosen worker's in-flight load in waves of 8 so tie-breaking is deterministic
    // while max - min load stays <= 1 (well below balance_abs_threshold = 32).
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
        "http://w3:8000",
        "http://w4:8000",
        "http://w5:8000",
        "http://w6:8000",
        "http://w7:8000",
    ]);
    let mut seen_workers = HashSet::new();
    let mut in_flight = Vec::with_capacity(8);
    for i in 0..60 {
        let req = make(json!([{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "classify what appears in this image."},
                img(i)
            ]
        }]));
        let key = req.routing_text();
        let chosen = policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(&key),
                    ..Default::default()
                },
            )
            .unwrap();
        seen_workers.insert(chosen);
        workers[chosen].increment_load();
        in_flight.push(chosen);
        if in_flight.len() == workers.len() {
            for idx in in_flight.drain(..) {
                workers[idx].decrement_load();
            }
        }
    }
    for idx in in_flight.drain(..) {
        workers[idx].decrement_load();
    }
    assert_eq!(seen_workers.len(), 8);

    // Repeating an identical image request and extending it with a follow-up evidence message
    // both keep worker affinity.
    let first_req = make(json!([{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "evaluate this chart"},
            img(999)
        ]
    }]));
    let first_key = first_req.routing_text();
    let first_worker = policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(&first_key),
                ..Default::default()
            },
        )
        .unwrap();
    let repeat_worker = policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(&first_key),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(repeat_worker, first_worker);

    let extended_req = make(json!([
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "evaluate this chart"},
                img(999)
            ]
        },
        {
            "role": "user",
            "content": "Focus on the fourth quarter."
        }
    ]));
    let extended_key = extended_req.routing_text();
    let followup_worker = policy
        .select_worker(
            &workers,
            &SelectWorkerInfo {
                request_text: Some(&extended_key),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(followup_worker, first_worker);
}

/// The class the request's selection tag holds for the worker `info` picks,
/// with the decisions counter's lines.
async fn picked_class(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    info: &SelectWorkerInfo<'_>,
) -> (usize, Option<&'static str>, Vec<String>) {
    let recorder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Full(String::from("smg_cache_aware_match_ratio")),
            CACHE_AWARE_MATCH_RATIO_BUCKETS,
        )
        .unwrap()
        .build_recorder();
    let handle = recorder.handle();
    let (idx, class) = selection_tag::scope(async {
        let idx = metrics::with_local_recorder(&recorder, || {
            policy.select_worker(workers, info).expect("a worker")
        });
        (idx, selection_tag::class_for(workers[idx].as_ref()))
    })
    .await;
    let rendered = handle.render();
    let lines = rendered
        .lines()
        .filter(|line| {
            line.starts_with("smg_selection_decisions_total{")
                || line.starts_with("smg_cache_aware_match_ratio_bucket{")
        })
        .map(str::to_owned)
        .collect();
    (idx, class.map(|class| class.outcome), lines)
}

fn event_spill_off_the_deepest_holder(
    config: CacheAwareConfig,
    shallower: bool,
) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let policy = CacheAwarePolicy::with_config(config);
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    for _ in 0..100 {
        workers[0].increment_load();
    }
    policy.init_workers(&workers);
    let indexer = Arc::new(KvIndex::chain());
    let deepest = indexer.intern_worker("http://w1:8000").unwrap();
    let other = indexer.intern_worker("http://w2:8000").unwrap();
    store_blocks(&indexer, deepest, &[1, 2, 3, 4, 5, 6, 7, 8], 4, 1);
    if shallower {
        store_blocks(&indexer, other, &[1, 2, 3, 4], 4, 1);
    }
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.indexers.insert("unknown".to_string(), indexer);
    policy.set_kv_event_monitor(Some(monitor));
    (policy, workers)
}

#[tokio::test]
async fn a_spill_is_classed_by_what_the_gather_read() {
    let all_workers = CacheAwareConfig {
        selection_temperature: 0.5,
        ..test_config()
    };
    for (config, shallower, expected) in [
        (test_config(), false, selection_tag::NOT_DEEPEST),
        (test_config(), true, selection_tag::NOT_DEEPEST),
        (all_workers.clone(), false, selection_tag::NON_HOLDER),
        (all_workers, true, selection_tag::SHALLOWER_HOLDER),
    ] {
        let temperature = config.selection_temperature;
        let (policy, workers) = event_spill_off_the_deepest_holder(config, shallower);
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let info = SelectWorkerInfo {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let (idx, outcome, lines) = picked_class(&policy, &workers, &info).await;
        let case = format!("temperature {temperature}, w2 holds a block: {shallower}");
        assert_eq!(idx, 1, "the hot deepest holder spills ({case})");
        assert_eq!(outcome, Some(expected), "{case}");
        let counted = format!(
            "smg_selection_decisions_total{{selection=\"cache-aware-default\",\
             outcome=\"{expected}\"}} 1"
        );
        assert!(lines.contains(&counted), "{case}: {lines:?}");
    }
}

#[tokio::test]
async fn a_tree_spill_off_the_deepest_tenant_is_not_deepest() {
    let policy = CacheAwarePolicy::with_config(test_config());
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let tokens: Vec<u32> = (0..32).collect();
    seed_token_tenants(&policy, &workers, &tokens, &["http://w1:8000"]);
    for _ in 0..100 {
        workers[0].increment_load();
    }
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        ..Default::default()
    };
    let (idx, outcome, _) = picked_class(&policy, &workers, &info).await;
    assert_eq!(idx, 1, "the hot tenant spills");
    assert_eq!(outcome, Some(selection_tag::NOT_DEEPEST));
}

#[tokio::test]
async fn a_mixed_script_prompt_is_tagged_and_observed_in_bytes() {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_threshold: 0.5,
        ..launcher_defaults()
    });
    let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
    let prefix = "語".repeat(2_000);
    seed_string_tenants(&policy, &workers, &prefix, &["http://w1:8000"]);
    workers[0].increment_load();
    let mixed = format!("{prefix}{}", "a".repeat(2_500));
    let info = SelectWorkerInfo {
        request_text: Some(&mixed),
        ..Default::default()
    };
    let (idx, outcome, lines) = picked_class(&policy, &workers, &info).await;
    assert_eq!(idx, 0, "the holder keeps the prompt");
    assert_eq!(outcome, Some(selection_tag::DEEPEST_HOLDER));
    for (edge, count) in [("0.7", 0), ("0.8", 1)] {
        let bucket = format!(
            "smg_cache_aware_match_ratio_bucket{{selection=\"cache-aware-default\",\
             le=\"{edge}\"}} {count}"
        );
        assert!(lines.contains(&bucket), "{bucket} in {lines:?}");
    }
}

#[test]
fn responses_with_distinct_images_and_files_spread_across_workers_and_keep_affinity() {
    use std::collections::HashSet;

    use openai_protocol::{common::GenerationRequest, responses::ResponsesRequest};
    use serde_json::json;

    let make = |input: serde_json::Value| -> ResponsesRequest {
        serde_json::from_value(json!({
            "model": "gpt-4o",
            "input": input,
        }))
        .unwrap()
    };
    let img = |id: usize| json!({"type": "input_image", "image_url": format!("https://example.com/img-{id}.png")});
    let file = |id: usize| json!({"type": "input_file", "file_id": format!("file-{id}")});

    // 60 requests sharing one short prompt before distinct images/files spread across all 8 workers.
    // Increment each chosen worker's in-flight load in waves of 8 so each wave covers all 8 workers
    // while max - min load stays <= 1 (well below balance_abs_threshold = 32).
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        ..Default::default()
    });
    let workers = make_workers(&[
        "http://w0:8000",
        "http://w1:8000",
        "http://w2:8000",
        "http://w3:8000",
        "http://w4:8000",
        "http://w5:8000",
        "http://w6:8000",
        "http://w7:8000",
    ]);
    let mut seen_workers = HashSet::new();
    let mut in_flight = Vec::with_capacity(8);
    for i in 0..60 {
        let attachment = if i % 2 == 0 { img(i) } else { file(i) };
        let req = make(json!([{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "describe what appears in this attachment."},
                attachment
            ]
        }]));
        let key = req.routing_text();
        let chosen = policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(&key),
                    ..Default::default()
                },
            )
            .unwrap();
        seen_workers.insert(chosen);
        workers[chosen].increment_load();
        in_flight.push(chosen);
        if in_flight.len() == workers.len() {
            for idx in in_flight.drain(..) {
                workers[idx].decrement_load();
            }
        }
    }
    for idx in in_flight.drain(..) {
        workers[idx].decrement_load();
    }
    assert_eq!(seen_workers.len(), 8);

    // Repeating an identical image or file request and appending a follow-up turn keep affinity.
    for attachment in [img(999), file(999)] {
        let turn1 = make(json!([{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "summarize this chart"},
                attachment.clone()
            ]
        }]));
        let turn1_key = turn1.routing_text();
        let first_worker = policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(&turn1_key),
                    ..Default::default()
                },
            )
            .unwrap();
        let repeat_worker = policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(&turn1_key),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(repeat_worker, first_worker);

        let turn2 = make(json!([
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "summarize this chart"},
                    attachment
                ]
            },
            {
                "role": "assistant",
                "content": "It shows quarterly revenue."
            },
            {
                "role": "user",
                "content": "Which quarter peaked?"
            }
        ]));
        let turn2_key = turn2.routing_text();
        let followup_worker = policy
            .select_worker(
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(&turn2_key),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(followup_worker, first_worker);
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
fn alloc_bytes_of(f: impl FnOnce()) -> u64 {
    use crate::routers::grpc::testing::bytes_allocated_during;
    bytes_allocated_during(f)
}

#[cfg(not(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
)))]
fn alloc_bytes_of(f: impl FnOnce()) -> u64 {
    f();
    0
}

struct LookupFixture {
    workers: Vec<Arc<dyn Worker>>,
    indexer: Arc<KvIndex>,
    hashes: Vec<ContentHash>,
    table: PoolTable<'static>,
}

fn setup_lookup_fixture(worker_count: usize, holders: usize, grouped: bool) -> LookupFixture {
    let urls: Vec<String> = (0..worker_count)
        .map(|i| format!("http://alloc-w{i:03}:8000"))
        .collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    let indexer = Arc::new(KvIndex::chain());
    let tokens: Vec<u32> = (1..=32).collect();
    let hashes = compute_request_content_hashes(&tokens, 4);
    for (i, worker) in workers.iter().enumerate() {
        let id = indexer.intern_worker(worker.url()).unwrap();
        if i < holders {
            let depth_blocks = if i % 4 == 0 { 8 } else { 4 };
            let seq_base = 10_000 + (i as u64) * 100;
            let blocks: Vec<StoredBlock> = hashes[..depth_blocks]
                .iter()
                .enumerate()
                .map(|(b, &content_hash)| StoredBlock {
                    seq_hash: SequenceHash(seq_base + b as u64),
                    content_hash,
                })
                .collect();
            let mut wb = WorkerBlocks::default();
            indexer.apply_stored(id, &blocks, None, &mut wb).unwrap();
            if grouped {
                let view = indexer.groups().get_or_create(id);
                let worker_pairs: Vec<(SequenceHash, ContentHash)> = blocks
                    .iter()
                    .map(|b| (b.seq_hash, b.content_hash))
                    .collect();
                view.main_stored(None, &worker_pairs);
                view.learn(1, Some(GroupKind::SlidingWindow { window: 8 }), 4);
                let keep = if i % 8 == 0 {
                    0
                } else if i % 2 == 0 {
                    depth_blocks / 2
                } else {
                    depth_blocks
                };
                if keep > 0 {
                    let retained: Vec<SequenceHash> =
                        blocks[..keep].iter().map(|b| b.seq_hash).collect();
                    view.group_stored(1, &retained);
                }
            }
        }
    }
    let table = PoolTable::Workers(Arc::new(WorkersTable::build(&workers, &indexer, 1_000)));
    LookupFixture {
        workers,
        indexer,
        hashes,
        table,
    }
}

#[test]
fn overlap_holders_zero_alloc_across_policy_lookup_paths() {
    use smg_external_router::metrics::handles::force_on_this_thread;

    struct MetricHandlesGuard;
    impl Drop for MetricHandlesGuard {
        fn drop(&mut self) {
            force_on_this_thread(None);
        }
    }
    force_on_this_thread(Some(true));
    let _guard = MetricHandlesGuard;

    let info = SelectWorkerInfo::default();
    let cases = [
        (
            "miss_top_group",
            8,
            0,
            false,
            Gather::TopGroup { cap: None },
        ),
        ("one_top_group", 8, 1, false, Gather::TopGroup { cap: None }),
        ("one_all", 8, 1, false, Gather::All { cap: None }),
        (
            "many_32_top_group",
            32,
            32,
            false,
            Gather::TopGroup { cap: None },
        ),
        ("many_32_all", 32, 32, false, Gather::All { cap: None }),
        (
            "over_cap_128_top_group",
            128,
            128,
            false,
            Gather::TopGroup { cap: Some(8) },
        ),
        (
            "over_cap_128_all",
            128,
            128,
            false,
            Gather::All { cap: Some(32) },
        ),
        (
            "grouped_32_top_group",
            32,
            32,
            true,
            Gather::TopGroup { cap: None },
        ),
        ("grouped_32_all", 32, 32, true, Gather::All { cap: None }),
        (
            "grouped_128_top_group",
            128,
            128,
            true,
            Gather::TopGroup { cap: Some(8) },
        ),
        (
            "grouped_128_all",
            128,
            128,
            true,
            Gather::All { cap: Some(32) },
        ),
    ];
    let mut report = Vec::new();
    for (name, w, h, grouped, gather) in cases {
        let LookupFixture {
            workers,
            indexer,
            hashes,
            table,
        } = setup_lookup_fixture(w, h, grouped);
        // Warm up static metric handle and TLS buffers.
        let warm = CacheAwarePolicy::overlap_holders(
            &workers, &hashes, &table, &indexer, 4, gather, &info,
        );
        if let Gather::TopGroup { cap: Some(cap) } = gather {
            assert_eq!(warm.len(), cap, "{name}: more ties than the cap");
        }
        drop(warm);
        let bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &workers, &hashes, &table, &indexer, 4, gather, &info,
            );
            std::hint::black_box(out.len());
        });
        report.push((name, bytes));
    }

    // Empty hashes path.
    let LookupFixture {
        workers,
        indexer,
        hashes,
        table,
    } = setup_lookup_fixture(16, 16, false);
    let empty_bytes = alloc_bytes_of(|| {
        let out = CacheAwarePolicy::overlap_holders(
            &workers,
            &[],
            &table,
            &indexer,
            4,
            Gather::TopGroup { cap: None },
            &info,
        );
        assert!(out.is_empty());
    });
    report.push(("empty_hashes", empty_bytes));

    // TopGroup fallback when deepest holders are absent from the pool slice.
    let pool_without_deepest: Vec<Arc<dyn Worker>> = workers
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 4 != 0)
        .map(|(_, w)| Arc::clone(w))
        .collect();
    let sub_table = PoolTable::Workers(Arc::new(WorkersTable::build(
        &pool_without_deepest,
        &indexer,
        1_000,
    )));
    let warm_fb = CacheAwarePolicy::overlap_holders(
        &pool_without_deepest,
        &hashes,
        &sub_table,
        &indexer,
        4,
        Gather::TopGroup { cap: Some(4) },
        &info,
    );
    assert_eq!(warm_fb.len(), 4);
    drop(warm_fb);
    let fallback_bytes = alloc_bytes_of(|| {
        let out = CacheAwarePolicy::overlap_holders(
            &pool_without_deepest,
            &hashes,
            &sub_table,
            &indexer,
            4,
            Gather::TopGroup { cap: Some(4) },
            &info,
        );
        assert_eq!(out.len(), 4);
    });
    report.push(("top_group_fallback", fallback_bytes));

    // overlap_candidates_for_hashes path (called by select_worker_event_driven).
    let tuning = default_tuning();
    let warm_cfh = CacheAwarePolicy::overlap_candidates_for_hashes(
        &workers,
        &hashes,
        &table,
        &indexer,
        4,
        &tuning,
        Gather::TopGroup { cap: None },
        &info,
    );
    assert!(!warm_cfh.is_empty());
    drop(warm_cfh);
    let cfh_bytes = alloc_bytes_of(|| {
        let out = CacheAwarePolicy::overlap_candidates_for_hashes(
            &workers,
            &hashes,
            &table,
            &indexer,
            4,
            &tuning,
            Gather::TopGroup { cap: None },
            &info,
        );
        std::hint::black_box(out.len());
    });
    report.push(("candidates_for_hashes", cfh_bytes));

    // Panic while holding ScoreBuf still returns cleared buffers to TLS.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _held = CacheAwarePolicy::overlap_holders(
            &workers,
            &hashes,
            &table,
            &indexer,
            4,
            Gather::All { cap: None },
            &info,
        );
        panic!("simulated caller panic");
    }));
    assert!(panic_res.is_err());
    let after_panic_bytes = alloc_bytes_of(|| {
        let out = CacheAwarePolicy::overlap_holders(
            &workers,
            &hashes,
            &table,
            &indexer,
            4,
            Gather::All { cap: None },
            &info,
        );
        assert_eq!(out.len(), 16);
    });
    report.push(("after_panic_reuse", after_panic_bytes));

    let nonzero: Vec<_> = report.iter().copied().filter(|&(_, b)| b > 0).collect();
    assert!(nonzero.is_empty(), "allocated bytes per lookup: {report:?}");
}

#[test]
fn overlap_holders_matches_allocating_reference_across_seeded_inputs() {
    use std::collections::{BTreeMap, BTreeSet};

    let info = SelectWorkerInfo::default();
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed
    };

    for grouped in [false, true] {
        for (worker_count, holders) in [(8, 0), (8, 1), (24, 16), (96, 96)] {
            let urls: Vec<String> = (0..worker_count)
                .map(|i| format!("http://exact-w{i:03}:8000"))
                .collect();
            let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
            let workers = make_workers(&refs);
            let indexer = Arc::new(KvIndex::chain());
            let tokens: Vec<u32> = (1..=32).collect();
            let hashes = compute_request_content_hashes(&tokens, 4);
            // What each worker can reuse, by what is stored for it below: its score, and the depth
            // and group of a hit that its group cuts short.
            let mut oracle: BTreeMap<usize, (f64, Option<(u32, u32)>)> = BTreeMap::new();
            for (i, worker) in workers.iter().enumerate() {
                let id = indexer.intern_worker(worker.url()).unwrap();
                if i < holders {
                    let depth = 1 + ((next_u64() >> 33) as usize % 8);
                    let seq_base = 50_000 + (i as u64) * 100;
                    let blocks: Vec<StoredBlock> = hashes[..depth]
                        .iter()
                        .enumerate()
                        .map(|(b, &content_hash)| StoredBlock {
                            seq_hash: SequenceHash(seq_base + b as u64),
                            content_hash,
                        })
                        .collect();
                    let mut wb = WorkerBlocks::default();
                    indexer.apply_stored(id, &blocks, None, &mut wb).unwrap();
                    oracle.insert(i, (depth as f64, None));
                    if grouped && i % 3 != 0 {
                        let view = indexer.groups().get_or_create(id);
                        let pairs: Vec<_> = blocks
                            .iter()
                            .map(|b| (b.seq_hash, b.content_hash))
                            .collect();
                        view.main_stored(None, &pairs);
                        view.learn(1, Some(GroupKind::SlidingWindow { window: 8 }), 4);
                        let keep = match i % 5 {
                            0 => 0,
                            1 | 2 => depth.div_ceil(2),
                            _ => depth,
                        };
                        if keep == 0 {
                            oracle.remove(&i);
                        } else if keep < depth {
                            oracle.insert(i, (keep as f64, Some((depth as u32, 1))));
                        }
                        if keep > 0 {
                            let retained: Vec<_> =
                                blocks[..keep].iter().map(|b| b.seq_hash).collect();
                            view.group_stored(1, &retained);
                        } else {
                            view.group_stored(1, &[blocks[0].seq_hash]);
                            view.group_removed(1, &[blocks[0].seq_hash]);
                        }
                    }
                }
            }
            let table =
                PoolTable::Workers(Arc::new(WorkersTable::build(&workers, &indexer, 1_000)));

            // Empty hashes -> empty.
            assert!(CacheAwarePolicy::overlap_holders(
                &workers,
                &[],
                &table,
                &indexer,
                4,
                Gather::All { cap: None },
                &info,
            )
            .is_empty());

            // Gather::All { cap: None }: exact holders, order, scores, and group caps.
            let got_all = CacheAwarePolicy::overlap_holders(
                &workers,
                &hashes,
                &table,
                &indexer,
                4,
                Gather::All { cap: None },
                &info,
            );
            let want_all: Vec<_> = oracle
                .iter()
                .map(|(&idx, &(score, cap))| (idx, score, score, cap))
                .collect();
            let got_all_vec: Vec<_> = got_all
                .iter()
                .map(|c| (c.idx, c.raw_score, c.effective_score, c.group_cap))
                .collect();
            assert_eq!(
                got_all_vec, want_all,
                "All uncapped mismatch (grouped={grouped}, holders={holders})"
            );

            // Gather::TopGroup { cap: None }: exact deepest tier, order, scores, and group caps.
            let best_score = oracle.values().map(|&(s, _)| s).fold(0.0_f64, f64::max);
            let want_top: Vec<_> = oracle
                .iter()
                .filter(|(_, &(s, _))| best_score > 0.0 && s == best_score)
                .map(|(&idx, &(score, cap))| (idx, score, score, cap))
                .collect();
            let got_top = CacheAwarePolicy::overlap_holders(
                &workers,
                &hashes,
                &table,
                &indexer,
                4,
                Gather::TopGroup { cap: None },
                &info,
            );
            let got_top_vec: Vec<_> = got_top
                .iter()
                .map(|c| (c.idx, c.raw_score, c.effective_score, c.group_cap))
                .collect();
            assert_eq!(
                got_top_vec, want_top,
                "TopGroup uncapped mismatch (grouped={grouped}, holders={holders})"
            );

            // Over-the-cap checks for both TopGroup and All when holders > cap.
            if oracle.len() > 4 {
                let cap = 4usize;
                let got_top_cap = CacheAwarePolicy::overlap_holders(
                    &workers,
                    &hashes,
                    &table,
                    &indexer,
                    4,
                    Gather::TopGroup { cap: Some(cap) },
                    &info,
                );
                assert_eq!(got_top_cap.len(), want_top.len().min(cap));
                assert!(got_top_cap.windows(2).all(|w| w[0].idx < w[1].idx));
                for c in got_top_cap.iter() {
                    let &(score, gc) = oracle.get(&c.idx).expect("candidate in oracle");
                    assert_eq!(
                        (c.raw_score, c.effective_score, c.group_cap),
                        (best_score, best_score, gc)
                    );
                    assert_eq!(score, best_score);
                }

                let got_all_cap = CacheAwarePolicy::overlap_holders(
                    &workers,
                    &hashes,
                    &table,
                    &indexer,
                    4,
                    Gather::All { cap: Some(cap) },
                    &info,
                );
                assert_eq!(got_all_cap.len(), cap);
                assert!(got_all_cap.windows(2).all(|w| w[0].idx < w[1].idx));
                let mut sorted_scores: Vec<f64> = oracle.values().map(|&(s, _)| s).collect();
                sorted_scores.sort_unstable_by(|a, b| b.total_cmp(a));
                let cut = sorted_scores[cap - 1];
                let returned_ids: BTreeSet<usize> = got_all_cap.iter().map(|c| c.idx).collect();
                for c in got_all_cap.iter() {
                    let &(score, gc) = oracle.get(&c.idx).expect("candidate in oracle");
                    assert!(score >= cut);
                    assert_eq!(
                        (c.raw_score, c.effective_score, c.group_cap),
                        (score, score, gc)
                    );
                }
                for (&idx, &(score, _)) in &oracle {
                    if score > cut {
                        assert!(returned_ids.contains(&idx), "missed holder above cut");
                    }
                }
            }
        }
    }

    // Over-cap TopGroup uniform draw covers every tied deepest holder, and exact-cap preserves order.
    let LookupFixture {
        workers,
        indexer,
        hashes,
        table,
    } = setup_lookup_fixture(12, 12, false);
    // Replace all 12 workers to hold identical depth 8 so all 12 tie at deepest.
    let seq_base = 90_000u64;
    let mut ids = Vec::new();
    for (i, w) in workers.iter().enumerate() {
        let id = indexer.worker_id(w.url()).unwrap();
        ids.push((id, 8u32));
        let blocks: Vec<StoredBlock> = hashes
            .iter()
            .enumerate()
            .map(|(b, &content_hash)| StoredBlock {
                seq_hash: SequenceHash(seq_base + (i as u64) * 100 + b as u64),
                content_hash,
            })
            .collect();
        let mut wb = WorkerBlocks::default();
        indexer.apply_stored(id, &blocks, None, &mut wb).unwrap();
    }
    let mut seen_drawn = BTreeSet::new();
    for _ in 0..80 {
        let drawn = CacheAwarePolicy::overlap_holders(
            &workers,
            &hashes,
            &table,
            &indexer,
            4,
            Gather::TopGroup { cap: Some(4) },
            &info,
        );
        assert_eq!(drawn.len(), 4);
        assert!(drawn.windows(2).all(|w| w[0].idx < w[1].idx));
        for c in drawn.iter() {
            seen_drawn.insert(c.idx);
        }
    }
    assert_eq!(
        seen_drawn.len(),
        12,
        "all 12 tied holders should be sampled"
    );

    // Direct checks for holders_at exact-cap (no shuffle), top_group depth 0, and all_holders score 0.
    for _ in 0..20 {
        let mut pairs = ids.clone();
        let mut out = Vec::new();
        CacheAwarePolicy::holders_at(
            &workers,
            &table,
            &mut pairs,
            8,
            Some(12),
            &info,
            &mut out,
            rand::rng,
        );
        let got_order: Vec<usize> = out.iter().map(|c| c.idx).collect();
        assert_eq!(got_order, (0..12).collect::<Vec<_>>());
    }
    let mut zero_scores = vec![(ids[0].0, 0u32)];
    let mut out = Vec::new();
    CacheAwarePolicy::top_group(
        &workers,
        &table,
        &mut zero_scores,
        None,
        &info,
        &mut out,
        rand::rng,
    );
    assert!(out.is_empty());
    let mixed_zero = [(ids[0].0, 0u32), (ids[1].0, 3u32)];
    CacheAwarePolicy::all_holders(&workers, &table, &mixed_zero, None, &info, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!((out[0].idx, out[0].raw_score), (1, 3.0));
}

/// Compile-time pin that `ScoreBuf` is `!Send` so a hold stays on its thread;
/// removing `PhantomData<*const ()>` makes this trait resolution ambiguous.
#[test]
fn score_buf_is_not_send() {
    trait NotSend<Marker> {
        fn check() {}
    }
    impl<T: ?Sized> NotSend<()> for T {}
    impl<T: ?Sized + Send> NotSend<u8> for T {}
    <ScoreBuf as NotSend<_>>::check();
}

fn tls_scratch_caps_and_bytes() -> (usize, usize, usize, usize, usize) {
    OVERLAP_SCRATCH.with(|cell| {
        let scratch = cell.take();
        let caps = (
            scratch.scores.capacity(),
            scratch.prefixes.capacity(),
            scratch.caps.capacity(),
            scratch.candidates.capacity(),
        );
        let bytes = caps.0 * size_of::<(u32, u32)>()
            + caps.1 * size_of::<SequenceHash>()
            + caps.2 * size_of::<GroupCap>()
            + caps.3 * size_of::<OverlapCandidate>();
        cell.set(scratch);
        (caps.0, caps.1, caps.2, caps.3, bytes)
    })
}

#[test]
fn score_scratch_max_holders_tracks_chain_index_max_workers() {
    assert_eq!(SCORE_SCRATCH_MAX_HOLDERS, CHAIN_INDEX_MAX_WORKERS);
    assert_eq!(SCORE_SCRATCH_MAX_HOLDERS, 1_024);
}

fn drop_scratch_with_caps(holders: usize, prefixes: usize) {
    let mut scores = Vec::with_capacity(holders);
    scores.push((0, 1));
    let scratch = ScoreScratch {
        scores,
        prefixes: Vec::with_capacity(prefixes),
        caps: Vec::with_capacity(holders),
        candidates: Vec::with_capacity(holders),
    };
    assert_eq!(
        (
            scratch.scores.capacity(),
            scratch.prefixes.capacity(),
            scratch.caps.capacity(),
            scratch.candidates.capacity(),
        ),
        (holders, prefixes, holders, holders)
    );
    drop(ScoreBuf {
        scratch,
        _not_send: PhantomData,
    });
}

#[test]
fn score_buf_shrinks_oversized_buffers_on_drop_and_keeps_common_path_zero_alloc() {
    use smg_external_router::metrics::handles::force_on_this_thread;

    // 1. Exact retention boundaries (1,024 holders, 8,192 prefixes = 131,072 B/thread),
    //    +1 edge shrink (1,025 -> 1,024; 8,193 -> 8,192), huge spike shrink, and 0 B common path.
    let fix1 = setup_lookup_fixture(4, 1, false);
    let fix32 = setup_lookup_fixture(32, 32, true);
    std::thread::spawn(move || {
        force_on_this_thread(Some(true));
        let info = SelectWorkerInfo::default();
        // Warm metric handle on this thread first.
        drop(CacheAwarePolicy::overlap_holders(
            &fix1.workers,
            &fix1.hashes,
            &fix1.table,
            &fix1.indexer,
            4,
            Gather::TopGroup { cap: None },
            &info,
        ));

        drop_scratch_with_caps(1_024, 8_192);
        assert_eq!(
            tls_scratch_caps_and_bytes(),
            (1_024, 8_192, 1_024, 1_024, 131_072),
            "exact retention bounds (1,024 holders, 8,192 prefixes, 131,072 B) stay kept"
        );

        drop_scratch_with_caps(1_025, 8_193);
        assert_eq!(
            tls_scratch_caps_and_bytes(),
            (1_024, 8_192, 1_024, 1_024, 131_072),
            "1,025 holders shrink to 1,024 and 8,193 prefixes shrink to 8,192"
        );

        drop_scratch_with_caps(100_000, 65_536);
        assert_eq!(
            tls_scratch_caps_and_bytes(),
            (1_024, 8_192, 1_024, 1_024, 131_072),
            "100k-holder and 65k-prefix spike shrinks all four buffers to 131,072 B"
        );

        let small = CacheAwarePolicy::overlap_holders(
            &fix1.workers,
            &fix1.hashes,
            &fix1.table,
            &fix1.indexer,
            4,
            Gather::TopGroup { cap: None },
            &info,
        );
        assert_eq!(small.len(), 1);
        drop(small);
        assert_eq!(
            tls_scratch_caps_and_bytes(),
            (1_024, 8_192, 1_024, 1_024, 131_072)
        );

        let normal_bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &fix32.workers,
                &fix32.hashes,
                &fix32.table,
                &fix32.indexer,
                4,
                Gather::All { cap: None },
                &info,
            );
            assert_eq!(out.len(), 32);
        });
        assert_eq!(normal_bytes, 0, "post-shrink common lookup stays 0 B");
        force_on_this_thread(None);
    })
    .join()
    .unwrap();

    // 2. Real grouped lookup at 8,193 blocks shrinks `prefixes` to 8,192 on drop,
    //    while a lookup at exact 8,192 blocks stays 8,192 and allocates 0 B.
    let workers = make_workers(&["http://long-w0:8000"]);
    let indexer = Arc::new(KvIndex::chain());
    let id = indexer.intern_worker(workers[0].url()).unwrap();
    let hashes: Vec<ContentHash> = (0..8_193)
        .map(|i| ContentHash((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 1))
        .collect();
    let blocks: Vec<StoredBlock> = hashes
        .iter()
        .enumerate()
        .map(|(i, &content_hash)| StoredBlock {
            seq_hash: SequenceHash(100_000 + i as u64),
            content_hash,
        })
        .collect();
    let mut wb = WorkerBlocks::default();
    indexer.apply_stored(id, &blocks, None, &mut wb).unwrap();
    let view = indexer.groups().get_or_create(id);
    let pairs: Vec<_> = blocks
        .iter()
        .map(|b| (b.seq_hash, b.content_hash))
        .collect();
    view.main_stored(None, &pairs);
    view.learn(1, Some(GroupKind::SlidingWindow { window: 32 }), 16);
    let retained: Vec<_> = blocks.iter().map(|b| b.seq_hash).collect();
    view.group_stored(1, &retained);
    let table = PoolTable::Workers(Arc::new(WorkersTable::build(&workers, &indexer, 1_000)));

    std::thread::spawn(move || {
        force_on_this_thread(Some(true));
        let info = SelectWorkerInfo::default();
        let long_out = CacheAwarePolicy::overlap_holders(
            &workers,
            &hashes,
            &table,
            &indexer,
            16,
            Gather::All { cap: None },
            &info,
        );
        assert_eq!(long_out.len(), 1);
        drop(long_out);

        let (_, prefixes_cap, _, _, _) = tls_scratch_caps_and_bytes();
        assert_eq!(
            prefixes_cap, 8_192,
            "8,193-block grouped lookup shrinks prefixes back to 8,192"
        );

        let at_bound = &hashes[..8_192];
        let at_bound_bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &workers,
                at_bound,
                &table,
                &indexer,
                16,
                Gather::All { cap: None },
                &info,
            );
            assert_eq!(out.len(), 1);
        });
        assert_eq!(at_bound_bytes, 0, "8,192-block grouped lookup stays 0 B");
        let (_, prefixes_cap_after, _, _, _) = tls_scratch_caps_and_bytes();
        assert_eq!(prefixes_cap_after, 8_192);
        force_on_this_thread(None);
    })
    .join()
    .unwrap();
}

#[test]
fn empty_outer_score_buf_does_not_clobber_warmed_tls() {
    use smg_external_router::metrics::handles::force_on_this_thread;

    let miss_fix = setup_lookup_fixture(8, 0, false);
    let hit_fix = setup_lookup_fixture(32, 32, true);
    std::thread::spawn(move || {
        force_on_this_thread(Some(true));
        let info = SelectWorkerInfo::default();

        // Cold miss holds an empty outer ScoreBuf while an inner hit warms TLS.
        let outer_miss = CacheAwarePolicy::overlap_holders(
            &miss_fix.workers,
            &miss_fix.hashes,
            &miss_fix.table,
            &miss_fix.indexer,
            4,
            Gather::All { cap: None },
            &info,
        );
        assert!(outer_miss.is_empty());
        let inner_hit = CacheAwarePolicy::overlap_holders(
            &hit_fix.workers,
            &hit_fix.hashes,
            &hit_fix.table,
            &hit_fix.indexer,
            4,
            Gather::All { cap: None },
            &info,
        );
        assert_eq!(inner_hit.len(), 32);
        drop(inner_hit);
        drop(outer_miss);

        let (scores_cap, _, _, candidates_cap, _) = tls_scratch_caps_and_bytes();
        assert!(scores_cap >= 32 && candidates_cap >= 32);
        let after_miss_bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &hit_fix.workers,
                &hit_fix.hashes,
                &hit_fix.table,
                &hit_fix.indexer,
                4,
                Gather::All { cap: None },
                &info,
            );
            assert_eq!(out.len(), 32);
        });
        assert_eq!(
            after_miss_bytes, 0,
            "dropping empty outer miss must not clobber warmed TLS"
        );

        // Empty-hashes lookup on a warmed thread also preserves TLS even across a nested hit.
        let outer_empty = CacheAwarePolicy::overlap_holders(
            &hit_fix.workers,
            &[],
            &hit_fix.table,
            &hit_fix.indexer,
            4,
            Gather::TopGroup { cap: None },
            &info,
        );
        assert!(outer_empty.is_empty());
        let nested_bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &hit_fix.workers,
                &hit_fix.hashes,
                &hit_fix.table,
                &hit_fix.indexer,
                4,
                Gather::All { cap: None },
                &info,
            );
            assert_eq!(out.len(), 32);
        });
        assert_eq!(
            nested_bytes, 0,
            "empty-hashes lookup does not take TLS away from an inner hit"
        );
        drop(outer_empty);
        let after_empty_bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &hit_fix.workers,
                &hit_fix.hashes,
                &hit_fix.table,
                &hit_fix.indexer,
                4,
                Gather::All { cap: None },
                &info,
            );
            assert_eq!(out.len(), 32);
        });
        assert_eq!(after_empty_bytes, 0);
        force_on_this_thread(None);
    })
    .join()
    .unwrap();
}

#[test]
fn a_held_empty_result_keeps_no_scratch() {
    use smg_external_router::metrics::handles::force_on_this_thread;

    let miss = setup_lookup_fixture(8, 0, false);
    let capped = setup_lookup_fixture(8, 1, true);
    let holder = capped
        .indexer
        .worker_id(capped.workers[0].url())
        .expect("interned");
    let view = capped.indexer.groups().get_or_create(holder);
    view.group_stored(1, &[SequenceHash(10_000)]);
    view.group_removed(1, &[SequenceHash(10_000)]);
    assert!(capped.table.rows().numbered(&capped.indexer));
    let stale = setup_lookup_fixture(8, 1, false);
    let gone = stale
        .indexer
        .worker_id(stale.workers[7].url())
        .expect("interned");
    stale.indexer.remove_worker(gone, WorkerBlocks::default());
    stale
        .indexer
        .intern_worker("http://alloc-new:8000")
        .unwrap();
    assert!(!stale.table.rows().numbered(&stale.indexer));
    let refused = setup_lookup_fixture(8, 1, false);
    refused.workers[0].set_status(WorkerStatus::NotReady);
    let mut outside = setup_lookup_fixture(8, 1, false);
    outside.workers.remove(0);
    let pool = WorkersTable::build(&outside.workers, &outside.indexer, 1_000);
    outside.table = PoolTable::Workers(Arc::new(pool));
    let hit = setup_lookup_fixture(32, 32, true);
    std::thread::spawn(move || {
        force_on_this_thread(Some(true));
        let info = SelectWorkerInfo::default();
        let look = |fixture: &LookupFixture, gather: Gather| {
            CacheAwarePolicy::overlap_holders(
                &fixture.workers,
                &fixture.hashes,
                &fixture.table,
                &fixture.indexer,
                4,
                gather,
                &info,
            )
        };
        let all = Gather::All { cap: None };
        for (name, outer) in [
            ("miss", &miss),
            ("capped", &capped),
            ("stale", &stale),
            ("refused", &refused),
            ("outside the pool", &outside),
        ] {
            let found = !outer
                .indexer
                .find_matches(&outer.hashes, false)
                .scores
                .is_empty();
            assert_eq!(found, name != "miss", "{name}: the index knows a holder");
            for gather in [all, Gather::TopGroup { cap: None }] {
                drop_scratch_with_caps(1, 0);
                let empty = look(outer, gather);
                assert!(empty.is_empty(), "{name}");
                assert_eq!(look(&hit, all).len(), 32, "{name}");
                drop(empty);
                let bytes = alloc_bytes_of(|| assert_eq!(look(&hit, all).len(), 32));
                assert_eq!(bytes, 0, "{name}: the next lookup allocates again");
            }
        }
        force_on_this_thread(None);
    })
    .join()
    .unwrap();
}

#[test]
fn holders_at_draws_full_cap_from_eligible_ties_in_partial_pool() {
    use std::collections::BTreeSet;

    use rand::{rngs::StdRng, SeedableRng};

    let info = SelectWorkerInfo::default();

    // 1. 40 tied holders, 20 in pool, cap = 16 -> every draw fills all 16 slots.
    let urls40: Vec<String> = (0..40)
        .map(|i| format!("http://part40-w{i:03}:8000"))
        .collect();
    let refs40: Vec<&str> = urls40.iter().map(String::as_str).collect();
    let all40 = make_workers(&refs40);
    let idx40 = Arc::new(KvIndex::chain());
    let ids40: Vec<(u32, u32)> = all40
        .iter()
        .map(|w| (idx40.intern_worker(w.url()).unwrap(), 8))
        .collect();
    let pool20: Vec<Arc<dyn Worker>> = all40[..20].to_vec();
    let tbl20 = PoolTable::Workers(Arc::new(WorkersTable::build(&pool20, &idx40, 1_000)));
    let mut rng = StdRng::seed_from_u64(0x1111_2222);
    for _ in 0..200 {
        let mut pairs = ids40.clone();
        let mut out = Vec::new();
        CacheAwarePolicy::holders_at(
            &pool20,
            &tbl20,
            &mut pairs,
            8,
            Some(16),
            &info,
            &mut out,
            || &mut rng,
        );
        let uniq: BTreeSet<usize> = out.iter().map(|c| c.idx).collect();
        assert_eq!(out.len(), 16);
        assert_eq!(uniq.len(), 16);
        assert!(uniq.iter().all(|&i| i < 20));
    }

    // 2. Pool holds fewer ties than `take` (6 eligible out of 16 tied, cap = 8) -> returns all 6.
    let pool6: Vec<Arc<dyn Worker>> = all40[..6].to_vec();
    let tbl6 = PoolTable::Workers(Arc::new(WorkersTable::build(&pool6, &idx40, 1_000)));
    for _ in 0..200 {
        let mut pairs = ids40[..16].to_vec();
        let mut out = Vec::new();
        CacheAwarePolicy::holders_at(
            &pool6,
            &tbl6,
            &mut pairs,
            8,
            Some(8),
            &info,
            &mut out,
            || &mut rng,
        );
        let mut got: Vec<usize> = out.iter().map(|c| c.idx).collect();
        got.sort_unstable();
        assert_eq!(got, vec![0, 1, 2, 3, 4, 5]);
    }

    // 3. Half of 32 in-pool ties are NotReady, cap = 8 -> always returns 8 Ready holders.
    let pool32: Vec<Arc<dyn Worker>> = all40[..32].to_vec();
    for (i, w) in pool32.iter().enumerate() {
        if i % 2 == 0 {
            w.set_status(WorkerStatus::NotReady);
        }
    }
    let tbl32 = PoolTable::Workers(Arc::new(WorkersTable::build(&pool32, &idx40, 1_000)));
    for _ in 0..100 {
        let mut pairs = ids40[..32].to_vec();
        let mut out = Vec::new();
        CacheAwarePolicy::holders_at(
            &pool32,
            &tbl32,
            &mut pairs,
            8,
            Some(8),
            &info,
            &mut out,
            || &mut rng,
        );
        assert_eq!(out.len(), 8);
        assert!(out.iter().all(|c| c.idx % 2 == 1));
    }

    // 4. Synthetic fleet: 128 workers, pool of 32, 16 tied holders, take = 8 over 10,000 draws.
    let urls128: Vec<String> = (0..128)
        .map(|i| format!("http://fleet128-w{i:03}:8000"))
        .collect();
    let refs128: Vec<&str> = urls128.iter().map(String::as_str).collect();
    let all128 = make_workers(&refs128);
    let idx128 = Arc::new(KvIndex::chain());
    let ids128: Vec<u32> = all128
        .iter()
        .map(|w| idx128.intern_worker(w.url()).unwrap())
        .collect();
    let sub32: Vec<Arc<dyn Worker>> = all128[..32].to_vec();
    let sub_tbl = PoolTable::Workers(Arc::new(WorkersTable::build(&sub32, &idx128, 1_000)));
    for eligible in [4usize, 8usize] {
        let tied16: Vec<(u32, u32)> = (0..eligible)
            .chain(32..(32 + 16 - eligible))
            .map(|i| (ids128[i], 8))
            .collect();
        let mut seed_rng = StdRng::seed_from_u64(0x900d_f00d + eligible as u64);
        let mut short = 0usize;
        for _ in 0..10_000 {
            let mut pairs = tied16.clone();
            let mut out = Vec::new();
            CacheAwarePolicy::holders_at(
                &sub32,
                &sub_tbl,
                &mut pairs,
                8,
                Some(8),
                &info,
                &mut out,
                || &mut seed_rng,
            );
            if out.len() < eligible.min(8) {
                short += 1;
            }
        }
        assert_eq!(
            short, 0,
            "0 short draws out of 10,000 (eligible={eligible})"
        );
    }
}

#[test]
fn top_group_draw_leaves_out_shallower_holders_when_too_few_ties_are_in_the_pool() {
    let info = SelectWorkerInfo::default();
    // 32 of 128 holders tie at depth 8 (i % 4 == 0); the pool has 5 of them and 15 at depth 4.
    let fix = setup_lookup_fixture(128, 128, false);
    let pool: Vec<Arc<dyn Worker>> = fix.workers[..20].to_vec();
    let table = PoolTable::Workers(Arc::new(WorkersTable::build(&pool, &fix.indexer, 1_000)));
    for _ in 0..50 {
        let out = CacheAwarePolicy::overlap_holders(
            &pool,
            &fix.hashes,
            &table,
            &fix.indexer,
            4,
            Gather::TopGroup { cap: Some(8) },
            &info,
        );
        let got: Vec<(usize, f64)> = out.iter().map(|c| (c.idx, c.raw_score)).collect();
        assert_eq!(got, [(0, 8.0), (4, 8.0), (8, 8.0), (12, 8.0), (16, 8.0)]);
    }
}

#[test]
fn top_group_reads_each_tie_once_and_falls_back_to_the_deepest_holders_left() {
    use rand::{rngs::StdRng, SeedableRng};

    let info = SelectWorkerInfo::default();
    let urls: Vec<String> = (0..15)
        .map(|i| format!("http://left-w{i:02}:8000"))
        .collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let list: Arc<[Arc<dyn Worker>]> = make_workers(&refs).into();
    let indexer = Arc::new(KvIndex::chain());
    // Six ties at depth 8, five holders at depth 5 and four at depth 3.
    let pairs: Vec<(u32, u32)> = list
        .iter()
        .zip([8; 6].into_iter().chain([5; 5]).chain([3; 4]))
        .map(|(w, depth)| (indexer.intern_worker(w.url()).unwrap(), depth))
        .collect();
    let named_table = Arc::new(NamedTable::build(&list, &indexer, 1_000));
    let stranger = make_worker("http://left-other:8000");
    let seeds = Cell::new(0u64);
    // A read of a holder whose place another worker has is counted, and gives no candidate.
    let top = |gone: std::ops::Range<usize>, cap: Option<usize>| -> (Vec<usize>, f64, u64) {
        let mut workers = list.to_vec();
        workers[gone].fill(Arc::clone(&stranger));
        let misplaced = AtomicU64::new(0);
        let table = PoolTable::Named {
            table: Arc::clone(&named_table),
            named: NamedList {
                list: &list,
                positions: None,
            },
            misplaced: &misplaced,
        };
        let mut out = Vec::new();
        seeds.set(seeds.get() + 1);
        let make_rng = || StdRng::seed_from_u64(seeds.get());
        let mut pairs = pairs.clone();
        CacheAwarePolicy::top_group(&workers, &table, &mut pairs, cap, &info, &mut out, make_rng);
        let depth = out[0].raw_score;
        assert!(out.iter().all(|c| c.raw_score == depth), "one depth");
        let got = out.iter().map(|c| c.idx).collect();
        (got, depth, misplaced.load(Ordering::Relaxed))
    };

    for cap in [None, Some(6), Some(2), Some(1)] {
        let (draws, take) = (5_000, cap.unwrap_or(5).min(5));
        let mut counts = [0usize; 15];
        for _ in 0..draws {
            let (got, depth, reads) = top(0..6, cap);
            assert_eq!(reads, 6, "cap={cap:?}: each refused tie is read once");
            assert_eq!((got.len(), depth), (take, 5.0));
            for idx in got {
                counts[idx] += 1;
            }
        }
        let expected = (draws * take) as f64 / 5.0;
        assert!(
            counts[6..11]
                .iter()
                .all(|&c| (c as f64 - expected).abs() <= 0.15 * expected),
            "cap={cap:?}: uniform over the holders left: {counts:?}"
        );
    }
    for cap in [None, Some(2)] {
        let (got, depth, reads) = top(6..15, cap);
        assert_eq!((got.len(), depth), (cap.unwrap_or(6), 8.0));
        assert_eq!(
            reads, 0,
            "cap={cap:?}: the ties are enough, no other is read"
        );
    }

    // The six ties are refused by their state, unless the request is admitted already.
    for worker in &list[..6] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let (got, depth, _) = top(0..0, None);
    assert_eq!((got.len(), depth), (5, 5.0));
    let (got, depth, _) = crate::policies::with_pre_admitted(|| top(0..0, None));
    assert_eq!((got.len(), depth), (6, 8.0));
}

#[test]
fn holders_at_draw_is_uniform_deterministic_and_zero_alloc_on_partial_pool() {
    use rand::{rngs::StdRng, SeedableRng};
    use smg_external_router::metrics::handles::force_on_this_thread;

    let info = SelectWorkerInfo::default();
    let urls40: Vec<String> = (0..40)
        .map(|i| format!("http://uni-w{i:03}:8000"))
        .collect();
    let refs40: Vec<&str> = urls40.iter().map(String::as_str).collect();
    let all40 = make_workers(&refs40);
    let idx40 = Arc::new(KvIndex::chain());
    let ids40: Vec<(u32, u32)> = all40
        .iter()
        .map(|w| (idx40.intern_worker(w.url()).unwrap(), 8))
        .collect();
    let pool20: Vec<Arc<dyn Worker>> = all40[..20].to_vec();
    let tbl20 = PoolTable::Workers(Arc::new(WorkersTable::build(&pool20, &idx40, 1_000)));

    // 1. Deterministic for a fixed seed.
    let run_once = |seed: u64| -> Vec<usize> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut pairs = ids40.clone();
        let mut out = Vec::new();
        CacheAwarePolicy::holders_at(
            &pool20,
            &tbl20,
            &mut pairs,
            8,
            Some(8),
            &info,
            &mut out,
            || &mut rng,
        );
        out.iter().map(|c| c.idx).collect()
    };
    assert_eq!(run_once(0x5eed_cafe), run_once(0x5eed_cafe));

    // 2. Uniformity over 20,000 seeded draws (20 eligible out of 40 tied, cap = 8).
    let draws = 20_000usize;
    let mut counts = [0usize; 20];
    let mut rng = StdRng::seed_from_u64(0x1234_5678);
    for _ in 0..draws {
        let mut pairs = ids40.clone();
        let mut out = Vec::new();
        CacheAwarePolicy::holders_at(
            &pool20,
            &tbl20,
            &mut pairs,
            8,
            Some(8),
            &info,
            &mut out,
            || &mut rng,
        );
        assert_eq!(out.len(), 8);
        for c in &out {
            counts[c.idx] += 1;
        }
    }
    let expected = (draws * 8) as f64 / 20.0;
    let p = 8.0 / 20.0;
    // Every draw picks 8, so the 20 counts have a fixed sum. The 19/20 factor corrects for it and
    // leaves a chi-square with 19 degrees of freedom.
    let chi2: f64 = (19.0 / 20.0)
        * counts
            .iter()
            .map(|&c| {
                let d = c as f64 - expected;
                d * d / (expected * (1.0 - p))
            })
            .sum::<f64>();
    assert!(
        chi2 < 50.0,
        "non-uniform partial-pool draw: chi2={chi2:.2}, counts={counts:?}"
    );
    assert!(
        counts
            .iter()
            .all(|&c| (c as f64 - expected).abs() <= 0.05 * expected),
        "count out of +/-5% band: {counts:?}"
    );

    // 3. 0 B allocated on a partial pool after warm-up (128 indexed, 64-worker pool, cap = 8).
    let fix128 = setup_lookup_fixture(128, 128, false);
    // setup_lookup_fixture puts depth 8 on i % 4 == 0 (32 holders); take first 64 workers as pool
    // so 16 of 32 deepest holders are eligible in pool, cap = 8.
    let sub64: Vec<Arc<dyn Worker>> = fix128.workers[..64].to_vec();
    let sub_tbl = PoolTable::Workers(Arc::new(WorkersTable::build(
        &sub64,
        &fix128.indexer,
        1_000,
    )));
    std::thread::spawn(move || {
        force_on_this_thread(Some(true));
        let info = SelectWorkerInfo::default();
        let warm = CacheAwarePolicy::overlap_holders(
            &sub64,
            &fix128.hashes,
            &sub_tbl,
            &fix128.indexer,
            4,
            Gather::TopGroup { cap: Some(8) },
            &info,
        );
        assert_eq!(warm.len(), 8);
        drop(warm);
        let bytes = alloc_bytes_of(|| {
            let out = CacheAwarePolicy::overlap_holders(
                &sub64,
                &fix128.hashes,
                &sub_tbl,
                &fix128.indexer,
                4,
                Gather::TopGroup { cap: Some(8) },
                &info,
            );
            assert_eq!(out.len(), 8);
        });
        assert_eq!(bytes, 0, "partial-pool lazy draw stays 0 B");
        force_on_this_thread(None);
    })
    .join()
    .unwrap();
}

#[test]
fn holders_at_skips_rng_when_cap_is_zero_or_covers_ties() {
    use rand::{rngs::StdRng, SeedableRng};

    let info = SelectWorkerInfo::default();
    let urls: Vec<String> = (0..13)
        .map(|i| format!("http://rng-w{i:02}:8000"))
        .collect();
    let refs: Vec<&str> = urls.iter().map(String::as_str).collect();
    let workers = make_workers(&refs);
    let indexer = Arc::new(KvIndex::chain());
    let holders: Vec<(u32, u32)> = workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let depth = if i < 10 { 8 } else { 4 };
            (indexer.intern_worker(w.url()).unwrap(), depth)
        })
        .collect();
    let (ids, shallower) = holders.split_at(10);
    let table = PoolTable::Workers(Arc::new(WorkersTable::build(&workers, &indexer, 1_000)));

    // The holders gathered, the RNGs made and the ties returned.
    let run = |ties: &[(u32, u32)], cap: Option<usize>| -> (usize, usize, usize) {
        let calls = Cell::new(0usize);
        let mut pairs = [&shallower[..2], ties, &shallower[2..]].concat();
        let mut out = Vec::new();
        let tied = CacheAwarePolicy::holders_at(
            &workers,
            &table,
            &mut pairs,
            8,
            cap,
            &info,
            &mut out,
            || {
                calls.set(calls.get() + 1);
                StdRng::seed_from_u64(0x42)
            },
        );
        let mut rest = pairs.split_off(tied);
        rest.sort_unstable();
        assert_eq!(rest, shallower, "cap={cap:?}: the ties stand in front");
        (out.len(), calls.get(), tied)
    };

    assert_eq!(run(ids, Some(0)), (0, 0, 10), "cap=Some(0) makes no RNG");
    assert_eq!(run(&[], Some(0)), (0, 0, 0), "tied=0, cap=Some(0): no RNG");
    assert_eq!(run(ids, Some(10)), (10, 0, 10), "take==tied makes no RNG");
    assert_eq!(run(ids, Some(12)), (10, 0, 10), "nor does a cap above tied");
    assert_eq!(run(ids, None), (10, 0, 10), "cap=None makes no RNG");
    assert_eq!(run(ids, Some(4)), (4, 1, 10), "take<tied counts every tie");
    assert_eq!(run(ids, Some(1)), (1, 1, 10), "a cap of 1 still draws");
}
