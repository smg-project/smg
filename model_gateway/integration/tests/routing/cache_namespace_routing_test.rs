use std::sync::Arc;

use openai_protocol::{common::CachePartition, worker::HealthCheckConfig};
use smg::{
    policies::{
        CacheAwareConfig, CacheAwarePolicy, CacheNamespace, LoadBalancingPolicy, SelectWorkerInfo,
    },
    routers::grpc::backend_client::BasicWorkerBuilder,
};
use smg_worker::identity::basic::{Worker, WorkerType};

fn workers() -> Vec<Arc<dyn Worker>> {
    ["http://w1:8000", "http://w2:8000"]
        .iter()
        .map(|url| {
            Arc::new(
                BasicWorkerBuilder::new(*url)
                    .worker_type(WorkerType::Regular)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

fn policy() -> CacheAwarePolicy {
    CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        cache_threshold: 0.5,
        ..Default::default()
    })
}

fn salted(salt: &str) -> Option<CacheNamespace> {
    CacheNamespace::derive(&CachePartition {
        cache_salt: Some(salt),
        extra_key: None,
        lora_path: None,
    })
}

fn route_text(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    text: &str,
    cache_namespace: Option<CacheNamespace>,
) -> Option<usize> {
    policy.select_worker(
        workers,
        &SelectWorkerInfo {
            request_text: Some(text),
            cache_namespace,
            ..Default::default()
        },
    )
}

fn route_tokens(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: &[u32],
    cache_namespace: Option<CacheNamespace>,
) -> Option<usize> {
    policy.select_worker(
        workers,
        &SelectWorkerInfo {
            tokens: Some(tokens),
            cache_namespace,
            ..Default::default()
        },
    )
}

#[test]
fn salted_prompts_do_not_share_affinity_on_the_string_tree() {
    let policy = policy();
    let workers = workers();
    policy.init_workers(&workers);
    let prompt = "You are a helpful assistant. Summarize the quarterly report.";

    workers[0].increment_load();
    assert_eq!(
        route_text(&policy, &workers, prompt, salted("tenant-a")),
        Some(1)
    );

    workers[1].increment_load();
    workers[1].increment_load();
    assert_eq!(
        route_text(&policy, &workers, prompt, salted("tenant-a")),
        Some(1)
    );

    assert_eq!(
        route_text(&policy, &workers, prompt, salted("tenant-b")),
        Some(0)
    );

    assert_eq!(route_text(&policy, &workers, prompt, None), Some(0));
}

#[test]
fn salted_prompts_do_not_share_affinity_on_the_token_tree() {
    let policy = policy();
    let workers = workers();
    policy.init_workers(&workers);
    // Two full pages: the token tree is page-aligned (16 tokens by default).
    let prompt: Vec<u32> = (101..133).collect();

    workers[0].increment_load();
    assert_eq!(
        route_tokens(&policy, &workers, &prompt, salted("tenant-a")),
        Some(1)
    );

    workers[1].increment_load();
    workers[1].increment_load();
    assert_eq!(
        route_tokens(&policy, &workers, &prompt, salted("tenant-a")),
        Some(1)
    );
    assert_eq!(
        route_tokens(&policy, &workers, &prompt, salted("tenant-b")),
        Some(0)
    );
    assert_eq!(route_tokens(&policy, &workers, &prompt, None), Some(0));
}

#[test]
fn the_namespace_marker_alone_is_not_a_prefix_hit() {
    let policy = policy();
    let workers = workers();
    policy.init_workers(&workers);

    // Each request ends before the next arrives, so only the loads set here
    // decide the misses.
    let seed: Vec<u32> = (1..33).collect();
    workers[0].increment_load();
    assert_eq!(
        route_tokens(&policy, &workers, &seed, salted("tenant-a")),
        Some(1)
    );
    policy.on_request_complete(workers[1].url());
    assert_eq!(
        route_text(
            &policy,
            &workers,
            "a long enough prompt",
            salted("tenant-a")
        ),
        Some(1)
    );
    policy.on_request_complete(workers[1].url());
    workers[1].increment_load();
    workers[1].increment_load();
    // One unrelated token (or char): were the marker counted, this would be
    // a near-total match and stick to w2; it must miss and take the
    // least-loaded w1.
    assert_eq!(
        route_tokens(&policy, &workers, &[999], salted("tenant-a")),
        Some(0)
    );
    policy.on_request_complete(workers[0].url());
    assert_eq!(
        route_text(&policy, &workers, "z", salted("tenant-a")),
        Some(0)
    );
}

#[test]
fn unpartitioned_requests_keep_plain_affinity() {
    let policy = policy();
    let workers = workers();
    policy.init_workers(&workers);

    workers[0].increment_load();
    assert_eq!(route_text(&policy, &workers, "hello world", None), Some(1));
    workers[1].increment_load();
    workers[1].increment_load();
    assert_eq!(route_text(&policy, &workers, "hello world", None), Some(1));
    assert_eq!(route_text(&policy, &workers, "hello", None), Some(1));
}
