use std::sync::Arc;

use kv_index::compute_request_content_hashes;
use metrics_exporter_prometheus::PrometheusBuilder;
use smg_grand_central::{document::AppliedSpec, engine::InProcess};
use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheCleared, KvCacheEvent, KvCacheLocality,
    KvCacheTier, KvEventBatch,
};
use smg_worker::{identity::basic::WorkerType, model_card::ModelCard};

use super::*;
use crate::{
    config::{PolicyConfig, RouterConfig, RoutingMode},
    policies::{
        kv_index::event_monitor::{bench_support::IndexFeed, KvEventMonitor},
        CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, PolicyRegistry,
    },
    routers::grpc::backend_client::BasicWorkerBuilder,
};

fn proto_block(hash: i64, tokens: &[u32]) -> KvBlock {
    KvBlock {
        block_hash: hash,
        token_ids: tokens.to_vec(),
        block_size: tokens.len() as i32,
        ..Default::default()
    }
}

fn batch_of(events: Vec<Data>) -> KvEventBatch {
    KvEventBatch {
        events: events
            .into_iter()
            .enumerate()
            .map(|(i, data)| KvCacheEvent {
                event_id: (i + 1) as u64,
                data: Some(data),
            })
            .collect(),
        ..Default::default()
    }
}

fn cache_aware_cfg() -> PolicyConfig {
    PolicyConfig::cache_aware(0.3, 4, 1.5, 120, 67_108_864)
}

#[test]
fn prefill_write_through_and_decode_offload_chain_across_salted_engines() {
    let b0 = [1u32, 2, 3, 4];
    let b1 = [5u32, 6, 7, 8];
    let b2 = [9u32, 10, 11, 12];
    let all_tokens: Vec<u32> = b0.iter().chain(&b1).chain(&b2).copied().collect();
    let req_hashes = compute_request_content_hashes(&all_tokens, 4);
    let raw_hashes: Vec<u64> = req_hashes.iter().map(|h| h.0).collect();

    // Default KvIndex::chain() drops External and Remote events.
    let off = KvIndex::chain();
    assert!(!off.indexes_external());
    let mut off_feed = IndexFeed::new(&off, "grpc://prefill-off:8000").unwrap();
    off_feed.apply(
        &off,
        &batch_of(vec![Data::Stored(KvBlocksStored {
            blocks: vec![proto_block(100, &b0)],
            tier: Some(KvCacheTier::External as i32),
            ..Default::default()
        })]),
    );
    assert_eq!(off.external_block_count(), 0);

    // Opt-in KvIndex::chain_with_external(1024) admits External + Remote and chains
    // decode-offloaded tail blocks through held.chain_ref() across salted engines.
    let index = KvIndex::chain_with_external(1024);
    assert!(index.indexes_external());
    let mut prefill = IndexFeed::new(&index, "grpc://prefill-a:8000").unwrap();
    let mut decode = IndexFeed::new(&index, "grpc://decode-b:8000").unwrap();

    // Prefill writes blocks 0..2 locally and onto external tier, then clears local Device.
    prefill.apply(
        &index,
        &batch_of(vec![
            Data::Stored(KvBlocksStored {
                blocks: vec![proto_block(1001, &b0), proto_block(1002, &b1)],
                tier: Some(KvCacheTier::Device as i32),
                ..Default::default()
            }),
            Data::Stored(KvBlocksStored {
                blocks: vec![proto_block(1001, &b0), proto_block(1002, &b1)],
                tier: Some(KvCacheTier::External as i32),
                ..Default::default()
            }),
            Data::Cleared(KvCacheCleared::default()),
        ]),
    );
    assert!(
        index.is_empty(),
        "local worker clear empties per-worker lanes"
    );
    assert_eq!(index.external_block_count(), 2);

    // Decode holds blocks 0..2 locally under its own salted engine hashes (2001, 2002),
    // then offloads tail block 2 (2003) with parent 2002 to the external tier via Remote locality.
    decode.apply(
        &index,
        &batch_of(vec![
            Data::Stored(KvBlocksStored {
                blocks: vec![proto_block(2001, &b0), proto_block(2002, &b1)],
                tier: Some(KvCacheTier::Device as i32),
                ..Default::default()
            }),
            Data::Stored(KvBlocksStored {
                blocks: vec![proto_block(2003, &b2)],
                parent_block_hash: Some(2002),
                locality: Some(KvCacheLocality::Remote as i32),
                ..Default::default()
            }),
        ]),
    );
    assert_eq!(index.external_block_count(), 3);

    let KvIndex::Chain(chain) = &index else {
        panic!("expected Chain backend");
    };
    assert_eq!(chain.stats().external_blocks_live, 3);
    assert_eq!(
        chain
            .index_shard_for_test()
            .external_depth(&raw_hashes, |&h| h),
        3
    );

    // Clearing decode leaves the 3 shared external blocks intact.
    decode.apply(
        &index,
        &batch_of(vec![Data::Cleared(KvCacheCleared::default())]),
    );
    assert!(index.is_empty());
    assert_eq!(index.external_block_count(), 3);
}

#[test]
fn external_capacity_bound_evicts_and_exports_stats() {
    let index = Arc::new(KvIndex::chain_with_external(3));
    let mut feed = IndexFeed::new(&index, "grpc://prefill-cap:8000").unwrap();

    for i in 0..6u32 {
        let tokens = [i * 4 + 1, i * 4 + 2, i * 4 + 3, i * 4 + 4];
        feed.apply(
            &index,
            &batch_of(vec![Data::Stored(KvBlocksStored {
                blocks: vec![proto_block(i64::from(i + 1), &tokens)],
                tier: Some(KvCacheTier::External as i32),
                ..Default::default()
            })]),
        );
    }

    assert_eq!(index.external_block_count(), 3);
    let stats = index.chain_stats().expect("chain stats");
    assert_eq!(stats.external_blocks_live, 3);
    assert_eq!(stats.external_evictions, 3);

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let monitor = KvEventMonitor::with_external_tier(3);
        assert!(monitor.indexes_external());
        assert_eq!(monitor.external_capacity(), 3);
        monitor.set_index("llama-ext", Arc::clone(&index));
        KvEventMonitor::publish_index_for_test("llama-ext", &index);
    });
    let rendered = handle.render();
    assert!(
        rendered.contains("smg_kv_index_external_blocks{model=\"llama-ext\"} 3"),
        "{rendered}"
    );
    assert!(
        rendered.contains("smg_kv_index_external_evictions{model=\"llama-ext\"} 3"),
        "{rendered}"
    );
}

#[test]
fn decode_workers_stream_kv_events_only_when_external_tier_is_enabled_and_prefill_uses_events() {
    let prefill_worker = BasicWorkerBuilder::new("grpc://prefill:8000")
        .worker_type(WorkerType::Prefill)
        .model(ModelCard::new("llama"))
        .build();
    let decode_worker = BasicWorkerBuilder::new("grpc://decode:8001")
        .worker_type(WorkerType::Decode)
        .model(ModelCard::new("llama"))
        .build();

    // 1. Grand Central: Prefill = cache_aware, Decode = round_robin.
    let gc_registry =
        |prefill_policy: PolicyConfig, decode_policy: PolicyConfig, ext_cap: usize| {
            let settings = RouterConfig {
                mode: RoutingMode::PrefillDecode {
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    prefill_policy: Some(prefill_policy),
                    decode_policy: Some(decode_policy),
                },
                policy: PolicyConfig::RoundRobin,
                ..RouterConfig::default()
            };
            let registry = PolicyRegistry::for_engine(
                settings.policy.clone(),
                settings.routing_key_override.clone(),
            );
            let document = settings.policy_document().expect("policy document");
            let spec = AppliedSpec::validate(&document).expect("valid spec");
            registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
            let monitor = if ext_cap > 0 {
                KvEventMonitor::with_external_tier(ext_cap)
            } else {
                KvEventMonitor::new()
            };
            registry.set_kv_event_monitor(Some(Arc::new(monitor)));
            registry
        };

    let off = gc_registry(cache_aware_cfg(), PolicyConfig::RoundRobin, 0);
    assert!(off.worker_needs_kv_events(&prefill_worker));
    assert!(!off.worker_needs_kv_events(&decode_worker));

    let on = gc_registry(cache_aware_cfg(), PolicyConfig::RoundRobin, 1024);
    assert!(on.worker_needs_kv_events(&prefill_worker));
    assert!(on.worker_needs_kv_events(&decode_worker));

    let neither_uses_events = gc_registry(PolicyConfig::RoundRobin, PolicyConfig::RoundRobin, 1024);
    assert!(!neither_uses_events.worker_needs_kv_events(&prefill_worker));
    assert!(!neither_uses_events.worker_needs_kv_events(&decode_worker));

    // 2. Classic policies: Prefill = cache_aware, Decode = round_robin.
    let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let cache_aware: Arc<dyn LoadBalancingPolicy> =
        Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        }));
    classic.set_prefill_policy(cache_aware);
    classic.set_kv_event_monitor(Some(Arc::new(KvEventMonitor::new())));
    assert!(classic.worker_needs_kv_events(&prefill_worker));
    assert!(!classic.worker_needs_kv_events(&decode_worker));

    classic.set_kv_event_monitor(Some(Arc::new(KvEventMonitor::with_external_tier(1024))));
    assert!(classic.worker_needs_kv_events(&prefill_worker));
    assert!(classic.worker_needs_kv_events(&decode_worker));
}
