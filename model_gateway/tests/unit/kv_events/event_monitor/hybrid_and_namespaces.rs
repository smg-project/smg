use std::sync::Arc;

use dashmap::DashMap;
use kv_index::{
    salt::{namespace_seed, namespaced_request_content_hashes},
    ReferenceIndexer, SequenceHash, StoredBlock,
};
use openai_protocol::{common::CachePartition, UNKNOWN_MODEL_ID};
use smg_grand_central::engine::CacheIndex;
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvEventBatch, KvSnapshotChunk,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        apply::convert_kv_block,
        batch_facts, batch_rank,
        port::{BatchOutcome, KvCursor, KvEventSink, ResyncReason},
    },
};

use super::super::{index_sink::RowId, IndexSink, KvEventMonitor, OpenRow};
use crate::{
    kv_events::index_backend::KvIndex,
    observability::cache_trace,
    policies::{
        test_support::make_workers, CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy,
        SelectWorkerInfo,
    },
    routers::{common::cache_namespace::CacheNamespace, grpc::backend_client::BasicWorkerBuilder},
};

const BLOCK_SIZE: usize = 4;
const W1_URL: &str = "grpc://w1:9000";
const W2_URL: &str = "grpc://w2:9000";
const WINDOW_TOKENS: u32 = 16;

type Namespace = (Option<&'static str>, Option<&'static str>);

const NS_BASE: Namespace = (None, None);
const NS_LORA: Namespace = (Some("adapter-a"), None);
const NS_SALT: Namespace = (None, Some("tenant-1"));
const NS_BOTH: Namespace = (Some("adapter-a"), Some("tenant-1"));
const NS_OTHER_SALT: Namespace = (None, Some("tenant-2"));
const NS_OTHER_LORA: Namespace = (Some("adapter-b"), None);
const NS_LORA_OTHER_SALT: Namespace = (Some("adapter-a"), Some("tenant-2"));
const NS_OTHER_LORA_SALT: Namespace = (Some("adapter-b"), Some("tenant-1"));

fn tokens_for(blocks: usize, base: u32) -> Vec<u32> {
    (0..(blocks * BLOCK_SIZE) as u32)
        .map(|offset| base + offset)
        .collect()
}

fn kv_blocks(tokens: &[u32], seq_start: i64) -> Vec<KvBlock> {
    tokens
        .as_chunks::<BLOCK_SIZE>()
        .0
        .iter()
        .enumerate()
        .map(|(idx, chunk)| KvBlock {
            block_hash: seq_start + idx as i64,
            token_ids: chunk.to_vec(),
            block_size: BLOCK_SIZE as i32,
            ..Default::default()
        })
        .collect()
}

fn stored_in_ns(
    ns: Namespace,
    parent: Option<i64>,
    tokens: &[u32],
    seq_start: i64,
) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: kv_blocks(tokens, seq_start),
            parent_block_hash: parent,
            lora_name: ns.0.map(str::to_owned),
            cache_salt: ns.1.map(str::to_owned),
            ..Default::default()
        })),
    }
}

fn removed_event(hashes: &[i64], group_idx: Option<u32>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: hashes.to_vec(),
            group_idx,
            ..Default::default()
        })),
    }
}

fn full_attention_store(
    ns: Namespace,
    group: u32,
    parent: Option<i64>,
    tokens: &[u32],
    seq_start: i64,
) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: kv_blocks(tokens, seq_start),
            parent_block_hash: parent,
            lora_name: ns.0.map(str::to_owned),
            cache_salt: ns.1.map(str::to_owned),
            group_idx: Some(group),
            kv_cache_spec_kind: Some("full_attention".to_owned()),
            ..Default::default()
        })),
    }
}

fn group_hashes(hashes: &[i64]) -> Vec<KvBlock> {
    hashes
        .iter()
        .map(|&block_hash| KvBlock {
            block_hash,
            token_ids: Vec::new(),
            block_size: BLOCK_SIZE as i32,
            ..Default::default()
        })
        .collect()
}

fn window_group_store(group: u32, window: u32, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: group_hashes(hashes),
            group_idx: Some(group),
            kv_cache_spec_kind: Some("sliding_window".to_owned()),
            kv_cache_spec_sliding_window: Some(window),
            ..Default::default()
        })),
    }
}

fn kindless_group_store(group: u32, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: group_hashes(hashes),
            group_idx: Some(group),
            ..Default::default()
        })),
    }
}

fn state_group_store(group: u32, hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: group_hashes(hashes),
            group_idx: Some(group),
            kv_cache_spec_kind: Some("mamba".to_owned()),
            ..Default::default()
        })),
    }
}

fn kv_cache_cleared() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    }
}

fn live_batch(seq: u64, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: seq,
        timestamp: 0.0,
        events,
        dp_rank: None,
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

fn snapshot_batch(
    seq: u64,
    index: u32,
    count: u32,
    blocks: u64,
    mut events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    if index == 0 {
        events.insert(0, kv_cache_cleared());
    }
    KvEventBatch {
        sequence_number: seq,
        timestamp: 0.0,
        events,
        dp_rank: None,
        snapshot: Some(KvSnapshotChunk {
            index,
            count,
            blocks,
            unknown_before: 0,
        }),
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

fn open_worker(
    sink: &Arc<IndexSink>,
    index: &Arc<KvIndex>,
    url: &str,
) -> (Arc<OpenRow>, RowId, u32) {
    let row = sink
        .open(Arc::clone(index), UNKNOWN_MODEL_ID, url, None, None)
        .expect("worker interned in index");
    let (feed, id) = row.into_feed();
    let worker_id = index.worker_id(url).expect("interned worker id");
    (feed, id, worker_id)
}

fn admit(feed: &OpenRow, id: RowId, batch: &KvEventBatch) -> BatchOutcome {
    let rank = batch_rank(batch).expect("valid batch rank");
    feed.admit(id, rank, batch_facts(batch), batch)
}

fn reference_apply(reference: &mut ReferenceIndexer, worker: u32, batch: &KvEventBatch) {
    for event in &batch.events {
        match event.data.as_ref().expect("event payload") {
            kv_cache_event::Data::Stored(stored) => {
                let seed =
                    namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
                let blocks: Vec<StoredBlock> = stored
                    .blocks
                    .iter()
                    .map(|block| convert_kv_block(block, seed))
                    .collect();
                let parent = stored.parent_block_hash.map(SequenceHash::from);
                let _ = reference.apply_stored(worker, &blocks, parent);
            }
            kv_cache_event::Data::Removed(removed) => {
                let hashes: Vec<SequenceHash> = removed
                    .block_hashes
                    .iter()
                    .map(|&hash| SequenceHash::from(hash))
                    .collect();
                reference.apply_removed(worker, &hashes);
            }
            kv_cache_event::Data::Cleared(_) => reference.apply_cleared(worker),
        }
    }
}

fn ns_depth(index: &KvIndex, worker: u32, tokens: &[u32], ns: Namespace) -> u32 {
    let hashes = namespaced_request_content_hashes(tokens, BLOCK_SIZE, ns.0, ns.1);
    index
        .find_matches(&hashes, false)
        .scores
        .get(&worker)
        .copied()
        .unwrap_or(0)
}

fn assert_ns_parity(
    index: &KvIndex,
    reference: &ReferenceIndexer,
    worker: u32,
    tokens: &[u32],
    expected: &[(Namespace, u32)],
) {
    assert_eq!(index.debug_blocks(), reference.blocks(), "index parity");
    for &(ns, want) in expected {
        let hashes = namespaced_request_content_hashes(tokens, BLOCK_SIZE, ns.0, ns.1);
        let got = index
            .find_matches(&hashes, false)
            .scores
            .get(&worker)
            .copied()
            .unwrap_or(0);
        let ref_got = reference
            .find_matches(&hashes)
            .get(&worker)
            .copied()
            .unwrap_or(0);
        assert_eq!(got, want, "unexpected match depth for namespace {ns:?}");
        assert_eq!(got, ref_got, "reference mismatch for namespace {ns:?}");
    }
}

fn policy_for(index: &Arc<KvIndex>, w1_load: usize) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: BLOCK_SIZE,
        ..Default::default()
    });
    let workers = make_workers(&[W1_URL, W2_URL]);
    for _ in 0..w1_load {
        workers[0].increment_load();
    }
    policy.init_workers(&workers);
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_index(UNKNOWN_MODEL_ID, Arc::clone(index));
    monitor.set_block_size(UNKNOWN_MODEL_ID, BLOCK_SIZE);
    policy.set_kv_event_monitor(Some(monitor));
    (policy, workers)
}

fn route_ns(
    policy: &CacheAwarePolicy,
    workers: &[Arc<dyn Worker>],
    tokens: &[u32],
    ns: Namespace,
) -> usize {
    let cache_namespace = CacheNamespace::derive(&CachePartition {
        cache_salt: ns.1,
        extra_key: None,
        lora_path: ns.0,
    });
    policy
        .select_worker(
            workers,
            &SelectWorkerInfo {
                tokens: Some(tokens),
                cache_namespace,
                ..Default::default()
            },
        )
        .expect("policy selects a worker")
}

fn require_complete_view(index: &KvIndex, worker: u32) {
    let view = index
        .groups()
        .get(worker)
        .expect("hybrid worker group view must exist");
    assert!(
        view.is_complete(),
        "hybrid worker {worker} group view must be complete"
    );
}

fn capped_depths(index: &KvIndex, worker: u32, tokens: &[u32], ns: Namespace) -> (u32, u32) {
    require_complete_view(index, worker);
    let hashes = namespaced_request_content_hashes(tokens, BLOCK_SIZE, ns.0, ns.1);
    let mut overlap = index.find_matches(&hashes, false);
    let uncapped = overlap.scores.get(&worker).copied().unwrap_or(0);
    let caps = index.cap_by_groups(&hashes, BLOCK_SIZE, &mut overlap);
    if uncapped == 0 {
        assert!(
            !caps.iter().any(|cap| cap.worker == worker),
            "zero overlap must not produce a group cap"
        );
    }
    let capped = overlap.scores.get(&worker).copied().unwrap_or(0);
    (uncapped, capped)
}

fn deepest_in(index: &KvIndex, tokens: &[u32], ns: Namespace, mask: u64) -> Vec<(u32, u32)> {
    let mut remaining = mask;
    while remaining != 0 {
        require_complete_view(index, remaining.trailing_zeros());
        remaining &= remaining - 1;
    }
    let hashes: Vec<u64> = namespaced_request_content_hashes(tokens, BLOCK_SIZE, ns.0, ns.1)
        .into_iter()
        .map(|hash| hash.0)
        .collect();
    let mut kept = Vec::new();
    index.deepest_into(
        &hashes,
        BLOCK_SIZE as u32,
        &[mask],
        16,
        &mut |_| 0,
        &mut kept,
    );
    kept.sort_unstable_by_key(|&(worker, depth)| (std::cmp::Reverse(depth), worker));
    kept
}

#[test]
fn namespace_gap_replay_and_eviction_preserve_per_namespace_isolation() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed, id, w1) = open_worker(&sink, &index, W1_URL);
    let mut reference = ReferenceIndexer::new();
    let (policy, workers) = policy_for(&index, 3);

    let extended = tokens_for(5, 100);
    let shared = &extended[..3 * BLOCK_SIZE];
    let tail = &extended[3 * BLOCK_SIZE..];
    let extra = tokens_for(2, 500);

    for (seq, (ns, base_hash)) in [(NS_BASE, 10), (NS_LORA, 20), (NS_SALT, 30), (NS_BOTH, 40)]
        .into_iter()
        .enumerate()
    {
        let batch = live_batch(
            (seq + 1) as u64,
            vec![stored_in_ns(ns, None, shared, base_hash)],
        );
        assert_eq!(admit(&feed, id, &batch), BatchOutcome::Applied);
        reference_apply(&mut reference, w1, &batch);
    }

    assert_ns_parity(
        &index,
        &reference,
        w1,
        shared,
        &[
            (NS_BASE, 3),
            (NS_LORA, 3),
            (NS_SALT, 3),
            (NS_BOTH, 3),
            (NS_LORA_OTHER_SALT, 0),
            (NS_OTHER_LORA_SALT, 0),
        ],
    );
    for ns in [NS_BASE, NS_LORA, NS_SALT, NS_BOTH] {
        assert_eq!(route_ns(&policy, &workers, shared, ns), 0, "hit {ns:?}");
    }
    for ns in [
        NS_OTHER_SALT,
        NS_OTHER_LORA,
        NS_LORA_OTHER_SALT,
        NS_OTHER_LORA_SALT,
    ] {
        assert_eq!(route_ns(&policy, &workers, shared, ns), 1, "miss {ns:?}");
    }

    let gap_batch = live_batch(
        5,
        vec![
            removed_event(&[30, 31, 32, 22], None),
            stored_in_ns(NS_BOTH, Some(42), tail, 43),
            stored_in_ns(NS_OTHER_SALT, None, &extra, 50),
        ],
    );
    let after_gap = live_batch(
        6,
        vec![stored_in_ns(NS_BASE, Some(12), &tail[..BLOCK_SIZE], 13)],
    );

    assert_eq!(
        admit(&feed, id, &after_gap),
        BatchOutcome::Gap {
            expected: 5,
            received: 6,
        }
    );
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 4,
            replay_pending: true,
            degraded: false,
            publisher_incarnation: 0,
        })
    );

    feed.reconnected(id);
    assert_eq!(admit(&feed, id, &gap_batch), BatchOutcome::Applied);
    reference_apply(&mut reference, w1, &gap_batch);
    assert_eq!(admit(&feed, id, &after_gap), BatchOutcome::Applied);
    reference_apply(&mut reference, w1, &after_gap);
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 6,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );

    assert_ns_parity(
        &index,
        &reference,
        w1,
        &extended,
        &[
            (NS_BASE, 4),
            (NS_LORA, 2),
            (NS_SALT, 0),
            (NS_BOTH, 5),
            (NS_OTHER_SALT, 0),
            (NS_OTHER_LORA, 0),
            (NS_LORA_OTHER_SALT, 0),
            (NS_OTHER_LORA_SALT, 0),
        ],
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &extra,
        &[
            (NS_BASE, 0),
            (NS_LORA, 0),
            (NS_SALT, 0),
            (NS_BOTH, 0),
            (NS_OTHER_SALT, 2),
        ],
    );
    assert_eq!(route_ns(&policy, &workers, shared, NS_BASE), 0);
    assert_eq!(route_ns(&policy, &workers, shared, NS_LORA), 0);
    assert_eq!(route_ns(&policy, &workers, shared, NS_BOTH), 0);
    assert_eq!(route_ns(&policy, &workers, shared, NS_SALT), 1);
    assert_eq!(route_ns(&policy, &workers, &extra, NS_OTHER_SALT), 0);
    assert_eq!(route_ns(&policy, &workers, &extra, NS_BASE), 1);
}

#[test]
fn namespace_duplicate_batches_do_not_resurrect_or_double_count_blocks() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed, id, w1) = open_worker(&sink, &index, W1_URL);
    let mut reference = ReferenceIndexer::new();

    let shared = tokens_for(3, 200);
    let extra = tokens_for(2, 600);

    let b10 = live_batch(
        10,
        vec![
            stored_in_ns(NS_BASE, None, &shared, 10),
            stored_in_ns(NS_LORA, None, &shared, 20),
            stored_in_ns(NS_SALT, None, &shared, 30),
            stored_in_ns(NS_BOTH, None, &shared, 40),
        ],
    );
    let b11 = live_batch(11, vec![removed_event(&[30, 31, 32, 42], None)]);
    let b12 = live_batch(12, vec![stored_in_ns(NS_LORA, None, &extra, 50)]);

    for batch in [&b10, &b11, &b12] {
        assert_eq!(admit(&feed, id, batch), BatchOutcome::Applied);
        reference_apply(&mut reference, w1, batch);
    }
    let blocks_before = index.worker_block_count(w1);
    assert_eq!(blocks_before, 10);

    // Replaying already-applied sequences must skip without resurrecting or double-counting.
    let stale_perturbed = live_batch(
        12,
        vec![
            removed_event(&[10, 11, 12], None),
            stored_in_ns(NS_SALT, None, &shared, 30),
        ],
    );
    assert_eq!(admit(&feed, id, &b10), BatchOutcome::Skipped);
    assert_eq!(admit(&feed, id, &b11), BatchOutcome::Skipped);
    assert_eq!(admit(&feed, id, &stale_perturbed), BatchOutcome::Skipped);
    feed.reconnected(id);
    assert_eq!(admit(&feed, id, &b12), BatchOutcome::Skipped);

    assert_eq!(index.worker_block_count(w1), blocks_before);
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 12,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &shared,
        &[(NS_BASE, 3), (NS_LORA, 3), (NS_SALT, 0), (NS_BOTH, 2)],
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &extra,
        &[(NS_BASE, 0), (NS_LORA, 2), (NS_SALT, 0), (NS_BOTH, 0)],
    );

    // A single removal after skipped duplicates must evict the LoRA chain completely.
    let b13 = live_batch(13, vec![removed_event(&[20, 21, 22], None)]);
    assert_eq!(admit(&feed, id, &b13), BatchOutcome::Applied);
    reference_apply(&mut reference, w1, &b13);
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &shared,
        &[(NS_BASE, 3), (NS_LORA, 0), (NS_SALT, 0), (NS_BOTH, 2)],
    );
}

#[test]
fn namespace_restart_out_of_range_and_snapshot_recovery_leave_no_phantoms() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed, id, w1) = open_worker(&sink, &index, W1_URL);
    let mut reference = ReferenceIndexer::new();
    let (policy, workers) = policy_for(&index, 3);

    let pre_prompt = tokens_for(3, 1_000);
    let pre_only = tokens_for(2, 1_100);
    let post_restart = tokens_for(2, 1_200);
    let abandoned_prompt = tokens_for(2, 1_300);
    let final_extended = tokens_for(4, 1_400);
    let final_prefix = &final_extended[..3 * BLOCK_SIZE];
    let final_tail = &final_extended[3 * BLOCK_SIZE..];
    let final_lora = tokens_for(2, 1_500);
    let final_base = tokens_for(2, 1_600);

    let b10 = live_batch(
        10,
        vec![
            stored_in_ns(NS_BASE, None, &pre_prompt, 100),
            stored_in_ns(NS_LORA, None, &pre_prompt, 110),
            stored_in_ns(NS_SALT, None, &pre_prompt, 120),
            stored_in_ns(NS_BOTH, None, &pre_prompt, 130),
        ],
    );
    let b11 = live_batch(
        11,
        vec![
            stored_in_ns(NS_SALT, None, &pre_only, 140),
            stored_in_ns(NS_BOTH, None, &pre_only, 150),
        ],
    );
    assert_eq!(admit(&feed, id, &b10), BatchOutcome::Applied);
    assert_eq!(admit(&feed, id, &b11), BatchOutcome::Applied);

    // Publisher restart without an explicit clear event must wipe every pre-restart namespace.
    let restart_batch = live_batch(
        1,
        vec![
            stored_in_ns(NS_LORA, None, &post_restart, 200),
            stored_in_ns(NS_BOTH, None, &post_restart, 210),
        ],
    );
    assert_eq!(admit(&feed, id, &restart_batch), BatchOutcome::Applied);
    reference.apply_cleared(w1);
    reference_apply(&mut reference, w1, &restart_batch);
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 1,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &pre_prompt,
        &[(NS_BASE, 0), (NS_LORA, 0), (NS_SALT, 0), (NS_BOTH, 0)],
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &pre_only,
        &[(NS_SALT, 0), (NS_BOTH, 0)],
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &post_restart,
        &[(NS_BASE, 0), (NS_LORA, 2), (NS_SALT, 0), (NS_BOTH, 2)],
    );
    assert_eq!(route_ns(&policy, &workers, &post_restart, NS_LORA), 0);
    assert_eq!(route_ns(&policy, &workers, &post_restart, NS_BOTH), 0);
    assert_eq!(route_ns(&policy, &workers, &post_restart, NS_BASE), 1);
    assert_eq!(route_ns(&policy, &workers, &pre_prompt, NS_BOTH), 1);

    // OutOfRange clears the worker before an abandoned partial snapshot and a clean retry.
    feed.resync(id, None, ResyncReason::OutOfRange);
    assert_eq!(feed.cursor(id, 0), Some(KvCursor::default()));
    assert_eq!(index.worker_block_count(w1), 0);
    assert_eq!(ns_depth(&index, w1, &post_restart, NS_LORA), 0);

    let abandoned_chunk = snapshot_batch(
        20,
        0,
        2,
        8,
        vec![
            stored_in_ns(NS_BASE, None, &abandoned_prompt, 300),
            stored_in_ns(NS_SALT, None, &abandoned_prompt, 310),
            stored_in_ns(NS_LORA, None, &post_restart, 320),
        ],
    );
    assert_eq!(admit(&feed, id, &abandoned_chunk), BatchOutcome::Applied);
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 20,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(index.worker_block_count(w1), 6);

    feed.resync(id, None, ResyncReason::SnapshotAbandoned);
    assert_eq!(feed.cursor(id, 0), Some(KvCursor::default()));

    let snap_chunk_0 = snapshot_batch(
        24,
        0,
        2,
        9,
        vec![
            stored_in_ns(NS_SALT, None, final_prefix, 400),
            stored_in_ns(NS_BOTH, None, final_prefix, 410),
        ],
    );
    let snap_chunk_1 = snapshot_batch(
        25,
        1,
        2,
        9,
        vec![
            stored_in_ns(NS_LORA, None, &final_lora, 420),
            stored_in_ns(NS_BOTH, Some(412), final_tail, 413),
        ],
    );
    let post_live = live_batch(26, vec![stored_in_ns(NS_BASE, None, &final_base, 430)]);

    assert_eq!(admit(&feed, id, &snap_chunk_0), BatchOutcome::Applied);
    assert_eq!(admit(&feed, id, &snap_chunk_1), BatchOutcome::Applied);
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 25,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(admit(&feed, id, &post_live), BatchOutcome::Applied);
    reference_apply(&mut reference, w1, &snap_chunk_0);
    reference_apply(&mut reference, w1, &snap_chunk_1);
    reference_apply(&mut reference, w1, &post_live);

    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 26,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    for phantom in [&pre_prompt, &pre_only, &post_restart, &abandoned_prompt] {
        assert_ns_parity(
            &index,
            &reference,
            w1,
            phantom,
            &[(NS_BASE, 0), (NS_LORA, 0), (NS_SALT, 0), (NS_BOTH, 0)],
        );
    }
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &final_extended,
        &[(NS_BASE, 0), (NS_LORA, 0), (NS_SALT, 3), (NS_BOTH, 4)],
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &final_lora,
        &[(NS_BASE, 0), (NS_LORA, 2), (NS_SALT, 0), (NS_BOTH, 0)],
    );
    assert_ns_parity(
        &index,
        &reference,
        w1,
        &final_base,
        &[(NS_BASE, 2), (NS_LORA, 0), (NS_SALT, 0), (NS_BOTH, 0)],
    );
    assert_eq!(route_ns(&policy, &workers, &final_extended, NS_SALT), 0);
    assert_eq!(route_ns(&policy, &workers, &final_extended, NS_BOTH), 0);
    assert_eq!(route_ns(&policy, &workers, &final_extended, NS_BASE), 1);
    assert_eq!(route_ns(&policy, &workers, &final_extended, NS_LORA), 1);
    assert_eq!(route_ns(&policy, &workers, &final_lora, NS_LORA), 0);
    assert_eq!(route_ns(&policy, &workers, &final_base, NS_BASE), 0);
    assert_eq!(route_ns(&policy, &workers, &abandoned_prompt, NS_SALT), 1);
}

#[test]
fn hybrid_publisher_restart_wipes_window_views_and_caps_depth_to_post_restart_window() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed1, id1, w1) = open_worker(&sink, &index, W1_URL);
    let (feed2, id2, w2) = open_worker(&sink, &index, W2_URL);
    let (policy, workers) = policy_for(&index, 0);

    let prompt_a = tokens_for(10, 2_000);
    let prompt_old = tokens_for(4, 2_100);
    let prompt_extra = tokens_for(2, 2_200);
    let prompt_keep = tokens_for(4, 2_300);

    // Peer worker holds 8 blocks of prompt_a capped at depth 8 by its sliding window.
    let w2_batch = live_batch(
        1,
        vec![
            window_group_store(1, WINDOW_TOKENS, &[504, 505, 506, 507]),
            full_attention_store(NS_BASE, 0, None, &prompt_a[..8 * BLOCK_SIZE], 500),
        ],
    );
    assert_eq!(admit(&feed2, id2, &w2_batch), BatchOutcome::Applied);
    assert_eq!(capped_depths(&index, w2, &prompt_a, NS_BASE), (8, 8));

    let pre1 = live_batch(
        10,
        vec![
            window_group_store(1, WINDOW_TOKENS, &[106, 107, 108, 109]),
            full_attention_store(NS_BASE, 0, None, &prompt_a, 100),
        ],
    );
    let pre2 = live_batch(
        11,
        vec![
            full_attention_store(NS_BASE, 0, None, &prompt_old, 120),
            window_group_store(1, WINDOW_TOKENS, &[120, 121, 122, 123]),
        ],
    );
    let pre3 = live_batch(
        12,
        vec![
            full_attention_store(NS_BASE, 0, None, &prompt_extra, 130),
            window_group_store(1, WINDOW_TOKENS, &[130, 131]),
        ],
    );
    for batch in [&pre1, &pre2, &pre3] {
        assert_eq!(admit(&feed1, id1, batch), BatchOutcome::Applied);
    }

    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 10));
    assert_eq!(capped_depths(&index, w1, &prompt_old, NS_BASE), (4, 4));
    assert_eq!(route_ns(&policy, &workers, &prompt_a, NS_BASE), 0);

    // Reconnect restart at seq 2 (< 12) exercises `fresh && seq < last`; omitting the group kind
    // requires `GroupsShown` and `WorkerGroups::clear` to preserve group 1 across the clear.
    feed1.reconnected(id1);
    let restart = live_batch(
        2,
        vec![
            kindless_group_store(1, &[202, 203, 204, 205]),
            full_attention_store(NS_BASE, 0, None, &prompt_a, 200),
            full_attention_store(NS_BASE, 0, None, &prompt_keep, 220),
            kindless_group_store(1, &[220, 221, 222, 223]),
        ],
    );
    assert_eq!(admit(&feed1, id1, &restart), BatchOutcome::Applied);
    assert_eq!(
        feed1.cursor(id1, 0),
        Some(KvCursor {
            applied: 2,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );

    let view = index.groups().get(w1).expect("hybrid worker group view");
    assert!(view.is_complete());
    assert_eq!(index.worker_block_count(w1), 14);
    assert_eq!(view.named_blocks(), 14);
    assert_eq!(view.retained_blocks(), 8);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(capped_depths(&index, w1, &prompt_old, NS_BASE), (0, 0));
    assert_eq!(capped_depths(&index, w1, &prompt_extra, NS_BASE), (0, 0));
    assert_eq!(capped_depths(&index, w1, &prompt_keep, NS_BASE), (4, 4));
    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 6));
    assert_eq!(
        deepest_in(&index, &prompt_a, NS_BASE, 1u64 << w1),
        vec![(w1, 6)]
    );
    assert_eq!(
        deepest_in(&index, &prompt_a, NS_BASE, (1u64 << w1) | (1u64 << w2)),
        vec![(w2, 8), (w1, 6)]
    );
    assert_eq!(route_ns(&policy, &workers, &prompt_a, NS_BASE), 1);

    let equal_seq_dup = live_batch(
        2,
        vec![
            removed_event(&[223], Some(1)),
            kindless_group_store(1, &[299]),
        ],
    );
    assert_eq!(admit(&feed1, id1, &equal_seq_dup), BatchOutcome::Skipped);
    feed1.reconnected(id1);
    assert_eq!(admit(&feed1, id1, &equal_seq_dup), BatchOutcome::Skipped);
    assert_eq!(capped_depths(&index, w1, &prompt_keep, NS_BASE), (4, 4));
    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 6));
    assert_eq!(view.pending_blocks(), 0);

    // A kind-less group removal after restart must still target group 1, leaving main blocks live.
    let window_evict = live_batch(3, vec![removed_event(&[205], Some(1))]);
    assert_eq!(admit(&feed1, id1, &window_evict), BatchOutcome::Applied);
    assert_eq!(index.worker_block_count(w1), 14);
    assert_eq!(view.retained_blocks(), 7);
    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 0));
    assert_eq!(capped_depths(&index, w1, &prompt_keep, NS_BASE), (4, 4));
}

#[test]
fn hybrid_abandoned_snapshot_replaced_by_complete_snapshot_reflects_replacement_only() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed1, id1, w1) = open_worker(&sink, &index, W1_URL);
    let (feed2, id2, w2) = open_worker(&sink, &index, W2_URL);
    let (policy, workers) = policy_for(&index, 0);

    let prompt_a = tokens_for(10, 3_000);
    let prompt_live_old = tokens_for(4, 3_100);
    let prompt_abandoned = tokens_for(4, 3_200);
    let prompt_after = tokens_for(4, 3_300);

    let w2_batch = live_batch(
        1,
        vec![
            window_group_store(1, WINDOW_TOKENS, &[604, 605, 606, 607]),
            full_attention_store(NS_BASE, 0, None, &prompt_a[..8 * BLOCK_SIZE], 600),
        ],
    );
    assert_eq!(admit(&feed2, id2, &w2_batch), BatchOutcome::Applied);
    assert_eq!(capped_depths(&index, w2, &prompt_a, NS_BASE), (8, 8));

    let live_old = live_batch(
        1,
        vec![
            full_attention_store(NS_BASE, 0, None, &prompt_live_old, 10),
            window_group_store(1, WINDOW_TOKENS, &[10, 11, 12, 13]),
        ],
    );
    assert_eq!(admit(&feed1, id1, &live_old), BatchOutcome::Applied);

    let partial_chunk = snapshot_batch(
        9,
        0,
        2,
        24,
        vec![
            window_group_store(
                1,
                WINDOW_TOKENS,
                &[106, 107, 108, 109, 140, 141, 142, 143, 199],
            ),
            full_attention_store(NS_BASE, 0, None, &prompt_a, 100),
            full_attention_store(NS_BASE, 0, None, &prompt_abandoned, 140),
        ],
    );
    assert_eq!(admit(&feed1, id1, &partial_chunk), BatchOutcome::Applied);
    assert_eq!(
        feed1.cursor(id1, 0),
        Some(KvCursor {
            applied: 9,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    let view = index.groups().get(w1).expect("hybrid worker group view");
    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 10));
    assert_eq!(capped_depths(&index, w1, &prompt_live_old, NS_BASE), (0, 0));
    assert_eq!(view.retained_blocks(), 8);
    assert_eq!(view.pending_blocks(), 1);
    assert_eq!(route_ns(&policy, &workers, &prompt_a, NS_BASE), 0);

    feed1.resync(id1, None, ResyncReason::SnapshotAbandoned);
    assert_eq!(feed1.cursor(id1, 0), Some(KvCursor::default()));

    let replacement_0 = snapshot_batch(
        11,
        0,
        2,
        14,
        vec![
            window_group_store(1, WINDOW_TOKENS, &[200]),
            full_attention_store(NS_BASE, 0, None, &prompt_a[..6 * BLOCK_SIZE], 200),
        ],
    );
    let replacement_1 = snapshot_batch(
        12,
        1,
        2,
        14,
        vec![
            full_attention_store(NS_BASE, 0, Some(205), &prompt_a[6 * BLOCK_SIZE..], 206),
            window_group_store(1, WINDOW_TOKENS, &[201, 202, 203]),
        ],
    );
    let post_live = live_batch(
        13,
        vec![
            full_attention_store(NS_BASE, 0, None, &prompt_after, 300),
            window_group_store(1, WINDOW_TOKENS, &[300, 301, 302, 303]),
        ],
    );

    assert_eq!(admit(&feed1, id1, &replacement_0), BatchOutcome::Applied);
    assert_eq!(admit(&feed1, id1, &replacement_1), BatchOutcome::Applied);
    assert_eq!(
        feed1.cursor(id1, 0),
        Some(KvCursor {
            applied: 12,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(admit(&feed1, id1, &post_live), BatchOutcome::Applied);

    assert_eq!(
        feed1.cursor(id1, 0),
        Some(KvCursor {
            applied: 13,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(view.is_complete());
    assert_eq!(index.worker_block_count(w1), 14);
    assert_eq!(view.named_blocks(), 14);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 8);
    assert_eq!(capped_depths(&index, w1, &prompt_live_old, NS_BASE), (0, 0));
    assert_eq!(
        capped_depths(&index, w1, &prompt_abandoned, NS_BASE),
        (0, 0)
    );
    assert_eq!(capped_depths(&index, w1, &prompt_after, NS_BASE), (4, 4));
    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 4));
    assert_eq!(
        deepest_in(&index, &prompt_a, NS_BASE, 1u64 << w1),
        vec![(w1, 4)]
    );
    assert_eq!(
        deepest_in(&index, &prompt_a, NS_BASE, (1u64 << w1) | (1u64 << w2)),
        vec![(w2, 8), (w1, 4)]
    );
    assert_eq!(route_ns(&policy, &workers, &prompt_a, NS_BASE), 1);

    let equal_seq_dup = live_batch(
        13,
        vec![
            removed_event(&[303], Some(1)),
            window_group_store(1, WINDOW_TOKENS, &[399]),
        ],
    );
    assert_eq!(admit(&feed1, id1, &equal_seq_dup), BatchOutcome::Skipped);
    assert_eq!(capped_depths(&index, w1, &prompt_after, NS_BASE), (4, 4));
    assert_eq!(capped_depths(&index, w1, &prompt_a, NS_BASE), (10, 4));
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(view.retained_blocks(), 8);
}

#[test]
fn hybrid_namespaced_restart_caps_owning_namespace_without_leaking_to_peers() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed1, id1, w1) = open_worker(&sink, &index, W1_URL);
    let (feed2, id2, w2) = open_worker(&sink, &index, W2_URL);
    let (policy, workers) = policy_for(&index, 0);

    let prompt = tokens_for(10, 4_000);
    let shorter = tokens_for(4, 4_100);

    let w2_batch = live_batch(
        1,
        vec![
            window_group_store(1, WINDOW_TOKENS, &[704, 705, 706, 707, 722, 723, 724, 725]),
            state_group_store(2, &[707, 725]),
            full_attention_store(NS_BOTH, 0, None, &prompt[..8 * BLOCK_SIZE], 700),
            full_attention_store(NS_LORA_OTHER_SALT, 0, None, &prompt[..6 * BLOCK_SIZE], 720),
        ],
    );
    assert_eq!(admit(&feed2, id2, &w2_batch), BatchOutcome::Applied);
    assert_eq!(capped_depths(&index, w2, &prompt, NS_BOTH), (8, 8));
    assert_eq!(
        capped_depths(&index, w2, &prompt, NS_LORA_OTHER_SALT),
        (6, 6)
    );

    let pre1 = live_batch(
        10,
        vec![
            window_group_store(1, WINDOW_TOKENS, &[806, 807, 808, 809]),
            state_group_store(2, &[809]),
            full_attention_store(NS_BOTH, 0, None, &prompt, 800),
        ],
    );
    let pre2 = live_batch(
        11,
        vec![
            full_attention_store(NS_BOTH, 0, None, &shorter, 820),
            window_group_store(1, WINDOW_TOKENS, &[820, 821, 822, 823]),
            state_group_store(2, &[823]),
        ],
    );
    let pre3 = live_batch(
        12,
        vec![
            full_attention_store(NS_LORA, 0, None, &shorter, 830),
            window_group_store(1, WINDOW_TOKENS, &[830, 831, 832, 833]),
            state_group_store(2, &[833]),
            full_attention_store(NS_LORA_OTHER_SALT, 0, None, &prompt, 840),
            window_group_store(1, WINDOW_TOKENS, &[846, 847, 848, 849]),
            state_group_store(2, &[849]),
        ],
    );
    for batch in [&pre1, &pre2, &pre3] {
        assert_eq!(admit(&feed1, id1, batch), BatchOutcome::Applied);
    }
    assert_eq!(capped_depths(&index, w1, &prompt, NS_BOTH), (10, 10));
    assert_eq!(
        capped_depths(&index, w1, &prompt, NS_LORA_OTHER_SALT),
        (10, 10)
    );
    assert_eq!(capped_depths(&index, w1, &shorter, NS_LORA), (4, 4));
    assert_eq!(route_ns(&policy, &workers, &prompt, NS_BOTH), 0);
    assert_eq!(route_ns(&policy, &workers, &prompt, NS_LORA_OTHER_SALT), 0);

    // Reconnect restart at seq 2 (< 12) clears pre-restart namespaces and window/state groups.
    feed1.reconnected(id1);
    let restart = live_batch(
        2,
        vec![
            full_attention_store(NS_BOTH, 0, None, &prompt, 900),
            window_group_store(1, WINDOW_TOKENS, &[900, 901, 902, 903, 904, 905]),
            state_group_store(2, &[903, 905]),
            full_attention_store(NS_BOTH, 0, None, &shorter, 920),
            window_group_store(1, WINDOW_TOKENS, &[920, 921, 922, 923]),
            state_group_store(2, &[923]),
            full_attention_store(NS_LORA_OTHER_SALT, 0, None, &prompt, 940),
            window_group_store(1, WINDOW_TOKENS, &[944, 945, 946, 947]),
            state_group_store(2, &[947]),
        ],
    );
    assert_eq!(admit(&feed1, id1, &restart), BatchOutcome::Applied);
    assert_eq!(
        feed1.cursor(id1, 0),
        Some(KvCursor {
            applied: 2,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );

    let view = index.groups().get(w1).expect("hybrid worker group view");
    assert!(view.is_complete());
    assert_eq!(index.worker_block_count(w1), 24);
    assert_eq!(view.named_blocks(), 24);
    assert_eq!(view.retained_blocks(), 14);
    assert_eq!(view.pending_blocks(), 0);
    assert_eq!(capped_depths(&index, w1, &shorter, NS_LORA), (0, 0));
    assert_eq!(capped_depths(&index, w1, &shorter, NS_BOTH), (4, 4));
    assert_eq!(capped_depths(&index, w1, &prompt, NS_BOTH), (10, 6));
    assert_eq!(
        capped_depths(&index, w1, &prompt, NS_LORA_OTHER_SALT),
        (10, 8)
    );
    assert_eq!(
        deepest_in(&index, &prompt, NS_BOTH, (1u64 << w1) | (1u64 << w2)),
        vec![(w2, 8), (w1, 6)]
    );
    assert_eq!(
        deepest_in(
            &index,
            &prompt,
            NS_LORA_OTHER_SALT,
            (1u64 << w1) | (1u64 << w2)
        ),
        vec![(w1, 8), (w2, 6)]
    );
    assert_eq!(route_ns(&policy, &workers, &prompt, NS_BOTH), 1);
    assert_eq!(route_ns(&policy, &workers, &prompt, NS_LORA_OTHER_SALT), 0);

    for other in [NS_OTHER_LORA_SALT, NS_BASE] {
        assert_eq!(capped_depths(&index, w1, &prompt, other), (0, 0));
        assert!(
            deepest_in(&index, &prompt, other, (1u64 << w1) | (1u64 << w2)).is_empty(),
            "zero overlap for peer namespace {other:?}"
        );
    }

    let equal_seq_dup = live_batch(
        2,
        vec![
            removed_event(&[923, 905, 947], Some(2)),
            window_group_store(1, WINDOW_TOKENS, &[999]),
        ],
    );
    assert_eq!(admit(&feed1, id1, &equal_seq_dup), BatchOutcome::Skipped);
    feed1.reconnected(id1);
    assert_eq!(admit(&feed1, id1, &equal_seq_dup), BatchOutcome::Skipped);
    assert_eq!(capped_depths(&index, w1, &shorter, NS_BOTH), (4, 4));
    assert_eq!(capped_depths(&index, w1, &prompt, NS_BOTH), (10, 6));
    assert_eq!(
        capped_depths(&index, w1, &prompt, NS_LORA_OTHER_SALT),
        (10, 8)
    );
    assert_eq!(view.pending_blocks(), 0);

    // Evicting state block 905 tightens NS_BOTH from depth 6 to 4 without affecting peer caps.
    let state_evict = live_batch(3, vec![removed_event(&[905], Some(2))]);
    assert_eq!(admit(&feed1, id1, &state_evict), BatchOutcome::Applied);
    assert_eq!(index.worker_block_count(w1), 24);
    assert_eq!(capped_depths(&index, w1, &prompt, NS_BOTH), (10, 4));
    assert_eq!(
        deepest_in(&index, &prompt, NS_BOTH, 1u64 << w1),
        vec![(w1, 4)]
    );
    assert_eq!(
        capped_depths(&index, w1, &prompt, NS_LORA_OTHER_SALT),
        (10, 8)
    );
    assert_eq!(
        deepest_in(
            &index,
            &prompt,
            NS_LORA_OTHER_SALT,
            (1u64 << w1) | (1u64 << w2)
        ),
        vec![(w1, 8), (w2, 6)]
    );
    assert_eq!(route_ns(&policy, &workers, &prompt, NS_LORA_OTHER_SALT), 0);
    assert_eq!(capped_depths(&index, w1, &shorter, NS_BOTH), (4, 4));
    assert_eq!(
        capped_depths(&index, w1, &prompt, NS_OTHER_LORA_SALT),
        (0, 0)
    );
    assert_eq!(capped_depths(&index, w1, &prompt, NS_BASE), (0, 0));

    // Re-storing only state block 905 returns NS_BOTH to 6, proving window block 905 survived.
    let state_restore = live_batch(4, vec![state_group_store(2, &[905])]);
    assert_eq!(admit(&feed1, id1, &state_restore), BatchOutcome::Applied);
    assert_eq!(index.worker_block_count(w1), 24);
    assert_eq!(capped_depths(&index, w1, &prompt, NS_BOTH), (10, 6));
    assert_eq!(
        deepest_in(&index, &prompt, NS_BOTH, (1u64 << w1) | (1u64 << w2)),
        vec![(w2, 8), (w1, 6)]
    );
    assert_eq!(
        capped_depths(&index, w1, &prompt, NS_LORA_OTHER_SALT),
        (10, 8)
    );
    assert_eq!(view.retained_blocks(), 14);
}

#[test]
fn missing_parent_store_matches_reference_without_rerooting() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let mut reference = ReferenceIndexer::new();
    let (feed, id, w1) = open_worker(&sink, &index, W1_URL);

    let root_tokens = tokens_for(1, 1);
    let orphan_tokens = tokens_for(1, 100);
    let init = live_batch(1, vec![stored_in_ns(NS_BASE, None, &root_tokens, 10)]);
    assert_eq!(admit(&feed, id, &init), BatchOutcome::Applied);
    reference_apply(&mut reference, w1, &init);

    let orphan = live_batch(
        2,
        vec![stored_in_ns(NS_BASE, Some(999), &orphan_tokens, 20)],
    );
    assert_eq!(admit(&feed, id, &orphan), BatchOutcome::Applied);
    reference_apply(&mut reference, w1, &orphan);

    assert_ns_parity(&index, &reference, w1, &orphan_tokens, &[(NS_BASE, 0)]);
    assert_ns_parity(&index, &reference, w1, &root_tokens, &[(NS_BASE, 1)]);
}

#[test]
fn window_only_backfilled_snapshot_replay_matches_live_application() {
    use std::borrow::Cow;

    use engine_servicer::{
        kv_state::{LiveState, SnapshotChunks},
        kv_wire::{
            BlockHash, EventTail, Normalizer, WireBatch, WireEvent, WireRemoved, WireStored,
            WireTokens,
        },
    };
    use kv_index::compute_request_content_hashes;
    use smg_worker::kv_events::apply::{apply_events, WorkerIndexState};

    let wire_store = |hash: i64,
                      parent: Option<i64>,
                      tokens: Vec<u32>,
                      kind: Option<&'static str>,
                      window: Option<u32>| {
        WireEvent::BlockStored(WireStored {
            block_hashes: vec![BlockHash(hash)],
            parent_block_hash: parent.map(BlockHash),
            token_ids: WireTokens::Ids(tokens),
            block_size: BLOCK_SIZE as i64,
            lora_id: None,
            lora_name: None,
            cache_salt: None,
            extra_keys: None,
            tail: EventTail {
                medium: Some(Cow::Borrowed("GPU")),
                group_idx: Some(1),
                kv_cache_spec_kind: kind.map(Cow::Borrowed),
                kv_cache_spec_sliding_window: window,
                ..Default::default()
            },
        })
    };

    let tok_a = vec![1, 2, 3, 4];
    let tok_b = vec![5, 6, 7, 8];
    let tok_c = vec![9, 10, 11, 12];
    let mut prompt_ab = tok_a.clone();
    prompt_ab.extend_from_slice(&tok_b);
    let hashes_ab = compute_request_content_hashes(&prompt_ab, BLOCK_SIZE);

    let mut normalizer = Normalizer::new();
    let mut event_id = 0u64;
    let b1 = normalizer.normalize_batch(
        WireBatch {
            ts: 1.0,
            events: vec![wire_store(10, None, tok_a, None, None)],
            dp_rank: Some(0),
        },
        1,
        &mut event_id,
    );
    let b2 = normalizer.normalize_batch(
        WireBatch {
            ts: 2.0,
            events: vec![
                wire_store(20, Some(10), tok_b.clone(), None, None),
                wire_store(20, Some(10), tok_b, None, None),
                wire_store(30, None, tok_c, Some("sliding_window"), Some(128)),
            ],
            dp_rank: Some(0),
        },
        2,
        &mut event_id,
    );

    let mut state = LiveState::new();
    state.apply(&b1);
    state.apply(&b2);
    let snapshot: Vec<_> = SnapshotChunks::at(state.snapshot(), 2, 2.0, 0).collect();

    let live_index = KvIndex::chain();
    let live_w = live_index
        .intern_worker("grpc://live:9000")
        .expect("worker id");
    let mut live_wb = WorkerIndexState::default();
    apply_events(&b1.events, live_w, &live_index, &mut live_wb);
    apply_events(&b2.events, live_w, &live_index, &mut live_wb);

    let replay_index = KvIndex::chain();
    let replay_w = replay_index
        .intern_worker("grpc://replay:9000")
        .expect("worker id");
    assert_eq!(live_w, replay_w);
    let mut replay_wb = WorkerIndexState::default();
    for chunk in &snapshot {
        apply_events(&chunk.events, replay_w, &replay_index, &mut replay_wb);
    }

    assert_eq!(replay_wb.counters.parentless_stores, 0);
    assert_eq!(replay_index.debug_blocks(), live_index.debug_blocks());
    assert_eq!(
        live_index
            .find_matches(&hashes_ab, false)
            .scores
            .get(&live_w)
            .copied(),
        Some(2)
    );
    assert_eq!(
        replay_index
            .find_matches(&hashes_ab, false)
            .scores
            .get(&replay_w)
            .copied(),
        Some(2)
    );

    let remove_b = normalizer.normalize_batch(
        WireBatch {
            ts: 3.0,
            events: vec![WireEvent::BlockRemoved(WireRemoved {
                block_hashes: vec![BlockHash(20)],
                tail: EventTail {
                    medium: Some(Cow::Borrowed("GPU")),
                    group_idx: Some(1),
                    ..Default::default()
                },
            })],
            dp_rank: Some(0),
        },
        3,
        &mut event_id,
    );

    // One removal of B must keep its second live copy on both live and replayed indexes.
    apply_events(&remove_b.events, live_w, &live_index, &mut live_wb);
    apply_events(&remove_b.events, replay_w, &replay_index, &mut replay_wb);
    assert_eq!(
        live_index
            .find_matches(&hashes_ab, false)
            .scores
            .get(&live_w)
            .copied(),
        Some(2)
    );
    assert_eq!(
        replay_index
            .find_matches(&hashes_ab, false)
            .scores
            .get(&replay_w)
            .copied(),
        Some(2),
        "single removal after window-only snapshot replay must keep the second copy of B"
    );
    assert_eq!(replay_index.debug_blocks(), live_index.debug_blocks());

    // The second removal evicts B on both indexes.
    apply_events(&remove_b.events, live_w, &live_index, &mut live_wb);
    apply_events(&remove_b.events, replay_w, &replay_index, &mut replay_wb);
    assert_eq!(
        live_index
            .find_matches(&hashes_ab, false)
            .scores
            .get(&live_w)
            .copied(),
        Some(1)
    );
    assert_eq!(
        replay_index
            .find_matches(&hashes_ab, false)
            .scores
            .get(&replay_w)
            .copied(),
        Some(1)
    );
    assert_eq!(replay_index.debug_blocks(), live_index.debug_blocks());
}

fn open_labeled_worker(
    sink: &Arc<IndexSink>,
    index: &Arc<KvIndex>,
    url: &str,
    uses_mamba: Option<&str>,
) -> (Arc<OpenRow>, RowId, u32) {
    let mut builder = BasicWorkerBuilder::new(url);
    if let Some(value) = uses_mamba {
        builder = builder.label("uses_mamba_radix_cache", value);
        if value == "true" {
            builder = builder.label("mamba_path_state_cap", "1");
        }
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    let row = sink
        .open_with_worker(Arc::clone(index), UNKNOWN_MODEL_ID, url, None, worker, None)
        .expect("worker interned in index");
    let (feed, id) = row.into_feed();
    let worker_id = index.worker_id(url).expect("interned worker id");
    (feed, id, worker_id)
}

#[test]
fn sglang_recurrent_state_without_cache_groups_caps_to_leaves_and_branches() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed_a, id_a, w_a) = open_labeled_worker(&sink, &index, W1_URL, Some("true"));
    let (feed_b, id_b, w_b) = open_labeled_worker(&sink, &index, W2_URL, Some("true"));
    let plain_url = "grpc://w3:9000";
    let (feed_plain, id_plain, w_plain) =
        open_labeled_worker(&sink, &index, plain_url, Some("false"));

    let full = tokens_for(6, 100);
    let prefix = &full[..3 * BLOCK_SIZE];
    let branch_tail = tokens_for(2, 900);

    assert_eq!(
        admit(
            &feed_a,
            id_a,
            &live_batch(1, vec![stored_in_ns(NS_BASE, None, &full, 10)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(
            &feed_b,
            id_b,
            &live_batch(1, vec![stored_in_ns(NS_BASE, None, prefix, 100)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(
            &feed_plain,
            id_plain,
            &live_batch(1, vec![stored_in_ns(NS_BASE, None, &full, 200)])
        ),
        BatchOutcome::Applied
    );

    assert!(
        index.groups().get(w_plain).is_none(),
        "plain transformer without cache groups creates no group view"
    );

    assert_eq!(
        capped_depths(&index, w_a, &full, NS_BASE),
        (6, 6),
        "exact match at request end hits leaf state"
    );
    assert_eq!(
        capped_depths(&index, w_a, prefix, NS_BASE),
        (3, 0),
        "interior prefix without a branch has no usable recurrent state"
    );
    assert_eq!(
        capped_depths(&index, w_b, prefix, NS_BASE),
        (3, 3),
        "worker whose request ended at prefix has a usable leaf state"
    );

    let hashes = namespaced_request_content_hashes(prefix, BLOCK_SIZE, None, None);
    let mut overlap = index.find_matches(&hashes, false);
    let _ = index.cap_by_groups(&hashes, BLOCK_SIZE, &mut overlap);
    assert_eq!(overlap.scores.get(&w_a).copied(), None);
    assert_eq!(overlap.scores.get(&w_b).copied(), Some(3));
    assert_eq!(overlap.scores.get(&w_plain).copied(), Some(3));

    let (policy, workers) = policy_for(&index, 0);
    assert_eq!(
        route_ns(&policy, &workers, prefix, NS_BASE),
        1,
        "classic cache_aware picks worker B with usable state over worker A with unbranched text"
    );

    let mask = (1u64 << w_a) | (1u64 << w_b);
    assert_eq!(
        deepest_in(&index, prefix, NS_BASE, mask),
        vec![(w_b, 3)],
        "Grand Central deepest_within_groups picks worker B with usable state"
    );

    // Second request branches off at block 2 (seq 12): block 2 gains a recurrent state.
    assert_eq!(
        admit(
            &feed_a,
            id_a,
            &live_batch(2, vec![stored_in_ns(NS_BASE, Some(12), &branch_tail, 20)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        capped_depths(&index, w_a, prefix, NS_BASE),
        (3, 3),
        "after a second request branches off, the branch point becomes usable"
    );
    assert_eq!(
        capped_depths(&index, w_a, &full[..5 * BLOCK_SIZE], NS_BASE),
        (5, 3),
        "longer unbranched prefix caps back to the rightmost branch checkpoint"
    );

    // Explicit mamba cache group preserves valid hits even on a worker with uses_mamba_radix_cache.
    let grouped_url = "grpc://w4:9000";
    let (feed_g, id_g, w_g) = open_labeled_worker(&sink, &index, grouped_url, Some("true"));
    assert_eq!(
        admit(
            &feed_g,
            id_g,
            &live_batch(
                1,
                vec![
                    full_attention_store(NS_BASE, 0, None, &full, 300),
                    state_group_store(2, &[302]),
                ],
            )
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        capped_depths(&index, w_g, prefix, NS_BASE),
        (3, 3),
        "explicit mamba cache group keeps its checkpoint hit"
    );
    assert_eq!(
        capped_depths(&index, w_g, &full, NS_BASE),
        (6, 3),
        "explicit mamba cache group still caps past its rightmost checkpoint"
    );
}

fn open_worker_with_labels(
    sink: &Arc<IndexSink>,
    index: &Arc<KvIndex>,
    url: &str,
    rank: Option<usize>,
    labels: &[(&str, &str)],
) -> (Arc<OpenRow>, RowId, u32) {
    let mut builder = BasicWorkerBuilder::new(url);
    for &(k, v) in labels {
        builder = builder.label(k, v);
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    let row = sink
        .open_with_worker(Arc::clone(index), UNKNOWN_MODEL_ID, url, rank, worker, None)
        .expect("worker interned");
    let (feed, id) = row.into_feed();
    let worker_id = index.worker_id(url).expect("interned worker id");
    (feed, id, worker_id)
}

fn overlap_after_cap(index: &KvIndex, worker: u32, tokens: &[u32], ns: Namespace) -> (u32, u32) {
    let hashes = namespaced_request_content_hashes(tokens, BLOCK_SIZE, ns.0, ns.1);
    let mut overlap = index.find_matches(&hashes, false);
    let uncapped = overlap.scores.get(&worker).copied().unwrap_or(0);
    let _ = index.cap_by_groups(&hashes, BLOCK_SIZE, &mut overlap);
    (uncapped, overlap.scores.get(&worker).copied().unwrap_or(0))
}

#[tokio::test]
async fn inferred_state_gates_on_per_path_cap_one_and_trace_omits_group_zero() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let full = tokens_for(6, 300);
    let prefix = &full[..3 * BLOCK_SIZE];

    for (idx, labels) in [
        &[("uses_mamba_radix_cache", "true")][..],
        &[
            ("uses_mamba_radix_cache", "true"),
            ("mamba_path_state_cap", "2"),
            ("hybrid_cache_checkpoints_level", "2"),
            ("hybrid_cache_checkpoint_policy", "both"),
        ][..],
        &[
            ("uses_mamba_radix_cache", "true"),
            ("mamba_path_state_cap", "-1"),
            ("hybrid_cache_checkpoints_level", "3"),
        ][..],
        &[
            ("uses_mamba_radix_cache", "true"),
            ("mamba_path_state_cap", "1"),
            ("hybrid_cache_checkpoints_level", "2"),
            ("hybrid_cache_checkpoint_policy", "prefill"),
        ][..],
    ]
    .into_iter()
    .enumerate()
    {
        let url = format!("grpc://uncapped-{idx}:9000");
        let (feed, id, wid) = open_worker_with_labels(&sink, &index, &url, None, labels);
        assert_eq!(
            admit(
                &feed,
                id,
                &live_batch(
                    1,
                    vec![stored_in_ns(NS_BASE, None, &full, 10 + idx as i64 * 10)]
                )
            ),
            BatchOutcome::Applied
        );
        assert!(
            index.groups().get(wid).is_none(),
            "case {idx} stays uncapped"
        );
        assert_eq!(overlap_after_cap(&index, wid, prefix, NS_BASE), (3, 3));
    }

    // Inferred cap must not report group 0 in GroupCap or cache_trace.
    let (feed_cap, id_cap, w_cap) = open_worker_with_labels(
        &sink,
        &index,
        "grpc://cap1:9000",
        None,
        &[
            ("uses_mamba_radix_cache", "true"),
            ("mamba_path_state_cap", "1"),
        ],
    );
    let branch_tail = tokens_for(2, 950);
    assert_eq!(
        admit(
            &feed_cap,
            id_cap,
            &live_batch(1, vec![stored_in_ns(NS_BASE, None, &full, 500)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(
            &feed_cap,
            id_cap,
            &live_batch(2, vec![stored_in_ns(NS_BASE, Some(502), &branch_tail, 600)])
        ),
        BatchOutcome::Applied
    );
    let query = &full[..5 * BLOCK_SIZE];
    let hashes = namespaced_request_content_hashes(query, BLOCK_SIZE, None, None);
    let mut overlap = index.find_matches(&hashes, false);
    let caps = index.cap_by_groups(&hashes, BLOCK_SIZE, &mut overlap);
    let cap = caps
        .iter()
        .find(|c| c.worker == w_cap)
        .expect("inferred cap recorded");
    assert_eq!(cap.group, kv_index::INFERRED_STATE_GROUP);

    let rows = cache_trace::scope(true, async {
        let workers = make_workers(&["grpc://cap1:9000"]);
        let (policy, _) = policy_for(&index, 0);
        let picked = policy.select_worker(
            &workers,
            &SelectWorkerInfo {
                tokens: Some(query),
                ..Default::default()
            },
        );
        cache_trace::selection("cache_aware", "test", &workers, picked);
        cache_trace::captured_selections()
    })
    .await;
    let pred = &rows[0]["prediction"];
    assert_eq!(pred["uncapped_blocks"], 5);
    assert!(
        pred.get("capped_by_group").is_none(),
        "inferred cap must not emit engine group 0: {pred}"
    );
}

#[test]
fn unpinned_dp_worker_isolates_inferred_topology_and_removals_per_rank() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let (feed, id, wid) = open_worker_with_labels(
        &sink,
        &index,
        "grpc://unpinned:9000",
        None,
        &[
            ("uses_mamba_radix_cache", "true"),
            ("mamba_path_state_cap", "1"),
        ],
    );

    let ab = tokens_for(2, 100);
    let mut abc = ab.clone();
    abc.extend_from_slice(&tokens_for(1, 500));
    let mut abd = ab.clone();
    abd.extend_from_slice(&tokens_for(1, 600));

    let ranked = |seq: u64, rank: i32, events: Vec<KvCacheEvent>| KvEventBatch {
        dp_rank: Some(rank),
        ..live_batch(seq, events)
    };
    assert_eq!(
        admit(
            &feed,
            id,
            &ranked(1, 0, vec![stored_in_ns(NS_BASE, None, &abc, 10)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(
            &feed,
            id,
            &ranked(
                1,
                1,
                vec![
                    stored_in_ns(NS_BASE, None, &ab, 10),
                    stored_in_ns(NS_BASE, Some(11), &tokens_for(1, 600), 20),
                ]
            )
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        capped_depths(&index, wid, &ab, NS_BASE),
        (2, 0),
        "disjoint tails on two ranks must not infer a branch at AB"
    );

    // Removing C on rank 0 leaves rank 0 with a real leaf at B, preserved beside rank 1's D.
    assert_eq!(
        admit(&feed, id, &ranked(2, 0, vec![removed_event(&[12], None)])),
        BatchOutcome::Applied
    );
    assert_eq!(capped_depths(&index, wid, &ab, NS_BASE), (2, 2));

    // Removing B on rank 0 drops rank 0's leaf at B even while rank 1 still holds B.
    assert_eq!(
        admit(&feed, id, &ranked(3, 0, vec![removed_event(&[11], None)])),
        BatchOutcome::Applied
    );
    assert_eq!(capped_depths(&index, wid, &ab, NS_BASE), (2, 1));
}

#[test]
fn same_url_dp_member_replacement_updates_inferred_state_and_requests_resync() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let engine = "grpc://dp-host:9000";
    let pending = sink.prepare_engine(engine);
    let r0_url = "grpc://dp-host:9000#0";
    let r1_url = "grpc://dp-host:9000#1";

    let w0: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(r0_url).build());
    let row = sink
        .open_with_worker(
            Arc::clone(&index),
            UNKNOWN_MODEL_ID,
            r0_url,
            Some(0),
            w0,
            Some(pending),
        )
        .expect("carrier open");
    let (feed, id) = row.into_feed();

    let w1_plain: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(r1_url).build());
    sink.enroll_member_with_worker(engine, r1_url, Some(1), w1_plain);
    let w1_id = index.worker_id(r1_url).expect("rank 1 interned");

    let full = tokens_for(4, 200);
    let prefix = &full[..2 * BLOCK_SIZE];
    let r1_batch = |seq: u64, events: Vec<KvCacheEvent>| KvEventBatch {
        dp_rank: Some(1),
        ..live_batch(seq, events)
    };
    assert_eq!(
        admit(
            &feed,
            id,
            &r1_batch(1, vec![stored_in_ns(NS_BASE, None, &full, 10)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(sink.resync_requested(id), 0);

    // Enabling inference on a populated same-URL replacement must request resync and apply after reset.
    let w1_hybrid: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(r1_url)
            .label("uses_mamba_radix_cache", "true")
            .label("mamba_path_state_cap", "1")
            .build(),
    );
    sink.enroll_member_with_worker(engine, r1_url, Some(1), w1_hybrid);
    assert_eq!(sink.resync_requested(id), 1);
    let _ = feed.take_resync(id);
    assert_eq!(
        admit(
            &feed,
            id,
            &r1_batch(1, vec![stored_in_ns(NS_BASE, None, &full, 10)])
        ),
        BatchOutcome::Applied
    );
    assert_eq!(capped_depths(&index, w1_id, prefix, NS_BASE), (2, 0));

    // Disabling inference on a populated same-URL replacement lifts the cap immediately without resync.
    let w1_plain_again: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(r1_url).build());
    sink.enroll_member_with_worker(engine, r1_url, Some(1), w1_plain_again);
    assert_eq!(sink.resync_requested(id), 1);
    assert!(index.groups().is_empty());
    assert_eq!(overlap_after_cap(&index, w1_id, prefix, NS_BASE), (2, 2));
}
