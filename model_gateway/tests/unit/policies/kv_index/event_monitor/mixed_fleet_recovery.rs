use std::sync::Arc;

use kv_index::{
    compute_request_content_hashes, salt::request_content_hashes_with_seed, ContentHash,
};
use openai_protocol::{
    common::CachePartition,
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent, KvEventBatch,
    KvSnapshotChunk,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        batch_facts, batch_rank,
        port::{BatchOutcome, KvCursor, KvEventSink, ResyncReason},
    },
};

use super::super::{
    index_sink::{IndexSink, OpenRow, RowId},
    KvEventMonitor,
};
use crate::{
    policies::{
        kv_index::index_backend::KvIndex, CacheAwareConfig, CacheAwarePolicy, CacheNamespace,
        LoadBalancingPolicy, SelectWorkerInfo,
    },
    routers::grpc::backend_client::BasicWorkerBuilder,
};

const BLOCK_SIZE: usize = 4;

fn grpc_worker_for_model(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn dp_rank_worker(engine_url: &str, model: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(engine_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .dp_config(rank, size)
            .build(),
    )
}

fn approx_worker(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn policy_with_monitor(
    model: &str,
) -> (
    CacheAwarePolicy,
    Arc<KvEventMonitor>,
    Arc<KvIndex>,
    Arc<IndexSink>,
) {
    let monitor = Arc::new(KvEventMonitor::new());
    let index = Arc::new(KvIndex::chain());
    monitor
        .indexers
        .insert(model.to_string(), Arc::clone(&index));
    let sink = Arc::new(IndexSink::new(Arc::clone(&monitor.block_sizes)));
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        block_size: BLOCK_SIZE,
        ..Default::default()
    });
    policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));
    (policy, monitor, index, sink)
}

fn stored_event(
    seq_hashes: &[i64],
    tokens: &[u32],
    parent: Option<i64>,
    lora_name: Option<&str>,
    cache_salt: Option<&str>,
) -> KvCacheEvent {
    let (chunks, remainder) = tokens.as_chunks::<BLOCK_SIZE>();
    assert!(remainder.is_empty());
    assert_eq!(chunks.len(), seq_hashes.len());
    KvCacheEvent {
        event_id: seq_hashes[0] as u64,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: seq_hashes
                .iter()
                .zip(chunks)
                .map(|(&hash, block_tokens)| KvBlock {
                    block_hash: hash,
                    token_ids: block_tokens.to_vec(),
                    block_size: BLOCK_SIZE as i32,
                    ..Default::default()
                })
                .collect(),
            parent_block_hash: parent,
            lora_name: lora_name.map(str::to_string),
            cache_salt: cache_salt.map(str::to_string),
            ..Default::default()
        })),
    }
}

fn removed_event(seq_hashes: &[i64]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: seq_hashes[0] as u64,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: seq_hashes.to_vec(),
            ..Default::default()
        })),
    }
}

fn live_batch(seq: u64, dp_rank: Option<i32>, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: seq,
        dp_rank,
        events,
        ..Default::default()
    }
}

fn snapshot_chunk(
    seq: u64,
    dp_rank: Option<i32>,
    index: u32,
    count: u32,
    blocks: u64,
    events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    KvEventBatch {
        sequence_number: seq,
        dp_rank,
        events,
        snapshot: Some(KvSnapshotChunk {
            index,
            count,
            blocks,
            unknown_before: 0,
        }),
        ..Default::default()
    }
}

fn admit_batch(feed: &OpenRow, row_id: RowId, batch: &KvEventBatch) -> BatchOutcome {
    let rank = batch_rank(batch).expect("valid dp_rank");
    feed.admit(row_id, rank, batch_facts(batch), batch)
}

fn select_for(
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
        .expect("a healthy worker is selected")
}

fn derive_namespace(lora_path: Option<&str>, cache_salt: Option<&str>) -> CacheNamespace {
    CacheNamespace::derive(&CachePartition {
        cache_salt,
        extra_key: None,
        lora_path,
    })
    .expect("non-empty cache partition")
}

fn plain_hashes(tokens: &[u32]) -> Vec<ContentHash> {
    compute_request_content_hashes(tokens, BLOCK_SIZE)
}

#[test]
fn mixed_pool_falls_back_to_token_tree_when_resync_or_restart_empties_event_index_and_restores_on_snapshot(
) {
    const MODEL: &str = "mixed-fallback-m";
    let (policy, _monitor, index, sink) = policy_with_monitor(MODEL);
    let worker_a = grpc_worker_for_model("grpc://event-a:9000", MODEL);
    let worker_b = approx_worker("http://approx-b:8000", MODEL);
    let worker_c = approx_worker("http://approx-c:8000", MODEL);
    let workers = vec![
        Arc::clone(&worker_a),
        Arc::clone(&worker_b),
        Arc::clone(&worker_c),
    ];
    policy.init_workers(&workers);

    let prefix = [10u32, 11, 12, 13, 14, 15, 16, 17];
    // Pre-populate worker B's approximate TokenTree while the event index is empty.
    assert_eq!(
        select_for(&policy, &[Arc::clone(&worker_b)], &prefix, None),
        0
    );

    // Distinct loads below spill margin ensure each routing path lands on a unique worker:
    // event hit -> A (1), TokenTree fallback hit -> B (2), uncached miss -> C (0).
    worker_a.increment_load();
    worker_b.increment_load();
    worker_b.increment_load();

    let (feed, row_id) = sink
        .open(Arc::clone(&index), MODEL, worker_a.url(), None, None)
        .expect("intern worker A")
        .into_feed();
    let worker_a_id = index.worker_id(worker_a.url()).expect("worker A interned");

    // Phase 1: event-driven routing prefers worker A once its event index holds the prefix.
    let fill = live_batch(
        5,
        None,
        vec![stored_event(&[1, 2], &prefix, None, None, None)],
    );
    assert_eq!(admit_batch(&feed, row_id, &fill), BatchOutcome::Applied);
    assert!(!index.is_empty());
    assert_eq!(select_for(&policy, &workers, &prefix, None), 0);

    // Phase 2a: OutOfRange resync empties worker A and falls back to worker B's TokenTree.
    feed.resync(row_id, None, ResyncReason::OutOfRange);
    assert!(index.is_empty());
    assert_eq!(index.worker_block_count(worker_a_id), 0);
    assert_eq!(select_for(&policy, &workers, &prefix, None), 1);

    // Phase 3a: replacement snapshot repopulates worker A and restores event-driven routing.
    let snap_a = snapshot_chunk(
        10,
        None,
        0,
        1,
        2,
        vec![stored_event(&[11, 12], &prefix, None, None, None)],
    );
    assert_eq!(admit_batch(&feed, row_id, &snap_a), BatchOutcome::Applied);
    assert!(!index.is_empty());
    assert_eq!(index.worker_block_count(worker_a_id), 2);
    assert_eq!(select_for(&policy, &workers, &prefix, None), 0);

    // Phase 2b: publisher restart clearing worker A also falls back cleanly to TokenTree.
    feed.reconnected(row_id);
    assert_eq!(
        admit_batch(&feed, row_id, &live_batch(0, None, Vec::new())),
        BatchOutcome::Applied
    );
    assert!(index.is_empty());
    assert_eq!(select_for(&policy, &workers, &prefix, None), 1);

    // Phase 3b: second replacement snapshot restores routing to worker A again.
    let snap_b = snapshot_chunk(
        12,
        None,
        0,
        1,
        2,
        vec![stored_event(&[21, 22], &prefix, None, None, None)],
    );
    assert_eq!(admit_batch(&feed, row_id, &snap_b), BatchOutcome::Applied);
    assert_eq!(select_for(&policy, &workers, &prefix, None), 0);
    assert_eq!(
        feed.cursor(row_id, 0),
        Some(KvCursor {
            applied: 12,
            replay_pending: false,
            degraded: false,
        })
    );
}

#[test]
fn single_dp_rank_restart_isolates_sibling_rank_routing_in_mixed_pool_and_restores_on_snapshot() {
    const MODEL: &str = "mixed-dp-m";
    const ENGINE: &str = "grpc://dp-mixed:9000";
    let (policy, _monitor, index, sink) = policy_with_monitor(MODEL);
    let rank0 = dp_rank_worker(ENGINE, MODEL, 0, 2);
    let rank1 = dp_rank_worker(ENGINE, MODEL, 1, 2);
    let worker_b = approx_worker("http://approx-dp-b:8000", MODEL);
    let workers = vec![
        Arc::clone(&rank0),
        Arc::clone(&rank1),
        Arc::clone(&worker_b),
    ];
    policy.init_workers(&workers);

    // Non-event worker B stays idle so misses land on B while event hits beat B's load.
    rank0.increment_load();
    rank1.increment_load();

    let pending = sink.prepare_engine(ENGINE);
    let (feed, row_id) = sink
        .open(
            Arc::clone(&index),
            MODEL,
            rank0.url(),
            Some(0),
            Some(pending),
        )
        .expect("intern rank 0")
        .into_feed();
    assert!(!sink.enroll_member(ENGINE, rank1.url(), Some(1)));

    let rank0_id = index.worker_id(rank0.url()).expect("rank 0 interned");
    let rank1_id = index.worker_id(rank1.url()).expect("rank 1 interned");
    let p0 = [101u32, 102, 103, 104, 105, 106, 107, 108];
    let p1 = [201u32, 202, 203, 204, 205, 206, 207, 208];

    assert_eq!(
        admit_batch(
            &feed,
            row_id,
            &live_batch(
                5,
                Some(0),
                vec![stored_event(&[10, 11], &p0, None, None, None)]
            ),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit_batch(
            &feed,
            row_id,
            &live_batch(
                5,
                Some(1),
                vec![stored_event(&[20, 21], &p1, None, None, None)]
            ),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(select_for(&policy, &workers, &p0, None), 0);
    assert_eq!(select_for(&policy, &workers, &p1, None), 1);

    // Restart only rank 0: rank 1 keeps its blocks and continues winning P1 over worker B.
    assert_eq!(
        admit_batch(&feed, row_id, &live_batch(1, Some(0), Vec::new())),
        BatchOutcome::Applied
    );
    assert_eq!(index.worker_block_count(rank0_id), 0);
    assert_eq!(index.worker_block_count(rank1_id), 2);
    assert!(index
        .find_matches(&plain_hashes(&p0), false)
        .scores
        .is_empty());
    assert_eq!(
        index
            .find_matches(&plain_hashes(&p1), false)
            .scores
            .get(&rank1_id),
        Some(&2)
    );
    assert_eq!(select_for(&policy, &workers, &p1, None), 1);
    assert_eq!(select_for(&policy, &workers, &p0, None), 2);

    // Rebuild the shared DP engine state via a 2-chunk snapshot covering both ranks.
    let chunk0 = snapshot_chunk(
        10,
        Some(0),
        0,
        2,
        4,
        vec![stored_event(&[30, 31], &p0, None, None, None)],
    );
    let chunk1 = snapshot_chunk(
        11,
        Some(1),
        1,
        2,
        4,
        vec![stored_event(&[40, 41], &p1, None, None, None)],
    );
    assert_eq!(admit_batch(&feed, row_id, &chunk0), BatchOutcome::Applied);
    assert_eq!(admit_batch(&feed, row_id, &chunk1), BatchOutcome::Applied);
    assert_eq!(index.worker_block_count(rank0_id), 2);
    assert_eq!(index.worker_block_count(rank1_id), 2);
    assert_eq!(select_for(&policy, &workers, &p0, None), 0);
    assert_eq!(select_for(&policy, &workers, &p1, None), 1);
    assert_eq!(
        feed.cursor(row_id, 0),
        Some(KvCursor {
            applied: 10,
            replay_pending: false,
            degraded: false,
        })
    );
    assert_eq!(
        feed.cursor(row_id, 1),
        Some(KvCursor {
            applied: 11,
            replay_pending: false,
            degraded: false,
        })
    );
}

#[test]
fn abandoned_mid_snapshot_replaced_by_complete_snapshot_leaves_no_stale_routes_in_mixed_pool() {
    const MODEL: &str = "mixed-snapshot-m";
    let (policy, _monitor, index, sink) = policy_with_monitor(MODEL);
    let worker_a = grpc_worker_for_model("grpc://snap-a:9000", MODEL);
    let worker_b = approx_worker("http://snap-b:8000", MODEL);
    let workers = vec![Arc::clone(&worker_a), Arc::clone(&worker_b)];
    policy.init_workers(&workers);
    worker_a.increment_load();

    let (feed, row_id) = sink
        .open(Arc::clone(&index), MODEL, worker_a.url(), None, None)
        .expect("intern worker A")
        .into_feed();
    let worker_a_id = index.worker_id(worker_a.url()).expect("worker A interned");

    let p_old = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let p_partial = [21u32, 22, 23, 24, 25, 26, 27, 28];
    let p_new = [41u32, 42, 43, 44, 45, 46, 47, 48];

    assert_eq!(
        admit_batch(
            &feed,
            row_id,
            &live_batch(
                1,
                None,
                vec![stored_event(&[100, 101], &p_old, None, None, None)],
            ),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(select_for(&policy, &workers, &p_old, None), 0);

    // Deliver partial chunk 0/2 without an in-band Cleared event, then abandon the snapshot.
    let partial = snapshot_chunk(
        10,
        None,
        0,
        2,
        4,
        vec![stored_event(&[200, 201], &p_partial, None, None, None)],
    );
    assert_eq!(admit_batch(&feed, row_id, &partial), BatchOutcome::Applied);
    assert_eq!(select_for(&policy, &workers, &p_partial, None), 0);

    feed.resync(row_id, None, ResyncReason::SnapshotAbandoned);
    assert_eq!(feed.cursor(row_id, 0), Some(KvCursor::default()));

    // Deliver a complete 2-chunk replacement snapshot holding only P_new.
    let repl_0 = snapshot_chunk(
        20,
        None,
        0,
        2,
        2,
        vec![stored_event(&[300], &p_new[..4], None, None, None)],
    );
    let repl_1 = snapshot_chunk(
        21,
        None,
        1,
        2,
        2,
        vec![stored_event(&[301], &p_new[4..], Some(300), None, None)],
    );
    assert_eq!(admit_batch(&feed, row_id, &repl_0), BatchOutcome::Applied);
    assert_eq!(admit_batch(&feed, row_id, &repl_1), BatchOutcome::Applied);

    assert_eq!(index.worker_block_count(worker_a_id), 2);
    assert!(index
        .find_matches(&plain_hashes(&p_old), false)
        .scores
        .is_empty());
    assert!(index
        .find_matches(&plain_hashes(&p_partial), false)
        .scores
        .is_empty());
    assert_eq!(
        index
            .find_matches(&plain_hashes(&p_new), false)
            .scores
            .get(&worker_a_id),
        Some(&2)
    );
    assert_eq!(select_for(&policy, &workers, &p_old, None), 1);
    assert_eq!(select_for(&policy, &workers, &p_partial, None), 1);
    assert_eq!(select_for(&policy, &workers, &p_new, None), 0);
    let cursor = feed.cursor(row_id, 0).expect("rank 0 cursor present");
    assert_eq!(cursor.applied, 21);
    assert!(!cursor.replay_pending);
    assert!(!cursor.degraded);
}

#[test]
fn namespaced_blocks_stay_isolated_across_gap_replay_duplicate_skip_and_restart_in_mixed_pool() {
    const MODEL: &str = "mixed-ns-m";
    let (policy, _monitor, index, sink) = policy_with_monitor(MODEL);
    let worker_a = grpc_worker_for_model("grpc://ns-a:9000", MODEL);
    let worker_b = approx_worker("http://ns-b:8000", MODEL);
    let workers = vec![Arc::clone(&worker_a), Arc::clone(&worker_b)];
    policy.init_workers(&workers);
    worker_a.increment_load();

    let (feed, row_id) = sink
        .open(Arc::clone(&index), MODEL, worker_a.url(), None, None)
        .expect("intern worker A")
        .into_feed();
    let worker_a_id = index.worker_id(worker_a.url()).expect("worker A interned");

    let tokens = [301u32, 302, 303, 304, 305, 306, 307, 308];
    let extended = [
        301u32, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312,
    ];
    let ns_1 = derive_namespace(Some("lora-1"), Some("salt-1"));
    let ns_2 = derive_namespace(Some("lora-2"), Some("salt-2"));

    let b1 = live_batch(
        1,
        None,
        vec![stored_event(
            &[101, 102],
            &tokens,
            None,
            Some("lora-1"),
            Some("salt-1"),
        )],
    );
    assert_eq!(admit_batch(&feed, row_id, &b1), BatchOutcome::Applied);
    assert_eq!(select_for(&policy, &workers, &tokens, Some(ns_1)), 0);
    assert_eq!(select_for(&policy, &workers, &tokens, Some(ns_2)), 1);
    assert_eq!(select_for(&policy, &workers, &tokens, None), 1);

    let b2 = live_batch(
        2,
        None,
        vec![stored_event(
            &[201, 202],
            &tokens,
            None,
            Some("lora-2"),
            Some("salt-2"),
        )],
    );
    let b3 = live_batch(
        3,
        None,
        vec![stored_event(
            &[203],
            &extended[8..],
            Some(202),
            Some("lora-2"),
            Some("salt-2"),
        )],
    );
    assert_eq!(
        admit_batch(&feed, row_id, &b3),
        BatchOutcome::Gap {
            expected: 2,
            received: 3,
        }
    );
    feed.reconnected(row_id);
    assert_eq!(admit_batch(&feed, row_id, &b2), BatchOutcome::Applied);
    assert_eq!(admit_batch(&feed, row_id, &b3), BatchOutcome::Applied);

    // A stale duplicate carrying a removal must be skipped without evicting namespace 2.
    let stale_dup = live_batch(2, None, vec![removed_event(&[201, 202])]);
    assert_eq!(
        admit_batch(&feed, row_id, &stale_dup),
        BatchOutcome::Skipped
    );
    assert_eq!(
        feed.cursor(row_id, 0),
        Some(KvCursor {
            applied: 3,
            replay_pending: false,
            degraded: false,
        })
    );
    assert_eq!(select_for(&policy, &workers, &tokens, Some(ns_1)), 0);
    assert_eq!(select_for(&policy, &workers, &extended, Some(ns_2)), 0);
    assert_eq!(select_for(&policy, &workers, &tokens, None), 1);

    // Publisher restart clears namespace 1 and restores only namespace 2.
    feed.reconnected(row_id);
    let restart_b1 = live_batch(
        1,
        None,
        vec![stored_event(
            &[301, 302],
            &tokens,
            None,
            Some("lora-2"),
            Some("salt-2"),
        )],
    );
    assert_eq!(
        admit_batch(&feed, row_id, &restart_b1),
        BatchOutcome::Applied
    );
    assert_eq!(index.worker_block_count(worker_a_id), 2);
    let hashes_1 = request_content_hashes_with_seed(&tokens, BLOCK_SIZE, ns_1.event_seed());
    let hashes_2 = request_content_hashes_with_seed(&tokens, BLOCK_SIZE, ns_2.event_seed());
    assert!(index.find_matches(&hashes_1, false).scores.is_empty());
    assert_eq!(
        index
            .find_matches(&hashes_2, false)
            .scores
            .get(&worker_a_id),
        Some(&2)
    );
    assert_eq!(select_for(&policy, &workers, &tokens, Some(ns_2)), 0);
    assert_eq!(select_for(&policy, &workers, &tokens, Some(ns_1)), 1);
    assert_eq!(select_for(&policy, &workers, &tokens, None), 1);
    assert_eq!(
        feed.cursor(row_id, 0),
        Some(KvCursor {
            applied: 1,
            replay_pending: false,
            degraded: false,
        })
    );
}
