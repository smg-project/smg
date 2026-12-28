use std::sync::Arc;

use dashmap::DashMap;
use kv_index::ChainIndexStats;
use smg_worker::kv_events::{
    batch_rank,
    port::{BatchOutcome as SinkOutcome, KvCursor, KvEventSink},
    MemberEnroll,
};

use super::*;
use crate::policies::kv_index::event_monitor::index_sink::{IndexSink, OpenRow, RowId};

const CHAIN_LEN: usize = 8;
const CYCLES: u64 = 6;
const RUNS_PER_POPULATE: usize = 5;
const BLOCKS_PER_POPULATE: usize = CHAIN_LEN * RUNS_PER_POPULATE;
// Per-index `RandomState` root-shard placement can promote rank-0's inline root to a 4-slot table.
const ROOT_TABLE_4_SLOTS: usize = 80;
const ROOT_TABLE_GROWTH_SLACK: usize = 2 * ROOT_TABLE_4_SLOTS;
const ROOT_TABLE_STEP_SLACK: usize = ROOT_TABLE_4_SLOTS;

fn open_standalone() -> (Arc<KvIndex>, Arc<OpenRow>, RowId, u32) {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let row = sink
        .open(Arc::clone(&index), "m", "grpc://w1:9000", None, None)
        .expect("intern standalone worker");
    let worker_id = index.worker_id("grpc://w1:9000").expect("worker id");
    let (feed, id) = row.into_feed();
    (index, feed, id, worker_id)
}

fn open_shared_two_ranks() -> (Arc<KvIndex>, Arc<OpenRow>, RowId, u32, u32) {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let engine = "grpc://w1:9000";
    let rank0_url = "grpc://w1:9000@0";
    let rank1_url = "grpc://w1:9000@1";
    let pending = sink.prepare_engine(engine);
    let row = sink
        .open(Arc::clone(&index), "m", rank0_url, Some(0), Some(pending))
        .expect("intern rank 0");
    assert_eq!(
        sink.enroll_member_checked(engine, rank1_url, Some(1)),
        MemberEnroll::Attached
    );
    let rank0_id = index.worker_id(rank0_url).expect("rank 0 id");
    let rank1_id = index.worker_id(rank1_url).expect("rank 1 id");
    let (feed, id) = row.into_feed();
    (index, feed, id, rank0_id, rank1_id)
}

fn admit(feed: &OpenRow, id: RowId, b: &KvEventBatch) -> SinkOutcome {
    let rank = batch_rank(b).expect("batch rank");
    feed.admit(id, rank, batch_facts(b), b)
}

fn block_ids(base: i64, len: usize) -> Vec<i64> {
    (0..len as i64).map(|offset| base + offset).collect()
}

fn content_hashes(ids: &[i64]) -> Vec<ContentHash> {
    let seed = namespace_seed(None, None);
    ids.iter()
        .map(|&id| convert_kv_block(&kv_block(id), seed).content_hash)
        .collect()
}

fn populate_chains(
    feed: &OpenRow,
    id: RowId,
    rank: Option<i32>,
    first_seq: u64,
    base_id: i64,
) -> Vec<i64> {
    let root = block_ids(base_id, CHAIN_LEN);
    let branch_a = block_ids(base_id + 100, CHAIN_LEN);
    let branch_b = block_ids(base_id + 200, CHAIN_LEN);
    let grand_a = block_ids(base_id + 300, CHAIN_LEN);
    let grand_b = block_ids(base_id + 400, CHAIN_LEN);

    let batches = [
        batch(first_seq, rank, vec![stored(None, &root)]),
        batch(first_seq + 1, rank, vec![stored(Some(root[3]), &branch_a)]),
        batch(first_seq + 2, rank, vec![stored(Some(root[5]), &branch_b)]),
        batch(
            first_seq + 3,
            rank,
            vec![stored(Some(branch_a[3]), &grand_a)],
        ),
        batch(
            first_seq + 4,
            rank,
            vec![stored(Some(branch_a[5]), &grand_b)],
        ),
    ];
    for b in &batches {
        assert_eq!(admit(feed, id, b), SinkOutcome::Applied);
    }
    root
}

fn stats(index: &KvIndex) -> ChainIndexStats {
    index.chain_stats().expect("chain index stats")
}

fn live_bytes(s: &ChainIndexStats) -> usize {
    s.arena_bytes - s.arena_free_bytes
}

fn single_chain_baseline() -> (usize, usize) {
    let (index, feed, id, _) = open_standalone();
    let empty_live = live_bytes(&stats(&index));
    let ids = block_ids(1, CHAIN_LEN);
    assert_eq!(
        admit(&feed, id, &batch(1, None, vec![stored(None, &ids)])),
        SinkOutcome::Applied
    );
    let single_live = live_bytes(&stats(&index));
    assert!(single_live > empty_live);
    (single_live, single_live - empty_live)
}

fn assert_empty_reclaimed(index: &KvIndex, empty: &ChainIndexStats, label: &str) {
    let s = stats(index);
    let empty_live_bytes = live_bytes(empty);
    let empty_runs_in_use = empty.runs_allocated - empty.runs_free;
    assert_eq!(s.blocks_live, 0, "{label}: blocks_live");
    assert_eq!(s.runs_live, 0, "{label}: runs_live");
    assert_eq!(index.current_size(), 0, "{label}: current_size");
    assert_eq!(index.entry_count(), 0, "{label}: entry_count");
    assert!(index.is_empty(), "{label}: is_empty");
    assert!(index.debug_blocks().is_empty(), "{label}: debug_blocks");
    assert_eq!(
        live_bytes(&s),
        empty_live_bytes,
        "{label}: arena bytes not returned to free lists: {s:?}"
    );
    assert_eq!(
        s.runs_allocated - s.runs_free,
        empty_runs_in_use,
        "{label}: freed run slots not returned to free list: {s:?}"
    );
    assert!(s.runs_free > 0, "{label}: freed runs not recycled: {s:?}");
}

#[test]
fn large_unrecovered_gap_reclaims_pre_gap_memory_and_reuses_arena() {
    let (single_chain_live_bytes, _) = single_chain_baseline();
    let (index, feed, id, worker_id) = open_standalone();
    let empty = stats(&index);
    let empty_live_bytes = live_bytes(&empty);
    let empty_runs_in_use = empty.runs_allocated - empty.runs_free;
    let mut first_fill: Option<(usize, usize)> = None;
    let mut seq = 1u64;

    for cycle in 0..CYCLES {
        let base_id = (cycle as i64 + 1) * 1_000;
        let root = populate_chains(&feed, id, None, seq, base_id);
        let last = seq + 4;
        let filled = stats(&index);
        assert_eq!(filled.runs_live, RUNS_PER_POPULATE, "cycle {cycle}");
        assert_eq!(filled.blocks_live, BLOCKS_PER_POPULATE, "cycle {cycle}");
        assert!(live_bytes(&filled) > empty_live_bytes, "cycle {cycle}");

        match first_fill {
            None => first_fill = Some((filled.runs_allocated, filled.arena_bytes)),
            Some((runs, arena)) => {
                assert_eq!(
                    filled.runs_allocated, runs,
                    "cycle {cycle}: runs slab grew across large-gap clears"
                );
                assert_eq!(
                    filled.arena_bytes, arena,
                    "cycle {cycle}: arena grew across large-gap clears"
                );
            }
        }

        let gap_seq = last + GAP_CLEAR_THRESHOLD + 2;
        let post_ids = block_ids(base_id + 500, CHAIN_LEN);
        let gap_batch = batch(gap_seq, None, vec![stored(None, &post_ids)]);
        assert_eq!(
            admit(&feed, id, &gap_batch),
            SinkOutcome::Gap {
                expected: last + 1,
                received: gap_seq
            }
        );

        feed.reconnected(id);
        assert_eq!(
            feed.cursor(id, 0),
            Some(KvCursor {
                applied: last,
                replay_pending: true,
                degraded: false,
                publisher_incarnation: 0,
            }),
            "cycle {cycle}: reconnect before unrecovered gap must keep replay pending"
        );
        let after_reconnect = stats(&index);
        assert_eq!(
            after_reconnect.runs_live, RUNS_PER_POPULATE,
            "cycle {cycle}: initial gap must not clear pre-gap runs"
        );
        assert_eq!(
            after_reconnect.blocks_live, BLOCKS_PER_POPULATE,
            "cycle {cycle}: initial gap must not clear pre-gap blocks"
        );
        assert_eq!(
            live_bytes(&after_reconnect),
            live_bytes(&filled),
            "cycle {cycle}: initial gap must not free pre-gap arena memory"
        );

        assert_eq!(admit(&feed, id, &gap_batch), SinkOutcome::Applied);

        let after_gap = stats(&index);
        assert_eq!(
            live_bytes(&after_gap),
            single_chain_live_bytes,
            "cycle {cycle}: pre-gap arena memory partially retained after gap clear: {after_gap:?}"
        );
        assert_eq!(after_gap.runs_live, 1, "cycle {cycle}");
        assert_eq!(
            after_gap.runs_allocated - after_gap.runs_free,
            empty_runs_in_use + 1,
            "cycle {cycle}: pre-gap run slots not returned to free list: {after_gap:?}"
        );
        assert_eq!(after_gap.blocks_live, CHAIN_LEN, "cycle {cycle}");
        assert_eq!(index.current_size(), CHAIN_LEN, "cycle {cycle}");
        assert_eq!(
            index.worker_block_count(worker_id),
            CHAIN_LEN,
            "cycle {cycle}"
        );
        assert!(
            after_gap.arena_free_bytes > filled.arena_free_bytes,
            "cycle {cycle}: pre-gap arena memory not freed"
        );
        assert_eq!(
            after_gap.arena_bytes, filled.arena_bytes,
            "cycle {cycle}: post-gap chain did not reuse freed arena memory"
        );
        assert!(
            index
                .find_matches(&content_hashes(&root), false)
                .scores
                .is_empty(),
            "cycle {cycle}: pre-gap chain remained searchable"
        );
        assert_eq!(
            index
                .find_matches(&content_hashes(&post_ids), false)
                .scores
                .get(&worker_id)
                .copied(),
            Some(CHAIN_LEN as u32)
        );
        assert_eq!(
            feed.cursor(id, 0),
            Some(KvCursor {
                applied: gap_seq,
                replay_pending: false,
                degraded: true,
                publisher_incarnation: 0,
            })
        );

        assert_eq!(
            admit(
                &feed,
                id,
                &batch(gap_seq + 1, None, vec![kv_cache_cleared()])
            ),
            SinkOutcome::Applied
        );
        assert_eq!(
            feed.cursor(id, 0),
            Some(KvCursor {
                applied: gap_seq + 1,
                replay_pending: false,
                degraded: false,
                publisher_incarnation: 0,
            })
        );
        assert_empty_reclaimed(&index, &empty, &format!("large_gap {cycle}"));
        seq = gap_seq + 2;
    }
}

#[test]
fn publisher_restart_reclaims_pre_restart_memory_and_reuses_arena() {
    let (single_chain_live_bytes, _) = single_chain_baseline();
    let (index, feed, id, worker_id) = open_standalone();
    let empty = stats(&index);
    let empty_live_bytes = live_bytes(&empty);
    let empty_runs_in_use = empty.runs_allocated - empty.runs_free;
    let mut first_fill: Option<(usize, usize)> = None;

    for cycle in 0..CYCLES {
        let base_id = (cycle as i64 + 1) * 1_000;
        let first_seq = if cycle == 0 { 1 } else { 3 };
        let root = populate_chains(&feed, id, None, first_seq, base_id);
        let filled = stats(&index);
        assert_eq!(filled.runs_live, RUNS_PER_POPULATE, "cycle {cycle}");
        assert_eq!(filled.blocks_live, BLOCKS_PER_POPULATE, "cycle {cycle}");
        assert_eq!(index.current_size(), BLOCKS_PER_POPULATE, "cycle {cycle}");
        assert!(live_bytes(&filled) > empty_live_bytes, "cycle {cycle}");

        match first_fill {
            None => first_fill = Some((filled.runs_allocated, filled.arena_bytes)),
            Some((runs, arena)) => {
                assert_eq!(
                    filled.runs_allocated, runs,
                    "cycle {cycle}: runs slab grew across publisher restarts"
                );
                assert_eq!(
                    filled.arena_bytes, arena,
                    "cycle {cycle}: arena grew across publisher restarts"
                );
            }
        }

        let post_ids = block_ids(base_id + 500, CHAIN_LEN);
        assert_eq!(
            admit(&feed, id, &batch(1, None, vec![stored(None, &post_ids)])),
            SinkOutcome::Applied
        );

        let after_restart = stats(&index);
        assert_eq!(
            live_bytes(&after_restart),
            single_chain_live_bytes,
            "cycle {cycle}: pre-restart arena memory partially retained after restart: {after_restart:?}"
        );
        assert_eq!(after_restart.runs_live, 1, "cycle {cycle}");
        assert_eq!(
            after_restart.runs_allocated - after_restart.runs_free,
            empty_runs_in_use + 1,
            "cycle {cycle}: pre-restart run slots not returned to free list: {after_restart:?}"
        );
        assert_eq!(after_restart.blocks_live, CHAIN_LEN, "cycle {cycle}");
        assert_eq!(index.current_size(), CHAIN_LEN, "cycle {cycle}");
        assert_eq!(
            index.worker_block_count(worker_id),
            CHAIN_LEN,
            "cycle {cycle}"
        );
        assert!(
            after_restart.arena_free_bytes > filled.arena_free_bytes,
            "cycle {cycle}: pre-restart arena memory not freed"
        );
        assert_eq!(
            after_restart.arena_bytes, filled.arena_bytes,
            "cycle {cycle}: post-restart chain did not reuse freed arena memory"
        );
        assert!(
            index
                .find_matches(&content_hashes(&root), false)
                .scores
                .is_empty(),
            "cycle {cycle}: pre-restart blocks remained searchable"
        );
        assert_eq!(
            index
                .find_matches(&content_hashes(&post_ids), false)
                .scores
                .get(&worker_id)
                .copied(),
            Some(CHAIN_LEN as u32)
        );
        assert_eq!(
            feed.cursor(id, 0),
            Some(KvCursor {
                applied: 1,
                replay_pending: false,
                degraded: false,
                publisher_incarnation: 0,
            })
        );

        assert_eq!(
            admit(&feed, id, &batch(2, None, vec![kv_cache_cleared()])),
            SinkOutcome::Applied
        );
        assert_empty_reclaimed(&index, &empty, &format!("restart {cycle}"));
    }
}

#[test]
fn data_loss_resync_reclaims_index_memory_and_reuses_arena() {
    let (index, feed, id, worker_id) = open_standalone();
    let empty = stats(&index);
    let empty_live_bytes = live_bytes(&empty);
    let empty_runs_in_use = empty.runs_allocated - empty.runs_free;
    let mut first_fill: Option<(usize, usize)> = None;

    for cycle in 0..CYCLES {
        let base_id = (cycle as i64 + 1) * 1_000;
        let root = populate_chains(&feed, id, None, 1, base_id);
        let filled = stats(&index);
        assert_eq!(filled.runs_live, RUNS_PER_POPULATE, "cycle {cycle}");
        assert_eq!(filled.blocks_live, BLOCKS_PER_POPULATE, "cycle {cycle}");
        assert_eq!(index.current_size(), BLOCKS_PER_POPULATE, "cycle {cycle}");
        assert!(live_bytes(&filled) > empty_live_bytes, "cycle {cycle}");

        match first_fill {
            None => first_fill = Some((filled.runs_allocated, filled.arena_bytes)),
            Some((runs, arena)) => {
                assert_eq!(
                    filled.runs_allocated, runs,
                    "cycle {cycle}: runs slab grew across data-loss resyncs"
                );
                assert_eq!(
                    filled.arena_bytes, arena,
                    "cycle {cycle}: arena grew across data-loss resyncs"
                );
            }
        }

        feed.resync(id, Some(0), ResyncReason::DataLoss);
        assert_empty_reclaimed(&index, &empty, &format!("data_loss {cycle}"));
        assert_eq!(index.worker_block_count(worker_id), 0, "cycle {cycle}");
        assert!(
            index
                .find_matches(&content_hashes(&root), false)
                .scores
                .is_empty(),
            "cycle {cycle}: pre-resync blocks still searchable"
        );
        assert_eq!(feed.cursor(id, 0), Some(KvCursor::default()));
    }

    let (first_runs, first_arena) = first_fill.expect("baseline fill");
    let snap_root = block_ids(90_000, CHAIN_LEN);
    let snap_branch = block_ids(90_100, CHAIN_LEN);
    let chunks = snapshot_chunks(
        11,
        None,
        &[
            vec![stored(None, &snap_root)],
            vec![stored(Some(snap_root[3]), &snap_branch)],
        ],
        (CHAIN_LEN * 2) as u64,
    );
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].sequence_number, 10);
    assert_eq!(chunks[1].sequence_number, 11);
    for chunk in &chunks {
        assert_eq!(admit(&feed, id, chunk), SinkOutcome::Applied);
    }
    assert_eq!(
        feed.cursor(id, 0),
        Some(KvCursor {
            applied: 11,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );

    let rebuilt = stats(&index);
    assert_eq!(rebuilt.runs_live, 2);
    assert_eq!(
        rebuilt.runs_allocated - rebuilt.runs_free,
        empty_runs_in_use + 2,
        "post-snapshot run slots mismatch: {rebuilt:?}"
    );
    assert_eq!(rebuilt.blocks_live, CHAIN_LEN * 2);
    assert_eq!(rebuilt.runs_allocated, first_runs);
    assert_eq!(rebuilt.arena_bytes, first_arena);

    let mut branch_path = snap_root[..4].to_vec();
    branch_path.extend_from_slice(&snap_branch);
    assert_eq!(
        index
            .find_matches(&content_hashes(&branch_path), false)
            .scores
            .get(&worker_id)
            .copied(),
        Some((4 + CHAIN_LEN) as u32)
    );

    feed.resync(id, Some(0), ResyncReason::DataLoss);
    assert_empty_reclaimed(&index, &empty, "data_loss post-snapshot");
}

#[test]
fn single_rank_restart_reclaims_rank_memory_while_keeping_sibling_intact() {
    let (_, single_chain_delta) = single_chain_baseline();
    let (index, feed, id, rank0_id, rank1_id) = open_shared_two_ranks();

    let rank0_root = block_ids(1, CHAIN_LEN);
    let rank0_branch = block_ids(101, CHAIN_LEN);
    assert_eq!(
        admit(
            &feed,
            id,
            &batch(1, Some(0), vec![stored(None, &rank0_root)])
        ),
        SinkOutcome::Applied
    );
    assert_eq!(
        admit(
            &feed,
            id,
            &batch(2, Some(0), vec![stored(Some(rank0_root[3]), &rank0_branch)])
        ),
        SinkOutcome::Applied
    );

    let rank0_root_query = content_hashes(&rank0_root);
    let mut rank0_full_ids = rank0_root[..=3].to_vec();
    rank0_full_ids.extend_from_slice(&rank0_branch);
    let rank0_full_query = content_hashes(&rank0_full_ids);
    let rank0_blocks = CHAIN_LEN * 2;
    let rank0_full_depth = (4 + CHAIN_LEN) as u32;

    let baseline = stats(&index);
    let baseline_live_bytes = live_bytes(&baseline);
    let baseline_runs_in_use = baseline.runs_allocated - baseline.runs_free;
    assert_eq!(baseline.runs_live, 2);
    assert_eq!(baseline.blocks_live, rank0_blocks);
    assert_eq!(index.worker_block_count(rank0_id), rank0_blocks);
    assert_eq!(index.worker_block_count(rank1_id), 0);

    let mut first_fill: Option<(usize, usize)> = None;

    for cycle in 0..CYCLES {
        let base_id = (cycle as i64 + 1) * 1_000;
        let first_seq = if cycle == 0 { 1 } else { 3 };
        let rank1_root = populate_chains(&feed, id, Some(1), first_seq, base_id);
        let filled = stats(&index);
        assert_eq!(
            filled.runs_live,
            baseline.runs_live + RUNS_PER_POPULATE,
            "cycle {cycle}"
        );
        assert_eq!(
            filled.blocks_live,
            rank0_blocks + BLOCKS_PER_POPULATE,
            "cycle {cycle}"
        );
        assert_eq!(
            index.worker_block_count(rank1_id),
            BLOCKS_PER_POPULATE,
            "cycle {cycle}"
        );
        assert_eq!(
            index.worker_block_count(rank0_id),
            rank0_blocks,
            "cycle {cycle}"
        );
        assert!(live_bytes(&filled) > baseline_live_bytes, "cycle {cycle}");

        match first_fill {
            None => first_fill = Some((filled.runs_allocated, filled.arena_bytes)),
            Some((runs, arena)) => {
                assert_eq!(
                    filled.runs_allocated, runs,
                    "cycle {cycle}: runs slab grew across rank-1 restarts"
                );
                assert!(
                    filled.arena_bytes <= arena + ROOT_TABLE_GROWTH_SLACK,
                    "cycle {cycle}: arena grew past +{ROOT_TABLE_GROWTH_SLACK} B across rank-1 restarts: {filled:?} vs {arena}"
                );
            }
        }

        let post_ids = block_ids(base_id + 500, CHAIN_LEN);
        assert_eq!(
            admit(&feed, id, &batch(1, Some(1), vec![stored(None, &post_ids)])),
            SinkOutcome::Applied
        );

        let after_restart = stats(&index);
        assert!(
            live_bytes(&after_restart)
                <= baseline_live_bytes + single_chain_delta + ROOT_TABLE_STEP_SLACK,
            "cycle {cycle}: pre-restart rank-1 arena memory partially retained after restart: {after_restart:?}"
        );
        assert_eq!(
            after_restart.runs_live,
            baseline.runs_live + 1,
            "cycle {cycle}"
        );
        assert_eq!(
            after_restart.runs_allocated - after_restart.runs_free,
            baseline_runs_in_use + 1,
            "cycle {cycle}: pre-restart rank-1 run slots not returned to free list: {after_restart:?}"
        );
        assert_eq!(
            after_restart.blocks_live,
            rank0_blocks + CHAIN_LEN,
            "cycle {cycle}"
        );
        assert_eq!(
            index.worker_block_count(rank1_id),
            CHAIN_LEN,
            "cycle {cycle}"
        );
        assert_eq!(
            index.worker_block_count(rank0_id),
            rank0_blocks,
            "cycle {cycle}"
        );
        assert!(
            after_restart.arena_free_bytes > filled.arena_free_bytes,
            "cycle {cycle}: rank-1 arena memory not freed on restart"
        );
        assert!(
            index
                .find_matches(&content_hashes(&rank1_root), false)
                .scores
                .is_empty(),
            "cycle {cycle}: pre-restart rank-1 blocks remained searchable"
        );
        assert_eq!(
            index
                .find_matches(&content_hashes(&post_ids), false)
                .scores
                .get(&rank1_id)
                .copied(),
            Some(CHAIN_LEN as u32)
        );
        assert_eq!(
            index
                .find_matches(&rank0_root_query, false)
                .scores
                .get(&rank0_id)
                .copied(),
            Some(CHAIN_LEN as u32)
        );
        assert_eq!(
            index
                .find_matches(&rank0_full_query, false)
                .scores
                .get(&rank0_id)
                .copied(),
            Some(rank0_full_depth)
        );

        assert_eq!(
            admit(&feed, id, &batch(2, Some(1), vec![kv_cache_cleared()])),
            SinkOutcome::Applied
        );

        let after_clear = stats(&index);
        assert_eq!(after_clear.runs_live, baseline.runs_live, "cycle {cycle}");
        assert_eq!(
            after_clear.runs_allocated - after_clear.runs_free,
            baseline_runs_in_use,
            "cycle {cycle}: rank-1 run slots not returned to free list: {after_clear:?}"
        );
        assert_eq!(after_clear.blocks_live, rank0_blocks, "cycle {cycle}");
        assert_eq!(index.worker_block_count(rank1_id), 0, "cycle {cycle}");
        assert_eq!(
            index.worker_block_count(rank0_id),
            rank0_blocks,
            "cycle {cycle}"
        );
        assert_eq!(index.current_size(), rank0_blocks, "cycle {cycle}");
        assert!(
            after_clear.arena_free_bytes > after_restart.arena_free_bytes,
            "cycle {cycle}: post-restart rank-1 run not freed on clear"
        );
        assert!(
            live_bytes(&after_clear) <= baseline_live_bytes + ROOT_TABLE_STEP_SLACK,
            "cycle {cycle}: rank-1 arena bytes not returned to free lists: {after_clear:?}"
        );
        assert!(
            index.debug_blocks().iter().all(|(w, ..)| *w == rank0_id),
            "cycle {cycle}: rank-1 blocks remained in index"
        );
        assert_eq!(
            index
                .find_matches(&rank0_full_query, false)
                .scores
                .get(&rank0_id)
                .copied(),
            Some(rank0_full_depth)
        );
    }
}

fn cleared_owned(ownership: Option<&str>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
            ownership: ownership.map(str::to_owned),
        })),
    }
}

#[test]
fn a_large_unrecovered_gap_clears_blocks_and_marks_degraded_until_resync() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);
    let gaps = |outcome: &str| {
        series_value(
            &handle,
            "smg_kv_event_gaps_total",
            &[worker, &format!("outcome=\"{outcome}\"")],
        )
    };
    let resyncs = |reason: &str| {
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[worker, &format!("reason=\"{reason}\"")],
        )
    };

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        assert_eq!(
            sim.feed(&batch(1, None, vec![stored(None, &[1, 2, 3])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
        assert_eq!(gauge(), Some(0.0));

        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let post_gap = batch(far, None, vec![stored(None, &[9])]);
        assert_eq!(
            sim.feed(&post_gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(sim.feed(&post_gap), BatchOutcome::Applied);
        assert_eq!(
            sim.indexer.worker_block_count(sim.worker),
            1,
            "pre-gap blocks must be cleared, keeping only post-gap block"
        );
        let pre_gap_hash = convert_kv_block(&kv_block(1), namespace_seed(None, None)).content_hash;
        assert!(
            sim.indexer
                .find_matches(&[pre_gap_hash], false)
                .scores
                .is_empty(),
            "no phantom pre-gap block may stay credited"
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(gaps("unrecovered_cleared"), Some(1.0));
        assert_eq!(resyncs("gap_cleared"), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far + 1, None, vec![stored(Some(9), &[10])])),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        let mut partial = snapshot_chunks(far + 5, None, &[vec![stored(None, &[20])]], 1);
        partial[0].snapshot.as_mut().unwrap().unknown_before = 12;
        assert_eq!(sim.feed(&partial[0]), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        let whole = snapshot_chunks(far + 10, None, &[vec![stored(None, &[21])]], 1);
        assert_eq!(sim.feed(&whole[0]), BatchOutcome::Applied);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        let far2 = far + 11 + GAP_CLEAR_THRESHOLD + 1;
        let post_gap2 = batch(far2, None, vec![stored(None, &[30])]);
        assert_eq!(
            sim.feed(&post_gap2),
            BatchOutcome::Gap {
                expected: far + 11,
                received: far2,
            }
        );
        assert_eq!(sim.feed(&post_gap2), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(far2 + 1, None, vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        let far3 = far2 + 2 + GAP_CLEAR_THRESHOLD + 1;
        let post_gap3 = batch(far3, None, vec![stored(None, &[40])]);
        assert_eq!(
            sim.feed(&post_gap3),
            BatchOutcome::Gap {
                expected: far2 + 2,
                received: far3,
            }
        );
        assert_eq!(sim.feed(&post_gap3), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        let lower = batch(far3 - 2, None, vec![stored(None, &[41])]);
        assert_eq!(sim.feed(&lower), BatchOutcome::Skipped);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        sim.state.reconnected();
        assert_eq!(sim.feed(&lower), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn removing_a_worker_degraded_by_a_large_gap_resets_degraded_ranks() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let far = 2 + GAP_CLEAR_THRESHOLD + 1;

    metrics::with_local_recorder(&recorder, || {
        let standalone_label = "worker=\"grpc://w1:9000\"";
        Metrics::init_kv_event_series("grpc://w1:9000");
        let (index, feed, id, _) = open_standalone();
        assert_eq!(
            admit(&feed, id, &batch(1, Some(0), vec![stored(None, &[1])])),
            SinkOutcome::Applied
        );
        let gap = batch(far, Some(0), vec![stored(None, &[2])]);
        assert_eq!(
            admit(&feed, id, &gap),
            SinkOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        feed.reconnected(id);
        assert_eq!(admit(&feed, id, &gap), SinkOutcome::Applied);
        assert!(feed.cursor(id, 0).expect("rank 0 cursor").degraded);
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[standalone_label]),
            Some(1.0)
        );
        feed.removed(id);
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[standalone_label]),
            Some(0.0)
        );
        assert_eq!(index.worker_id("grpc://w1:9000"), None);

        let engine = "grpc://dp-large-gap:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank0_label = format!("worker=\"{rank0}\"");
        let rank1_label = format!("worker=\"{rank1}\"");
        Metrics::init_kv_event_series(&rank0);
        Metrics::init_kv_event_series(&rank1);
        let shared_index = Arc::new(KvIndex::chain());
        let shared_sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let pending = shared_sink.prepare_engine(engine);
        let shared_row = shared_sink
            .open(
                Arc::clone(&shared_index),
                "m",
                &rank0,
                Some(0),
                Some(pending),
            )
            .expect("intern rank 0");
        let (shared_feed, shared_id) = shared_row.into_feed();
        assert_eq!(
            shared_sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        assert_eq!(
            admit(
                &shared_feed,
                shared_id,
                &batch(1, Some(0), vec![stored(None, &[3])])
            ),
            SinkOutcome::Applied
        );
        assert_eq!(
            admit(
                &shared_feed,
                shared_id,
                &batch(1, Some(1), vec![stored(None, &[4])])
            ),
            SinkOutcome::Applied
        );
        let rank1_gap = batch(far, Some(1), vec![stored(None, &[5])]);
        assert_eq!(
            admit(&shared_feed, shared_id, &rank1_gap),
            SinkOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(
            admit(&shared_feed, shared_id, &rank1_gap),
            SinkOutcome::Applied
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank0_label]),
            Some(0.0)
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(1.0)
        );
        assert_eq!(
            admit(
                &shared_feed,
                shared_id,
                &batch(far + 1, Some(1), vec![cleared_owned(Some("kvcr"))])
            ),
            SinkOutcome::Applied
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(1.0)
        );
        assert_eq!(
            admit(
                &shared_feed,
                shared_id,
                &batch(far + 2, Some(1), vec![cleared_owned(Some("engine"))])
            ),
            SinkOutcome::Applied
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank0_label]),
            Some(0.0)
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(0.0)
        );
        assert_eq!(
            shared_index.worker_block_count(shared_index.worker_id(&rank0).unwrap()),
            1
        );
        assert_eq!(
            shared_index.worker_block_count(shared_index.worker_id(&rank1).unwrap()),
            0
        );

        let far2 = far + 3 + GAP_CLEAR_THRESHOLD + 1;
        let rank1_gap2 = batch(far2, Some(1), vec![stored(None, &[6])]);
        assert_eq!(
            admit(&shared_feed, shared_id, &rank1_gap2),
            SinkOutcome::Gap {
                expected: far + 3,
                received: far2,
            }
        );
        assert_eq!(
            admit(&shared_feed, shared_id, &rank1_gap2),
            SinkOutcome::Applied
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(1.0)
        );
        shared_sink.remove_member(engine, &rank1);
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(0.0)
        );
    });
}

#[test]
fn engine_owned_clear_recovers_degraded_while_kvcr_and_late_engine_clear_do_not() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        assert_eq!(
            sim.feed(&batch(1, None, vec![stored(None, &[1, 2])])),
            BatchOutcome::Applied
        );

        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, None, vec![stored(None, &[3])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far + 1, None, vec![cleared_owned(Some("kvcr"))])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far + 2, None, vec![cleared_owned(Some("KVCR"))])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far, None, vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Skipped
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far + 3, None, vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        let far2 = far + 4 + GAP_CLEAR_THRESHOLD + 1;
        let kvcr_gap = batch(
            far2,
            None,
            vec![cleared_owned(Some("kvcr")), stored(None, &[4])],
        );
        assert_eq!(
            sim.feed(&kvcr_gap),
            BatchOutcome::Gap {
                expected: far + 4,
                received: far2,
            }
        );
        assert_eq!(sim.feed(&kvcr_gap), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        let far3 = far2 + 1 + GAP_CLEAR_THRESHOLD + 1;
        let engine_gap = batch(far3, None, vec![cleared_owned(Some("engine"))]);
        assert_eq!(
            sim.feed(&engine_gap),
            BatchOutcome::Gap {
                expected: far2 + 1,
                received: far3,
            }
        );
        assert_eq!(sim.feed(&engine_gap), BatchOutcome::Applied);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn unindexed_rank_zero_clear_gap_and_restart_keep_pinned_standalone_row_degraded() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        sim.state = WorkerStreamState::of_rank(Some(1));

        assert_eq!(
            sim.feed(&batch(1, None, vec![stored(None, &[1, 2])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
        assert_eq!(gauge(), Some(0.0));

        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, None, vec![stored(None, &[3])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far + 1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Skipped
        );
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(far + 1));
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(
                far + 2,
                Some(0),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Skipped
        );
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(far + 2));
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        let unindexed_gap = batch(far + 10, Some(0), vec![kv_cache_cleared()]);
        assert_eq!(
            sim.feed(&unindexed_gap),
            BatchOutcome::Gap {
                expected: far + 3,
                received: far + 10,
            }
        );
        assert_eq!(sim.feed(&unindexed_gap), BatchOutcome::Skipped);
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(far + 10));
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Skipped
        );
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(1));
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(2, None, vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn standalone_large_gap_degrades_counted_siblings_without_tainting_uncounted_ranks() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![stored(None, &[1, 2])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[3, 4])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 4);

        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, Some(0), vec![stored(None, &[5])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            sim.feed(&batch(far + 1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            sim.feed(&batch(5, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(5));
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(2, Some(0), vec![stored(None, &[6])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(2, Some(1), vec![stored(None, &[7])])),
            BatchOutcome::Applied
        );
        let far2 = 3 + GAP_CLEAR_THRESHOLD + 1;
        let gap2 = batch(far2, Some(0), vec![cleared_owned(Some("engine"))]);
        assert_eq!(
            sim.feed(&gap2),
            BatchOutcome::Gap {
                expected: 3,
                received: far2,
            }
        );
        assert_eq!(sim.feed(&gap2), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        let whole = snapshot_chunks(far2 + 10, Some(0), &[vec![stored(None, &[8])]], 1);
        assert_eq!(sim.feed(&whole[0]), BatchOutcome::Applied);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        let mut pinned = Sim::new();
        pinned.state = WorkerStreamState::of_rank(Some(1));
        assert_eq!(
            pinned.feed(&batch(1, Some(0), vec![stored(None, &[10])])),
            BatchOutcome::Skipped
        );
        assert_eq!(
            pinned.feed(&batch(1, Some(1), vec![stored(None, &[11])])),
            BatchOutcome::Applied
        );
        let pinned_gap = batch(far, Some(1), vec![stored(None, &[12])]);
        assert_eq!(
            pinned.feed(&pinned_gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(pinned.feed(&pinned_gap), BatchOutcome::Applied);
        assert!(pinned.state.ranks[&1].is_degraded());
        assert!(!pinned.state.ranks[&0].is_degraded());
        assert_eq!(pinned.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        let pinned_snap = snapshot_chunks(far + 2, Some(1), &[vec![stored(None, &[12])]], 1);
        assert_eq!(pinned.feed(&pinned_snap[0]), BatchOutcome::Applied);
        assert_eq!(pinned.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            pinned.feed(&batch(1, None, vec![stored(None, &[13])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            pinned.feed(&batch(1, Some(2), vec![stored(None, &[14])])),
            BatchOutcome::Skipped
        );
        assert_eq!(pinned.state.degraded_ranks(), 0);

        let pinned_far2 = far + 3 + GAP_CLEAR_THRESHOLD + 1;
        let pinned_gap2 = batch(pinned_far2, Some(1), vec![stored(None, &[15])]);
        assert_eq!(
            pinned.feed(&pinned_gap2),
            BatchOutcome::Gap {
                expected: far + 3,
                received: pinned_far2,
            }
        );
        assert_eq!(pinned.feed(&pinned_gap2), BatchOutcome::Applied);
        assert!(pinned.state.ranks[&1].is_degraded());
        assert!(pinned.state.ranks[&0].is_degraded());
        assert!(!pinned.state.ranks[&2].is_degraded());
        assert_eq!(pinned.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            pinned.feed(&batch(1, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(pinned.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            pinned.feed(&batch(2, None, vec![stored(None, &[16])])),
            BatchOutcome::Applied
        );
        let unranked_far = 3 + GAP_CLEAR_THRESHOLD + 1;
        let unranked_gap = batch(unranked_far, None, vec![stored(None, &[17])]);
        assert_eq!(
            pinned.feed(&unranked_gap),
            BatchOutcome::Gap {
                expected: 3,
                received: unranked_far,
            }
        );
        assert_eq!(pinned.feed(&unranked_gap), BatchOutcome::Applied);
        assert!(pinned.state.ranks[&0].is_degraded());
        assert!(pinned.state.ranks[&1].is_degraded());
        assert!(!pinned.state.ranks[&2].is_degraded());
        assert_eq!(pinned.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));
    });
}

#[test]
fn large_gap_leaves_an_initial_sibling_clean_after_a_rank_zero_snapshot() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![stored(None, &[2])])),
            BatchOutcome::Applied
        );
        let whole = snapshot_chunks(20, Some(0), &[vec![stored(None, &[3])]], 1);
        assert_eq!(sim.feed(&whole[0]), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert_eq!(gauge(), Some(0.0));

        let far = 21 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, Some(0), vec![stored(None, &[4])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 21,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(far + 1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(2, Some(1), vec![stored(None, &[5])])),
            BatchOutcome::Applied
        );
        let small = batch(far + 5, Some(0), vec![stored(None, &[6])]);
        assert_eq!(
            sim.feed(&small),
            BatchOutcome::Gap {
                expected: far + 2,
                received: far + 5,
            }
        );
        assert_eq!(sim.feed(&small), BatchOutcome::Applied);
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(far + 6, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));
    });
}

#[test]
fn a_pinned_rows_own_clear_lifts_degraded_after_another_ranks_unindexed_batches() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    for other in [0, 2] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let worker = "worker=\"grpc://w1:9000\"";
        let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

        metrics::with_local_recorder(&recorder, || {
            Metrics::init_kv_event_series("grpc://w1:9000");
            let mut sim = Sim::new();
            sim.state = WorkerStreamState::of_rank(Some(1));

            let other_gap = batch(5, Some(other), vec![stored(None, &[2])]);
            assert_eq!(
                sim.feed(&batch(1, Some(other), vec![stored(None, &[1])])),
                BatchOutcome::Skipped
            );
            assert_eq!(
                sim.feed(&other_gap),
                BatchOutcome::Gap {
                    expected: 2,
                    received: 5,
                }
            );
            assert_eq!(sim.feed(&other_gap), BatchOutcome::Skipped);
            assert!(sim.state.ranks[&other].is_degraded());
            assert_eq!(gauge(), Some(0.0));

            assert_eq!(
                sim.feed(&batch(1, Some(1), vec![stored(None, &[3])])),
                BatchOutcome::Applied
            );
            let small = batch(5, Some(1), vec![stored(None, &[4])]);
            assert_eq!(
                sim.feed(&small),
                BatchOutcome::Gap {
                    expected: 2,
                    received: 5,
                }
            );
            assert_eq!(sim.feed(&small), BatchOutcome::Applied);
            assert_eq!(gauge(), Some(1.0));
            assert_eq!(
                sim.feed(&batch(6, Some(1), vec![kv_cache_cleared()])),
                BatchOutcome::Applied
            );
            assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
            assert!(sim.state.ranks[&other].is_degraded());
            assert_eq!(sim.state.degraded_ranks(), 0);
            assert_eq!(gauge(), Some(0.0));

            let far = 7 + GAP_CLEAR_THRESHOLD + 1;
            let gap = batch(far, Some(1), vec![stored(None, &[5])]);
            assert_eq!(
                sim.feed(&gap),
                BatchOutcome::Gap {
                    expected: 7,
                    received: far,
                }
            );
            assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
            assert_eq!(gauge(), Some(1.0));
            assert_eq!(
                sim.feed(&batch(1, Some(other), vec![stored(None, &[6])])),
                BatchOutcome::Skipped
            );
            assert_eq!(sim.state.ranks[&other].cursor(), Cursor::Live(1));
            assert_eq!(
                sim.feed(&batch(far + 1, Some(1), vec![kv_cache_cleared()])),
                BatchOutcome::Applied
            );
            assert_eq!(sim.state.degraded_ranks(), 0);
            assert_eq!(gauge(), Some(0.0));

            assert_eq!(
                sim.feed(&batch(2, None, vec![stored(None, &[7])])),
                BatchOutcome::Applied
            );
            let counted_gap = batch(far + 6, Some(1), vec![stored(None, &[8])]);
            assert_eq!(
                sim.feed(&counted_gap),
                BatchOutcome::Gap {
                    expected: far + 2,
                    received: far + 6,
                }
            );
            assert_eq!(sim.feed(&counted_gap), BatchOutcome::Applied);
            assert_eq!(
                sim.feed(&batch(far + 7, Some(1), vec![kv_cache_cleared()])),
                BatchOutcome::Applied
            );
            assert!(sim.state.ranks[&1].is_degraded());
            assert_eq!(gauge(), Some(1.0));
        });
    }
}

/// Loses a large gap on rank 1 of a pinned row, then clears it on rank 1. Returns the degraded
/// gauge after each step.
fn rank_one_gap_then_clear(
    sim: &mut Sim,
    last: u64,
    gauge: impl Fn() -> Option<f64>,
) -> [Option<f64>; 2] {
    let far = last + 1 + GAP_CLEAR_THRESHOLD + 1;
    let gap = batch(far, Some(1), vec![stored(None, &[90])]);
    assert_eq!(
        sim.feed(&gap),
        BatchOutcome::Gap {
            expected: last + 1,
            received: far,
        }
    );
    assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
    assert!(sim.state.ranks[&1].is_degraded());
    let after_gap = gauge();
    assert_eq!(
        sim.feed(&batch(far + 1, Some(1), vec![kv_cache_cleared()])),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
    [after_gap, gauge()]
}

#[test]
fn a_snapshot_decides_anew_whether_a_pinned_row_counts_rank_zero() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    // The ranks of the two chunks, rank 1's last sequence, and whether rank 0 counts afterwards.
    for (ranks, last, counted) in [
        ([Some(0), Some(1)], 5, false),
        ([None, Some(1)], 5, true),
        ([Some(1), None], 4, true),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let worker = "worker=\"grpc://w1:9000\"";
        let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

        metrics::with_local_recorder(&recorder, || {
            Metrics::init_kv_event_series("grpc://w1:9000");
            let mut sim = Sim::new();
            sim.state = WorkerStreamState::of_rank(Some(1));
            // Only the ranked snapshot follows an unranked batch: the others must count rank 0
            // from their own chunk.
            if !counted {
                assert_eq!(
                    sim.feed(&batch(1, None, vec![stored(None, &[1])])),
                    BatchOutcome::Applied
                );
            }

            let mut chunks = snapshot_chunks(
                5,
                None,
                &[vec![stored(None, &[1, 2, 3])], vec![stored(None, &[4, 5])]],
                5,
            );
            for (chunk, rank) in chunks.iter_mut().zip(ranks) {
                chunk.dp_rank = rank;
                sim.feed(chunk);
            }
            assert!(sim.state.snapshot.is_none());
            assert!(matches!(sim.state.ranks[&0].cursor(), Cursor::Live(_)));
            assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(last));
            assert_eq!(gauge(), Some(0.0));

            let gauges = rank_one_gap_then_clear(&mut sim, last, gauge);
            assert_eq!(sim.state.ranks[&0].is_degraded(), counted, "{ranks:?}");
            let want = if counted { [2.0, 2.0] } else { [1.0, 0.0] };
            assert_eq!(gauges, want.map(Some), "{ranks:?}");
        });
    }
}

#[test]
fn a_reset_or_a_restart_decides_anew_whether_a_pinned_row_counts_rank_zero() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    #[derive(Clone, Copy, Debug)]
    enum Emptied {
        Reset,
        Restart(Option<i32>),
    }

    for (emptied, counted) in [
        (Emptied::Reset, false),
        (Emptied::Restart(Some(1)), false),
        (Emptied::Restart(None), true),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let worker = "worker=\"grpc://w1:9000\"";
        let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

        metrics::with_local_recorder(&recorder, || {
            Metrics::init_kv_event_series("grpc://w1:9000");
            let mut sim = Sim::new();
            sim.state = WorkerStreamState::of_rank(Some(1));
            for rank in [None, Some(1)] {
                assert_eq!(
                    sim.feed(&batch(5, rank, vec![stored(None, &[1])])),
                    BatchOutcome::Applied
                );
            }

            match emptied {
                Emptied::Reset => KvEventMonitor::reset_worker(
                    &sim.indexer,
                    sim.worker,
                    &mut sim.state,
                    "grpc://w1:9000",
                    ResyncReason::OutOfRange,
                ),
                Emptied::Restart(rank) => assert_eq!(
                    sim.feed(&batch(1, rank, vec![kv_cache_cleared()])),
                    BatchOutcome::Applied
                ),
            }
            assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);

            // Rank 0's own batch makes its cursor live without entering this row's index.
            assert_eq!(
                sim.feed(&batch(2, Some(0), vec![stored(None, &[2])])),
                BatchOutcome::Skipped
            );
            assert_eq!(
                sim.feed(&batch(2, Some(1), vec![stored(None, &[3])])),
                BatchOutcome::Applied
            );
            assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(2));

            let gauges = rank_one_gap_then_clear(&mut sim, 2, gauge);
            assert_eq!(sim.state.ranks[&0].is_degraded(), counted, "{emptied:?}");
            let want = if counted { [2.0, 2.0] } else { [1.0, 0.0] };
            assert_eq!(gauges, want.map(Some), "{emptied:?}");
        });
    }
}

#[test]
fn a_large_gap_preserves_sibling_incarnation_so_an_in_place_restart_still_clears() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    fn batch_inc(seq: u64, rank: Option<i32>, events: Vec<KvCacheEvent>, inc: u64) -> KvEventBatch {
        let mut b = batch(seq, rank, events);
        b.publisher_incarnation = inc;
        b
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        assert_eq!(
            sim.feed(&batch_inc(1, Some(0), vec![stored(None, &[1])], 7)),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch_inc(1, Some(1), vec![stored(None, &[2])], 7)),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
        assert_eq!(sim.state.ranks[&0].incarnation(), 7);
        assert_eq!(sim.state.ranks[&1].incarnation(), 7);
        assert_eq!(gauge(), Some(0.0));

        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch_inc(far, Some(0), vec![stored(None, &[3])], 7);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert_eq!(sim.state.ranks[&1].incarnation(), 7);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            sim.feed(&batch_inc(1, Some(1), vec![stored(None, &[4])], 8)),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert!(sim
            .indexer
            .find_matches(&content_hashes(&[3]), false)
            .scores
            .is_empty());
        assert!(!sim
            .indexer
            .find_matches(&content_hashes(&[4]), false)
            .scores
            .is_empty());
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&0].incarnation(), 0);
        assert_eq!(sim.state.ranks[&1].incarnation(), 8);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch_inc(1, Some(0), vec![stored(None, &[5])], 8)),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 2);
        assert!(!sim
            .indexer
            .find_matches(&content_hashes(&[4]), false)
            .scores
            .is_empty());
        assert!(!sim
            .indexer
            .find_matches(&content_hashes(&[5]), false)
            .scores
            .is_empty());
        assert_eq!(sim.state.ranks[&0].incarnation(), 8);
        assert_eq!(gauge(), Some(0.0));

        let mut pinned = Sim::new();
        pinned.state = WorkerStreamState::of_rank(Some(1));
        assert_eq!(
            pinned.feed(&batch_inc(1, Some(0), vec![stored(None, &[10])], 7)),
            BatchOutcome::Skipped
        );
        assert_eq!(
            pinned.feed(&batch_inc(1, Some(1), vec![stored(None, &[11])], 7)),
            BatchOutcome::Applied
        );
        let pinned_gap = batch_inc(far, Some(1), vec![stored(None, &[12])], 7);
        assert_eq!(
            pinned.feed(&pinned_gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(pinned.feed(&pinned_gap), BatchOutcome::Applied);
        assert!(!pinned.state.ranks[&0].is_degraded());
        assert_eq!(pinned.state.ranks[&0].incarnation(), 7);
        assert_eq!(
            pinned.feed(&batch_inc(1, None, vec![stored(None, &[13])], 8)),
            BatchOutcome::Applied
        );
        assert_eq!(pinned.indexer.worker_block_count(pinned.worker), 1);
        assert!(pinned
            .indexer
            .find_matches(&content_hashes(&[12]), false)
            .scores
            .is_empty());
        assert!(!pinned
            .indexer
            .find_matches(&content_hashes(&[13]), false)
            .scores
            .is_empty());
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn a_large_gap_dropping_a_siblings_pending_replay_marks_it_degraded() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);
    let missed = || series_value(&handle, "smg_kv_event_missed_batches_total", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.feed(&batch(1, Some(1), vec![])), BatchOutcome::Applied);
        assert_eq!(
            sim.feed(&batch(10, Some(1), vec![stored(None, &[2])])),
            BatchOutcome::Gap {
                expected: 2,
                received: 10,
            }
        );
        assert!(sim.state.ranks[&1].replay_pending().is_some());
        assert_eq!(sim.state.ranks[&1].pending_gap(), 8);

        let far = 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, Some(0), vec![stored(None, &[3])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert_eq!(missed(), Some((far - 2 + 8) as f64));
        assert_eq!(sim.state.ranks[&1].replay_pending(), None);
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            sim.feed(&batch(far + 1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(10, Some(1), vec![stored(None, &[2])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(10));
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        let whole = snapshot_chunks(far + 5, Some(0), &[vec![stored(None, &[4])]], 1);
        assert_eq!(sim.feed(&whole[0]), BatchOutcome::Applied);
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn differential_random_streams_match_main_except_large_gap_and_exclusive_clear() {
    use std::collections::{BTreeMap, BTreeSet};

    use metrics_exporter_prometheus::PrometheusBuilder;

    use super::RankTarget;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, upper: u64) -> u64 {
            self.next() % upper
        }
    }

    #[derive(Clone, Default)]
    struct MainRank {
        cursor: Cursor,
        incarnation: u64,
        replay: Option<(u64, u64)>,
        degraded: bool,
        fresh: bool,
    }

    impl MainRank {
        fn track_inc(&mut self, inc: u64) {
            if inc != 0 {
                self.incarnation = inc;
            }
        }
        fn resync_to(&mut self, seq: u64, inc: u64) {
            self.cursor = Cursor::Live(seq);
            self.incarnation = inc;
            self.replay = None;
            self.degraded = false;
            self.fresh = false;
        }
        fn reset(&mut self) {
            self.cursor = Cursor::Initial;
            self.incarnation = 0;
            self.replay = None;
            self.degraded = false;
        }
        fn admit(&mut self, seq: u64, clears: bool, inc: u64) -> Admission {
            let fresh = std::mem::replace(&mut self.fresh, false);
            if inc != 0 && self.incarnation != 0 && inc != self.incarnation {
                self.resync_to(seq, inc);
                return Admission::Restart;
            }
            match self.cursor {
                Cursor::Initial => {
                    self.cursor = Cursor::Live(seq);
                    self.track_inc(inc);
                    self.replay = None;
                    Admission::Apply
                }
                Cursor::Live(last) if seq == last + 1 => {
                    self.cursor = Cursor::Live(seq);
                    self.track_inc(inc);
                    self.replay = None;
                    Admission::Apply
                }
                Cursor::Live(last) if seq <= last => {
                    let restarted = clears
                        || (fresh && seq < last)
                        || (seq <= 1 && seq < last)
                        || seq + RESTART_WINDOW <= last;
                    if restarted {
                        self.cursor = Cursor::Live(seq);
                        self.track_inc(inc);
                        self.replay = None;
                        self.degraded = false;
                        Admission::Restart
                    } else {
                        Admission::Stale
                    }
                }
                Cursor::Live(last) => {
                    let expected = last + 1;
                    match self.replay {
                        None => {
                            self.replay = Some((expected, seq));
                            Admission::Replay { expected }
                        }
                        Some(_) => {
                            let missed = seq - expected;
                            let cleared = missed > GAP_CLEAR_THRESHOLD;
                            self.replay = None;
                            self.degraded = !cleared;
                            self.cursor = Cursor::Live(seq);
                            self.track_inc(inc);
                            Admission::Unrecovered { missed, cleared }
                        }
                    }
                }
            }
        }
    }

    #[derive(Default)]
    struct MainState {
        ranks: BTreeMap<i32, MainRank>,
        pinned: Option<i32>,
        /// Only `counts_rank` reads it, so it follows the new rule: a snapshot or a restart of the
        /// row starts it over.
        saw_unranked: bool,
        shared_ranks: Option<BTreeSet<i32>>,
        snapshot_remaining: u32,
    }

    impl MainState {
        fn indexes(&self, b: &KvEventBatch) -> bool {
            if let Some(shared) = &self.shared_ranks {
                return shared.contains(&b.dp_rank.unwrap_or(0));
            }
            match (self.pinned, b.dp_rank) {
                (Some(mine), Some(theirs)) => mine == theirs,
                _ => true,
            }
        }
        fn counts_rank(&self, rank: i32) -> bool {
            if let Some(shared) = &self.shared_ranks {
                return shared.contains(&rank);
            }
            match self.pinned {
                None => true,
                Some(mine) => mine == rank || (rank == 0 && self.saw_unranked),
            }
        }
        fn reconnected(&mut self) {
            for r in self.ranks.values_mut() {
                r.fresh = true;
            }
        }
        fn reset_siblings(&mut self, rank: i32) {
            for (other, cur) in &mut self.ranks {
                if *other != rank {
                    cur.reset();
                }
            }
        }
        fn restart_row(&mut self, b: &KvEventBatch) {
            self.reset_siblings(b.dp_rank.unwrap_or(0));
            self.saw_unranked = b.dp_rank.is_none();
        }
        fn feed(&mut self, b: &KvEventBatch) -> BatchOutcome {
            let facts = batch_facts(b);
            let rank = b.dp_rank.unwrap_or(0);
            if let Some(chunk) = &b.snapshot {
                let unknown_before = facts.snapshot.is_some_and(|s| s.unknown_before);
                if chunk.index == 0 || self.snapshot_remaining == 0 {
                    for c in self.ranks.values_mut() {
                        c.reset();
                    }
                    self.saw_unranked = false;
                    self.snapshot_remaining = chunk.count.max(1);
                }
                if self.shared_ranks.is_none() && b.dp_rank.is_none() {
                    self.saw_unranked = true;
                }
                let c = self.ranks.entry(rank).or_default();
                c.resync_to(facts.sequence, facts.publisher_incarnation);
                if unknown_before {
                    c.degraded = true;
                }
                self.snapshot_remaining = self.snapshot_remaining.saturating_sub(1);
                return if self.indexes(b) {
                    BatchOutcome::Applied
                } else {
                    BatchOutcome::Skipped
                };
            }
            if self.shared_ranks.is_none() && b.dp_rank.is_none() {
                self.saw_unranked = true;
            }
            let indexed = self.indexes(b);
            let shared_unattached = self.shared_ranks.is_some() && !indexed;
            let c = self.ranks.entry(rank).or_default();
            match c.admit(facts.sequence, facts.clears, facts.publisher_incarnation) {
                Admission::Apply => {}
                Admission::Stale => return BatchOutcome::Skipped,
                Admission::Restart if indexed => {
                    if self.shared_ranks.is_none() {
                        self.restart_row(b);
                    }
                }
                Admission::Restart => {}
                Admission::Replay { .. } if shared_unattached => {
                    c.resync_to(facts.sequence, facts.publisher_incarnation);
                }
                Admission::Replay { expected } => {
                    return BatchOutcome::Gap {
                        expected,
                        received: facts.sequence,
                    };
                }
                Admission::Unrecovered { cleared, .. } => {
                    if cleared && indexed && self.shared_ranks.is_none() {
                        self.reset_siblings(rank);
                    }
                }
            }
            if indexed {
                BatchOutcome::Applied
            } else {
                BatchOutcome::Skipped
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Topology {
        SingleStandalone,
        SharedDp,
        PooledStandaloneFixedInc,
        PooledStandaloneWithInc,
        PinnedStandalone,
    }

    #[derive(Default)]
    struct Stats {
        large_gap_single: usize,
        large_gap_shared: usize,
        large_gap_pooled: usize,
        sibling_degraded_pooled: usize,
        exclusive_clear_single: usize,
        exclusive_clear_shared: usize,
        exclusive_clear_pooled: usize,
        exclusive_clear_pinned: usize,
        pooled_clear_kept_degraded: usize,
        inc_restart_after_gap: usize,
    }

    impl Stats {
        fn count_exclusive_clear(&mut self, topo: Topology) {
            match topo {
                Topology::SingleStandalone => self.exclusive_clear_single += 1,
                Topology::SharedDp => self.exclusive_clear_shared += 1,
                Topology::PooledStandaloneFixedInc | Topology::PooledStandaloneWithInc => {
                    self.exclusive_clear_pooled += 1;
                }
                Topology::PinnedStandalone => self.exclusive_clear_pinned += 1,
            }
        }
    }

    struct Harness<'a> {
        topo: Topology,
        topo_idx: usize,
        seed: u64,
        sim: Sim,
        main: MainState,
        handle: metrics_exporter_prometheus::PrometheusHandle,
        fresh_ranks: BTreeSet<i32>,
        oracle_inexact: BTreeSet<i32>,
        saw_large_gap: BTreeSet<i32>,
        saw_exclusive_clear: BTreeSet<i32>,
        saw_unindexed_restart: BTreeSet<i32>,
        stats: &'a mut Stats,
    }

    impl Harness<'_> {
        fn reconnected(&mut self) {
            self.sim.state.reconnected();
            self.main.reconnected();
            for &r in self.sim.state.ranks.keys() {
                self.fresh_ranks.insert(r);
            }
        }

        fn drive(&mut self, b: &KvEventBatch) {
            let url0 = "grpc://w1:9000";
            let url1 = "grpc://w1:9000@1";
            let rank = b.dp_rank.unwrap_or(0);
            let before_fresh = self.fresh_ranks.remove(&rank);
            let before_patch_degraded = self
                .sim
                .state
                .ranks
                .get(&rank)
                .is_some_and(RankState::is_degraded);
            let before_main_degraded = self.main.ranks.get(&rank).is_some_and(|r| r.degraded);
            let before_patch_inc = self
                .sim
                .state
                .ranks
                .get(&rank)
                .map_or(0, RankState::incarnation);
            let before_main_inc = self.main.ranks.get(&rank).map_or(0, |r| r.incarnation);
            let before_live_or_deg: BTreeSet<i32> = self
                .sim
                .state
                .ranks
                .iter()
                .filter(|(&r, c)| {
                    r != rank && (matches!(c.cursor(), Cursor::Live(_)) || c.is_degraded())
                })
                .map(|(&r, _)| r)
                .collect();
            let before_exclusive = self.sim.state.targets.is_some()
                || !before_live_or_deg
                    .iter()
                    .any(|&other| self.main.counts_rank(other));
            let before_pending = self
                .sim
                .state
                .ranks
                .get(&rank)
                .and_then(RankState::replay_pending);
            let before_cursor = self.sim.state.ranks.get(&rank).map(RankState::cursor);
            // Read off the generated events, not asked of the code under test.
            let effective_clear = b.events.iter().any(|event| match &event.data {
                Some(kv_cache_event::Data::Cleared(cleared)) => !cleared
                    .ownership
                    .as_deref()
                    .is_some_and(|owner| owner.eq_ignore_ascii_case("kvcr")),
                _ => false,
            });

            let patch_out = self.sim.feed(b);
            let main_out = self.main.feed(b);

            let indexed = self.sim.state.indexes(b);
            let inc = b.publisher_incarnation;
            let inc_mismatch_patch = inc != 0 && before_patch_inc != 0 && inc != before_patch_inc;
            let inc_mismatch_main = inc != 0 && before_main_inc != 0 && inc != before_main_inc;

            if let Some(chunk) = &b.snapshot {
                assert_eq!(patch_out, main_out);
                if chunk.index == 0 {
                    self.fresh_ranks.clear();
                    self.oracle_inexact.clear();
                    self.saw_large_gap.clear();
                    self.saw_exclusive_clear.clear();
                    self.saw_unindexed_restart.clear();
                }
                if chunk.unknown_before > 0 {
                    self.oracle_inexact.insert(rank);
                }
            } else {
                assert_eq!(patch_out, main_out);
                if inc_mismatch_patch && !inc_mismatch_main && indexed {
                    // Only the patch kept this rank's incarnation through a sibling's large gap, so
                    // only it restarts here. Give the reference the restart it missed.
                    assert!(self.sim.state.targets.is_none());
                    assert_eq!(before_cursor, Some(Cursor::Initial));
                    assert_eq!(before_main_inc, 0);
                    assert_eq!(patch_out, BatchOutcome::Applied);
                    let stores = b
                        .events
                        .iter()
                        .filter(|e| matches!(&e.data, Some(kv_cache_event::Data::Stored(_))))
                        .count();
                    assert_eq!(self.sim.indexer.worker_block_count(self.sim.worker), stores);
                    self.main.restart_row(b);
                    self.stats.inc_restart_after_gap += 1;
                }

                if patch_out != BatchOutcome::Skipped
                    || (!indexed && !matches!(patch_out, BatchOutcome::Gap { .. }))
                {
                    let facts = batch_facts(b);
                    let seq = facts.sequence;
                    let was_gap = matches!(
                        (before_cursor, before_pending),
                        (Some(Cursor::Live(last)), Some(_)) if seq > last + 1
                    ) && !inc_mismatch_patch;
                    let was_restart = inc_mismatch_patch
                        || matches!(before_cursor, Some(Cursor::Live(last)) if seq <= last
                            && (facts.clears
                                || (before_fresh && seq < last)
                                || (seq <= 1 && seq < last)
                                || seq + RESTART_WINDOW <= last));
                    let became_unrecovered = was_gap
                        && matches!(
                            self.sim.state.ranks.get(&rank).map(RankState::cursor),
                            Some(Cursor::Live(cur)) if cur == seq
                        );

                    if became_unrecovered {
                        let last = match before_cursor {
                            Some(Cursor::Live(l)) => l,
                            _ => 0,
                        };
                        let missed = seq - (last + 1);
                        let cleared = missed > GAP_CLEAR_THRESHOLD;
                        if indexed && before_exclusive && effective_clear {
                            self.oracle_inexact.remove(&rank);
                            self.saw_exclusive_clear.insert(rank);
                            self.saw_large_gap.remove(&rank);
                        } else {
                            self.oracle_inexact.insert(rank);
                            if cleared {
                                self.saw_large_gap.insert(rank);
                            }
                        }
                        if cleared && indexed && self.sim.state.targets.is_none() {
                            for &sib in &before_live_or_deg {
                                if self.main.counts_rank(sib) {
                                    self.oracle_inexact.insert(sib);
                                    self.saw_large_gap.insert(sib);
                                    if matches!(
                                        self.topo,
                                        Topology::PooledStandaloneFixedInc
                                            | Topology::PooledStandaloneWithInc
                                    ) {
                                        self.stats.sibling_degraded_pooled += 1;
                                    }
                                } else {
                                    self.oracle_inexact.remove(&sib);
                                    self.saw_large_gap.remove(&sib);
                                    self.saw_unindexed_restart.remove(&sib);
                                    self.saw_exclusive_clear.remove(&sib);
                                }
                            }
                        }
                    } else if !matches!(patch_out, BatchOutcome::Gap { .. }) {
                        if was_restart && indexed {
                            if self.sim.state.targets.is_none() {
                                self.oracle_inexact.clear();
                                self.saw_large_gap.clear();
                                self.saw_exclusive_clear.clear();
                                self.saw_unindexed_restart.clear();
                            } else {
                                self.oracle_inexact.remove(&rank);
                                self.saw_large_gap.remove(&rank);
                                self.saw_exclusive_clear.remove(&rank);
                            }
                        } else if was_restart && !indexed && before_patch_degraded {
                            self.saw_unindexed_restart.insert(rank);
                        } else if !was_restart
                            && indexed
                            && effective_clear
                            && patch_out == BatchOutcome::Applied
                        {
                            if before_exclusive {
                                self.oracle_inexact.remove(&rank);
                                self.saw_exclusive_clear.insert(rank);
                                self.saw_large_gap.remove(&rank);
                            } else if before_patch_degraded {
                                self.stats.pooled_clear_kept_degraded += 1;
                            }
                        }
                    }
                }

                if !before_main_degraded
                    && before_patch_degraded
                    && !self
                        .sim
                        .state
                        .ranks
                        .get(&rank)
                        .is_some_and(RankState::is_degraded)
                    && indexed
                    && before_exclusive
                    && effective_clear
                {
                    self.stats.count_exclusive_clear(self.topo);
                }
            }

            let all_ranks: BTreeSet<i32> = self
                .sim
                .state
                .ranks
                .keys()
                .chain(self.main.ranks.keys())
                .copied()
                .collect();
            for r in all_ranks {
                let (patch, main) = (&self.sim.state.ranks[&r], &self.main.ranks[&r]);
                assert_eq!(
                    (patch.cursor(), patch.replay_pending().is_some()),
                    (main.cursor, main.replay.is_some()),
                    "topo={} seed={} rank={r}: cursors diverged",
                    self.topo_idx,
                    self.seed
                );
                if !self.main.counts_rank(r) {
                    continue;
                }
                let p_deg = self
                    .sim
                    .state
                    .ranks
                    .get(&r)
                    .is_some_and(RankState::is_degraded);
                let m_deg = self.main.ranks.get(&r).is_some_and(|st| st.degraded);

                if self.oracle_inexact.contains(&r) {
                    assert!(
                        p_deg,
                        "topo={} seed={} rank={r}: patch trusted an inexact index",
                        self.topo_idx, self.seed
                    );
                }

                if p_deg && !m_deg {
                    assert!(
                        self.saw_large_gap.contains(&r) || self.saw_unindexed_restart.contains(&r),
                        "topo={} seed={} rank={r}: unexpected extra degradation",
                        self.topo_idx,
                        self.seed
                    );
                    match self.topo {
                        Topology::SingleStandalone => self.stats.large_gap_single += 1,
                        Topology::SharedDp => self.stats.large_gap_shared += 1,
                        Topology::PooledStandaloneFixedInc | Topology::PooledStandaloneWithInc => {
                            self.stats.large_gap_pooled += 1;
                        }
                        Topology::PinnedStandalone => {}
                    }
                } else if !p_deg && m_deg {
                    assert!(
                        self.saw_exclusive_clear.contains(&r) && !self.oracle_inexact.contains(&r),
                        "topo={} seed={} rank={r}: trusted rank main degraded without exclusive clear",
                        self.topo_idx,
                        self.seed
                    );
                    self.stats.count_exclusive_clear(self.topo);
                }
            }

            if self.sim.state.targets.is_some() {
                for (r, u) in [(0, url0), (1, url1)] {
                    if self.sim.state.ranks.contains_key(&r) {
                        let want = usize::from(
                            self.sim
                                .state
                                .ranks
                                .get(&r)
                                .is_some_and(RankState::is_degraded),
                        ) as f64;
                        if let Some(val) = series_value(
                            &self.handle,
                            "smg_kv_event_degraded_ranks",
                            &[&format!("worker=\"{u}\"")],
                        ) {
                            assert_eq!(
                                val, want,
                                "topo={} seed={} rank={r}: gauge mismatch",
                                self.topo_idx, self.seed
                            );
                        }
                    }
                }
            } else if let Some(val) = series_value(
                &self.handle,
                "smg_kv_event_degraded_ranks",
                &[&format!("worker=\"{url0}\"")],
            ) {
                assert_eq!(
                    val,
                    self.sim.state.degraded_ranks() as f64,
                    "topo={} seed={}: standalone gauge mismatch",
                    self.topo_idx,
                    self.seed
                );
            }
        }
    }

    let mut stats = Stats::default();
    let topologies = [
        Topology::SingleStandalone,
        Topology::SharedDp,
        Topology::PooledStandaloneFixedInc,
        Topology::PooledStandaloneWithInc,
        Topology::PinnedStandalone,
    ];

    for (topo_idx, &topo) in topologies.iter().enumerate() {
        for seed in 1u64..=60 {
            let recorder = PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            metrics::with_local_recorder(&recorder, || {
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15u64 ^ ((topo_idx as u64 + 1) << 32) ^ seed);
                let mut sim = Sim::new();
                let mut main = MainState::default();
                let url0 = "grpc://w1:9000";
                let url1 = "grpc://w1:9000@1";
                Metrics::init_kv_event_series(url0);
                Metrics::init_kv_event_series(url1);

                if topo == Topology::SharedDp {
                    let rank1_id = sim.indexer.intern_worker(url1).unwrap();
                    sim.state.rank = Some(0);
                    sim.state.targets = Some(HashMap::from([
                        (
                            0,
                            RankTarget {
                                worker_id: sim.worker,
                                worker_url: url0.to_string(),
                                worker: Arc::new(BasicWorkerBuilder::new(url0).build()),
                                index: WorkerIndexState::default(),
                            },
                        ),
                        (
                            1,
                            RankTarget {
                                worker_id: rank1_id,
                                worker_url: url1.to_string(),
                                worker: Arc::new(BasicWorkerBuilder::new(url1).build()),
                                index: WorkerIndexState::default(),
                            },
                        ),
                    ]));
                    main.shared_ranks = Some(BTreeSet::from([0, 1]));
                } else if topo == Topology::PinnedStandalone {
                    sim.state = WorkerStreamState::of_rank(Some(1));
                    main.pinned = Some(1);
                }

                let mut harness = Harness {
                    topo,
                    topo_idx,
                    seed,
                    sim,
                    main,
                    handle,
                    fresh_ranks: BTreeSet::new(),
                    oracle_inexact: BTreeSet::new(),
                    saw_large_gap: BTreeSet::new(),
                    saw_exclusive_clear: BTreeSet::new(),
                    saw_unindexed_restart: BTreeSet::new(),
                    stats: &mut stats,
                };

                let mut seq_hint: BTreeMap<i32, u64> = BTreeMap::new();
                let mut inc_by_rank: BTreeMap<i32, u64> = BTreeMap::new();
                let mut next_block: i64 = 1;
                let mut last_stored: BTreeMap<i32, i64> = BTreeMap::new();

                if matches!(
                    topo,
                    Topology::PooledStandaloneFixedInc | Topology::PooledStandaloneWithInc
                ) {
                    let init_inc = if topo == Topology::PooledStandaloneWithInc {
                        1
                    } else {
                        0
                    };
                    for r in [0, 1] {
                        let mut b = batch(1, Some(r), vec![stored(None, &[next_block])]);
                        b.publisher_incarnation = init_inc;
                        last_stored.insert(r, next_block);
                        next_block += 1;
                        seq_hint.insert(r, 1);
                        inc_by_rank.insert(r, init_inc);
                        harness.drive(&b);
                    }
                }

                for _step in 0..60 {
                    let dp_rank = match topo {
                        Topology::SingleStandalone => {
                            if rng.range(2) == 0 {
                                None
                            } else {
                                Some(0)
                            }
                        }
                        Topology::SharedDp => match rng.range(5) {
                            0..=1 => Some(0),
                            2..=3 => Some(1),
                            _ => Some(2),
                        },
                        Topology::PooledStandaloneFixedInc | Topology::PooledStandaloneWithInc => {
                            Some(rng.range(2) as i32)
                        }
                        Topology::PinnedStandalone => match rng.range(5) {
                            0 => None,
                            1 => Some(0),
                            2..=3 => Some(1),
                            _ => Some(2),
                        },
                    };
                    let rank = dp_rank.unwrap_or(0);
                    let cur_seq = *seq_hint.get(&rank).unwrap_or(&0);
                    let cur_inc = *inc_by_rank.get(&rank).unwrap_or(&if topo
                        == Topology::PooledStandaloneWithInc
                    {
                        1
                    } else {
                        0
                    });

                    let kind = rng.range(100);
                    let make_events = |rng: &mut Rng,
                                       next_block: &mut i64,
                                       last_stored: &mut BTreeMap<i32, i64>,
                                       rank: i32|
                     -> Vec<KvCacheEvent> {
                        match rng.range(7) {
                            0..=1 => {
                                let id = *next_block;
                                *next_block += 1;
                                last_stored.insert(rank, id);
                                vec![stored(None, &[id])]
                            }
                            2 => match last_stored.get(&rank).copied() {
                                Some(id) => vec![removed(&[id])],
                                None => vec![],
                            },
                            3 => vec![],
                            4 => vec![kv_cache_cleared()],
                            5 => vec![cleared_owned(Some("engine"))],
                            _ => vec![cleared_owned(Some("kvcr"))],
                        }
                    };

                    if kind < 8 {
                        let base = cur_seq.saturating_add(5);
                        let mut chunks =
                            snapshot_chunks(base, dp_rank, &[vec![stored(None, &[next_block])]], 1);
                        last_stored.insert(rank, next_block);
                        next_block += 1;
                        if rng.range(2) == 0 {
                            chunks[0].snapshot.as_mut().unwrap().unknown_before = 3;
                        }
                        chunks[0].publisher_incarnation = cur_inc;
                        seq_hint.insert(rank, base);
                        harness.drive(&chunks[0]);
                    } else if kind < 14 {
                        harness.reconnected();
                        let next_seq = cur_seq.saturating_sub(1).max(1);
                        let mut b = batch(
                            next_seq,
                            dp_rank,
                            make_events(&mut rng, &mut next_block, &mut last_stored, rank),
                        );
                        b.publisher_incarnation = cur_inc;
                        seq_hint.insert(rank, next_seq);
                        harness.drive(&b);
                    } else if kind < 22 && topo != Topology::PooledStandaloneFixedInc {
                        let new_inc = cur_inc + 1;
                        inc_by_rank.insert(rank, new_inc);
                        let next_seq = 1;
                        let mut b = batch(
                            next_seq,
                            dp_rank,
                            make_events(&mut rng, &mut next_block, &mut last_stored, rank),
                        );
                        b.publisher_incarnation = new_inc;
                        seq_hint.insert(rank, next_seq);
                        harness.drive(&b);
                    } else if kind < 38 {
                        let far = cur_seq + 1 + GAP_CLEAR_THRESHOLD + 1 + rng.range(10);
                        let mut b = batch(
                            far,
                            dp_rank,
                            make_events(&mut rng, &mut next_block, &mut last_stored, rank),
                        );
                        b.publisher_incarnation = cur_inc;
                        harness.drive(&b);
                        if rng.range(4) != 0 {
                            harness.drive(&b);
                            seq_hint.insert(rank, far);
                        }
                    } else if kind < 52 {
                        let small = cur_seq + 2 + rng.range(6);
                        let mut b = batch(
                            small,
                            dp_rank,
                            make_events(&mut rng, &mut next_block, &mut last_stored, rank),
                        );
                        b.publisher_incarnation = cur_inc;
                        harness.drive(&b);
                        if rng.range(3) != 0 {
                            harness.drive(&b);
                            seq_hint.insert(rank, small);
                        }
                    } else if kind < 62 {
                        let dup_seq = cur_seq.saturating_sub(rng.range(3));
                        let mut b = batch(
                            dup_seq,
                            dp_rank,
                            make_events(&mut rng, &mut next_block, &mut last_stored, rank),
                        );
                        b.publisher_incarnation = cur_inc;
                        harness.drive(&b);
                    } else {
                        let next_seq = cur_seq + 1;
                        let mut b = batch(
                            next_seq,
                            dp_rank,
                            make_events(&mut rng, &mut next_block, &mut last_stored, rank),
                        );
                        b.publisher_incarnation = cur_inc;
                        seq_hint.insert(rank, next_seq);
                        harness.drive(&b);
                    }
                }
            });
        }
    }

    assert!(stats.large_gap_single > 0);
    assert!(stats.large_gap_shared > 0);
    assert!(stats.large_gap_pooled > 0);
    assert!(stats.sibling_degraded_pooled > 0);
    assert!(stats.exclusive_clear_single > 0);
    assert!(stats.exclusive_clear_shared > 0);
    assert!(stats.exclusive_clear_pooled > 0);
    assert!(stats.exclusive_clear_pinned > 0);
    assert!(stats.pooled_clear_kept_degraded > 0);
    assert!(stats.inc_restart_after_gap > 0);
}
