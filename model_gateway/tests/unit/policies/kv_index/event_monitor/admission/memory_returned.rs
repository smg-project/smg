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
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(5, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(5));
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(6, Some(1), vec![stored(None, &[8])])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        let far2 = far + 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap2 = batch(far2, Some(0), vec![stored(None, &[6])]);
        assert_eq!(
            sim.feed(&gap2),
            BatchOutcome::Gap {
                expected: far + 2,
                received: far2,
            }
        );
        assert_eq!(sim.feed(&gap2), BatchOutcome::Applied);
        assert_eq!(sim.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));
        assert_eq!(
            sim.feed(&batch(far2 + 1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(10, Some(1), vec![stored(None, &[7])])),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(11, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(12, Some(1), vec![stored(None, &[9])])),
            BatchOutcome::Applied
        );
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

        assert_eq!(
            pinned.feed(&batch(far + 1, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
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

        let pinned_gap2 = batch(far2, Some(1), vec![stored(None, &[15])]);
        assert_eq!(
            pinned.feed(&pinned_gap2),
            BatchOutcome::Gap {
                expected: far + 2,
                received: far2,
            }
        );
        assert_eq!(pinned.feed(&pinned_gap2), BatchOutcome::Applied);
        assert!(pinned.state.ranks[&1].is_degraded());
        assert!(pinned.state.ranks[&0].is_degraded());
        assert!(!pinned.state.ranks[&2].is_degraded());
        assert_eq!(pinned.state.degraded_ranks(), 2);
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            pinned.feed(&batch(far2 + 1, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(
            pinned.feed(&batch(2, None, vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(
            pinned.feed(&batch(far2 + 2, Some(1), vec![stored(None, &[17])])),
            BatchOutcome::Applied
        );
        assert_eq!(pinned.state.degraded_ranks(), 0);

        let unranked_far = 3 + GAP_CLEAR_THRESHOLD + 1;
        let unranked_gap = batch(unranked_far, None, vec![stored(None, &[16])]);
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
fn large_gap_leaves_a_sibling_clean_that_stored_nothing_since_a_snapshot_emptied_the_index() {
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
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn an_effective_clear_on_a_pooled_index_marks_the_siblings_whose_blocks_it_drops() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        let mut chunks = snapshot_chunks(
            10,
            Some(0),
            &[vec![stored(None, &[1, 2])], vec![stored(None, &[3])]],
            3,
        );
        chunks[1].dp_rank = Some(1);
        chunks[1].snapshot.as_mut().unwrap().unknown_before = 5;
        for chunk in &chunks {
            assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
        }
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(11, Some(1), vec![cleared_owned(Some("kvcr"))])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(10, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Skipped
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 3);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(12, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(!sim.state.ranks[&1].is_degraded());
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(9));
        assert_eq!(gauge(), Some(1.0));

        let far = 13 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, Some(1), vec![stored(None, &[5])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: 13,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Initial);
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(2.0));

        assert_eq!(
            sim.feed(&batch(40, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(far + 1, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        let (index, feed, id, rank0_id, rank1_id) = open_shared_two_ranks();
        for rank in [0, 1] {
            assert_eq!(
                admit(&feed, id, &batch(1, Some(rank), vec![stored(None, &[1])])),
                SinkOutcome::Applied
            );
        }
        assert_eq!(
            admit(
                &feed,
                id,
                &batch(2, Some(1), vec![cleared_owned(Some("engine"))])
            ),
            SinkOutcome::Applied
        );
        assert_eq!(index.worker_block_count(rank0_id), 1);
        assert_eq!(index.worker_block_count(rank1_id), 0);
        assert!(!feed.cursor(id, 0).expect("rank 0 cursor").degraded);
        assert!(!feed.cursor(id, 1).expect("rank 1 cursor").degraded);
    });
}

#[test]
fn a_pooled_clear_marks_only_siblings_that_stored_since_the_index_was_last_emptied() {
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
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(1, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(1));
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(2, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(2, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                3,
                Some(0),
                vec![kv_cache_cleared(), stored(None, &[2])]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(3, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(
                4,
                Some(0),
                vec![stored(None, &[3]), kv_cache_cleared()]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(4, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(5, Some(0), vec![stored(None, &[4])])),
            BatchOutcome::Applied
        );
        let small_gap = batch(8, Some(1), vec![cleared_owned(Some("engine"))]);
        assert_eq!(
            sim.feed(&small_gap),
            BatchOutcome::Gap {
                expected: 5,
                received: 8,
            }
        );
        assert_eq!(sim.feed(&small_gap), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(!sim.state.ranks[&1].is_degraded());
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(sim.state.ranks[&0].cursor(), Cursor::Live(5));
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(9, Some(1), vec![stored(None, &[5])])),
            BatchOutcome::Applied
        );
        sim.state.reconnected();
        assert_eq!(sim.feed(&batch(3, Some(1), vec![])), BatchOutcome::Applied);
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(gauge(), Some(0.0));
        assert_eq!(
            sim.feed(&batch(1, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(0.0));
    });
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
fn skipped_stores_do_not_mark_a_pooled_sibling_degraded_on_clear_or_gap() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_grpc_client::common_proto::KvCacheLocality;

    fn stored_event(stored: KvBlocksStored) -> KvCacheEvent {
        KvCacheEvent {
            event_id: 0,
            data: Some(kv_cache_event::Data::Stored(stored)),
        }
    }

    fn tokenless_block(id: i64) -> KvBlock {
        KvBlock {
            block_hash: id,
            token_ids: vec![],
            block_size: 4,
            ..Default::default()
        }
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        let mut r0 = 0u64;
        let mut r1 = 0u64;
        let next = |seq: &mut u64| {
            *seq += 1;
            *seq
        };

        let skipped_events = vec![
            stored_event(KvBlocksStored {
                blocks: vec![kv_block(10)],
                ownership: Some("kvcr".into()),
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![kv_block(11)],
                locality: Some(KvCacheLocality::Remote as i32),
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![kv_block(12)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![kv_block(13)],
                tier: Some(KvCacheTier::Disk as i32),
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![kv_block(14)],
                tier: Some(KvCacheTier::External as i32),
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![KvBlock {
                    cache_level: Some(2),
                    ..kv_block(15)
                }],
                ..Default::default()
            }),
            stored_event(KvBlocksStored::default()),
            stored_event(KvBlocksStored {
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![tokenless_block(16)],
                ..Default::default()
            }),
            stored_event(KvBlocksStored {
                blocks: vec![tokenless_block(17)],
                kv_cache_spec_kind: Some("full_attention".into()),
                group_idx: Some(0),
                ..Default::default()
            }),
        ];

        for event in skipped_events {
            assert_eq!(
                sim.feed(&batch(next(&mut r1), Some(1), vec![stored(None, &[1])])),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), vec![event])),
                BatchOutcome::Applied
            );
            assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![cleared_owned(Some("engine"))]
                )),
                BatchOutcome::Applied
            );
            assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
            assert!(!sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(0.0));
        }

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_event(KvBlocksStored {
                    blocks: vec![kv_block(18)],
                    ownership: Some("kvcr".into()),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        let far = r1 + 1 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, Some(1), vec![stored(None, &[2])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: r1 + 1,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        r1 = far;
        assert!(sim.state.ranks[&1].is_degraded());
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r1), Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    cleared_owned(Some("engine")),
                    stored_event(KvBlocksStored {
                        blocks: vec![kv_block(19)],
                        ownership: Some("kvcr".into()),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        let admitted_batches = vec![
            vec![stored_event(KvBlocksStored {
                blocks: vec![kv_block(20)],
                tier: Some(KvCacheTier::Host as i32),
                ..Default::default()
            })],
            vec![
                stored(None, &[21]),
                stored_event(KvBlocksStored {
                    blocks: vec![kv_block(22)],
                    ownership: Some("kvcr".into()),
                    ..Default::default()
                }),
            ],
            vec![stored_event(KvBlocksStored {
                blocks: vec![tokenless_block(23)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })],
            vec![stored_event(KvBlocksStored {
                blocks: vec![tokenless_block(24)],
                group_idx: Some(1),
                ..Default::default()
            })],
            vec![stored_event(KvBlocksStored {
                blocks: vec![kv_block(25)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })],
        ];

        for events in admitted_batches {
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), events)),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![cleared_owned(Some("engine"))]
                )),
                BatchOutcome::Applied
            );
            assert!(sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(1.0));
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
                BatchOutcome::Applied
            );
            assert!(!sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(0.0));
        }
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
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(10, Some(1), vec![stored(None, &[2])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(10));
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 1);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(11, Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.degraded_ranks(), 0);
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(20, Some(1), vec![stored(None, &[4])])),
            BatchOutcome::Gap {
                expected: 12,
                received: 20,
            }
        );
        let far2 = far + 2 + GAP_CLEAR_THRESHOLD + 1;
        let gap2 = batch(far2, Some(0), vec![cleared_owned(Some("engine"))]);
        assert_eq!(
            sim.feed(&gap2),
            BatchOutcome::Gap {
                expected: far + 2,
                received: far2,
            }
        );
        assert_eq!(sim.feed(&gap2), BatchOutcome::Applied);
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Initial);
        assert_eq!(gauge(), Some(1.0));

        assert_eq!(
            sim.feed(&batch(20, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(sim.state.ranks[&1].cursor(), Cursor::Live(20));
        assert_eq!(gauge(), Some(0.0));
    });
}

fn stored_ev(stored: KvBlocksStored) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(stored)),
    }
}

fn removed_ev(ids: &[i64], group_idx: Option<u32>, tier: Option<KvCacheTier>) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: ids.to_vec(),
            group_idx,
            tier: tier.map(|t| t as i32),
            ..Default::default()
        })),
    }
}

fn sized_block(id: i64, width: i32, has_tokens: bool) -> KvBlock {
    KvBlock {
        block_hash: id,
        token_ids: if has_tokens {
            (0..width as u32).map(|i| (id as u32) * 64 + i).collect()
        } else {
            vec![]
        },
        block_size: width,
        ..Default::default()
    }
}

#[test]
fn runtime_rejected_and_colliding_stores_do_not_set_holds_on_live_or_snapshot_batches() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_grpc_client::common_proto::KvCacheLocality;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        let (mut r0, mut r1) = (0u64, 0u64);
        let next = |seq: &mut u64| {
            *seq += 1;
            *seq
        };

        for events in [
            vec![stored_width(None, 2, 4)],
            vec![stored_width(None, 1, 4)],
        ] {
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![stored_width(None, 1, 32)]
                )),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), events)),
                BatchOutcome::Applied
            );
            assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![cleared_owned(Some("engine"))]
                )),
                BatchOutcome::Applied
            );
            assert!(!sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(0.0));
        }

        for chunk1_event in [stored_width(None, 2, 4), stored_width(None, 1, 4)] {
            let mut chunks = snapshot_chunks(
                next(&mut r1) + 10,
                Some(1),
                &[vec![stored_width(None, 1, 32)], vec![chunk1_event]],
                2,
            );
            chunks[1].dp_rank = Some(0);
            for chunk in &chunks {
                assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
            }
            r1 = chunks[0].sequence_number;
            r0 = chunks[1].sequence_number;
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![cleared_owned(Some("engine"))]
                )),
                BatchOutcome::Applied
            );
            assert!(!sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(0.0));
        }

        let mut snap_clear_reject = snapshot_chunks(
            next(&mut r0) + 10,
            Some(0),
            &[
                vec![stored(None, &[1])],
                vec![
                    cleared_owned(Some("engine")),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(2)],
                        ownership: Some("kvcr".into()),
                        ..Default::default()
                    }),
                ],
            ],
            2,
        );
        snap_clear_reject[1].dp_rank = Some(1);
        for chunk in &snap_clear_reject {
            assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
        }
        r0 = snap_clear_reject[0].sequence_number;
        assert!(sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(!sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        let mut snap_clear_store = snapshot_chunks(
            next(&mut r0) + 10,
            Some(0),
            &[
                vec![stored(None, &[1])],
                vec![cleared_owned(Some("engine")), stored(None, &[2])],
            ],
            2,
        );
        snap_clear_store[1].dp_rank = Some(1);
        for chunk in &snap_clear_store {
            assert_eq!(sim.feed(chunk), BatchOutcome::Applied);
        }
        r0 = snap_clear_store[0].sequence_number;
        r1 = snap_clear_store[1].sequence_number;
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert!(sim.state.ranks[&1].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r1), Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        let colliding_rejected = vec![
            vec![stored(Some(999), &[50])],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                ownership: Some("kvcr".into()),
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                locality: Some(KvCacheLocality::Remote as i32),
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                tier: Some(KvCacheTier::Disk as i32),
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                tier: Some(KvCacheTier::External as i32),
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![KvBlock {
                    cache_level: Some(2),
                    ..sized_block(1, 16, true)
                }],
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, false)],
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(16),
                ..Default::default()
            })],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, true)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(17),
                ..Default::default()
            })],
            vec![stored_width(Some(999), 80, 32), stored_width(None, 1, 16)],
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(81, 32, false)],
                    ..Default::default()
                }),
                stored_width(None, 1, 16),
            ],
            vec![stored_width(None, 82, 16), removed(&[82])],
        ];

        for events in colliding_rejected {
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![stored_width(None, 1, 16)]
                )),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), events)),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![cleared_owned(Some("engine"))]
                )),
                BatchOutcome::Applied
            );
            assert!(!sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(0.0));
        }

        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![stored_width(None, 1, 16)]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_width(Some(999), 1, 16)]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        let mut window_sim = Sim::new();
        assert_eq!(
            window_sim.feed(&batch(
                1,
                Some(1),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(9)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            window_sim.feed(&batch(
                1,
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(1)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    removed_ev(&[1], Some(1), None),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            window_sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(!window_sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));
    });
}

#[test]
fn pooled_batch_placed_tracks_duplicates_swaps_deferred_clears_and_group_rules() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        let (mut r0, mut r1) = (0u64, 0u64);
        let next = |seq: &mut u64| {
            *seq += 1;
            *seq
        };

        let non_growing_placed = vec![
            vec![stored(None, &[1])],
            vec![stored_ev(KvBlocksStored {
                blocks: vec![kv_block(1)],
                tier: Some(KvCacheTier::Host as i32),
                ..Default::default()
            })],
            vec![removed(&[1]), stored(None, &[2])],
        ];
        for events in non_growing_placed {
            assert_eq!(
                sim.feed(&batch(next(&mut r1), Some(1), vec![stored(None, &[1])])),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), events)),
                BatchOutcome::Applied
            );
            assert_eq!(
                sim.feed(&batch(
                    next(&mut r1),
                    Some(1),
                    vec![cleared_owned(Some("engine"))]
                )),
                BatchOutcome::Applied
            );
            assert!(sim.state.ranks[&0].is_degraded());
            assert_eq!(gauge(), Some(1.0));
            assert_eq!(
                sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
                BatchOutcome::Applied
            );
            assert_eq!(gauge(), Some(0.0));
        }

        assert_eq!(
            sim.feed(&batch(next(&mut r1), Some(1), vec![stored(None, &[1, 2])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![removed(&[1]), stored(Some(999), &[3])]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(next(&mut r1), Some(1), vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(30, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    cleared_owned(Some("engine")),
                ]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&1].is_degraded());
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&1].is_degraded());
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored(None, &[40]), removed(&[40])]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![
                    stored(None, &[2]),
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(1, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored(None, &[1]),
                    removed(&[1]),
                    removed_ev(&[1], Some(1), None)
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(2)],
                        kv_cache_spec_kind: Some("full_attention".into()),
                        group_idx: Some(0),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(90, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(99)],
                    ownership: Some("kvcr".into()),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(2)],
                        kv_cache_spec_kind: Some("full_attention".into()),
                        group_idx: Some(0),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(2, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(99)],
                    ownership: Some("kvcr".into()),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(2, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(1)],
                        kv_cache_spec_kind: Some("full_attention".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(1)],
                        kv_cache_spec_kind: Some("full_attention".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        let mut g_sim = Sim::new();
        assert_eq!(
            g_sim.feed(&batch(1, Some(1), vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            g_sim.feed(&batch(
                1,
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(99, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(16),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(1)],
                        group_idx: Some(2),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            g_sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(g_sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            g_sim.feed(&batch(2, Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        let mut mask0_sim = Sim::new();
        assert_eq!(
            mask0_sim.feed(&batch(
                1,
                Some(1),
                vec![
                    stored(None, &[1]),
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(98, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(17),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            mask0_sim.feed(&batch(
                1,
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(1)],
                        group_idx: Some(16),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            mask0_sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(mask0_sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        let mut win_grow = Sim::new();
        assert_eq!(
            win_grow.feed(&batch(
                1,
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(5)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            win_grow.feed(&batch(1, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(win_grow.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        let mut win_dup = Sim::new();
        assert_eq!(
            win_dup.feed(&batch(
                1,
                Some(1),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(1)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            win_dup.feed(&batch(
                1,
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            win_dup.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(win_dup.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
    });
}

#[test]
fn pending_cap_and_arena_cap_refusals_keep_holds_exact() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut pending_sim = Sim::new();
        assert_eq!(
            pending_sim.feed(&batch(1, Some(1), vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            pending_sim.feed(&batch(
                2,
                Some(1),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        let view = pending_sim
            .state
            .index
            .groups
            .clone()
            .expect("hybrid group view");
        let cap = 1usize << 20;
        let filler: Vec<SequenceHash> = (10_000..10_000 + cap as u64).map(SequenceHash).collect();
        assert_eq!(view.waiting(1u16 << 1, &filler), cap);
        assert_eq!(view.dropped_blocks(), 0);

        assert_eq!(
            pending_sim.feed(&batch(
                1,
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(view.dropped_blocks(), 1);
        assert_eq!(
            pending_sim.feed(&batch(
                1,
                Some(2),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(10_000, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(view.dropped_blocks(), 1);
        assert_eq!(
            pending_sim.feed(&batch(3, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(!pending_sim.state.ranks[&0].is_degraded());
        assert!(pending_sim.state.ranks[&2].is_degraded());
        assert_eq!(gauge(), Some(1.0));

        const CHAINS: i64 = 196_609;
        let mut cap_sim = Sim::new();
        let fill: Vec<KvCacheEvent> = (0..CHAINS)
            .map(|chain| stored(None, &[1, 1_000 + chain]))
            .collect();
        assert_eq!(
            cap_sim.feed(&batch(1, Some(1), fill)),
            BatchOutcome::Applied
        );
        assert_eq!(
            cap_sim.feed(&batch(1, Some(0), vec![stored(Some(1), &[2_000_001])])),
            BatchOutcome::Applied
        );
        assert_eq!(cap_sim.state.index.counters.cap_refused_stores, 1);
        assert_eq!(cap_sim.state.index.counters.cap_refused_blocks, 1);
        assert_eq!(
            cap_sim.feed(&batch(1, Some(2), vec![stored(None, &[1, 2_000_000])])),
            BatchOutcome::Applied
        );
        assert_eq!(cap_sim.state.index.counters.cap_refused_stores, 2);
        assert_eq!(cap_sim.state.index.counters.cap_refused_blocks, 2);
        assert_eq!(
            cap_sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
            BatchOutcome::Applied
        );
        assert!(!cap_sim.state.ranks[&0].is_degraded());
        assert!(cap_sim.state.ranks[&2].is_degraded());
        assert_eq!(gauge(), Some(1.0));
    });
}

#[test]
fn removals_emptying_the_index_retire_holds_without_clearing_degraded() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = "worker=\"grpc://w1:9000\"";
    let gauge = || series_value(&handle, "smg_kv_event_degraded_ranks", &[worker]);

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let mut sim = Sim::new();
        let (mut r0, mut r1) = (0u64, 0u64);
        let next = |seq: &mut u64| {
            *seq += 1;
            *seq
        };

        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![stored(None, &[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![removed(&[1])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![stored(None, &[2])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![removed(&[2])])),
            BatchOutcome::Applied
        );
        let far = r1 + 1 + GAP_CLEAR_THRESHOLD + 1;
        let gap = batch(far, Some(1), vec![stored(None, &[3])]);
        assert_eq!(
            sim.feed(&gap),
            BatchOutcome::Gap {
                expected: r1 + 1,
                received: far,
            }
        );
        assert_eq!(sim.feed(&gap), BatchOutcome::Applied);
        r1 = far;
        assert!(sim.state.ranks[&1].is_degraded());
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r1), Some(1), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(10)],
                        kv_cache_spec_kind: Some("full_attention".into()),
                        group_idx: Some(0),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(10, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![removed(&[10])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(11)],
                        kv_cache_spec_kind: Some("full_attention".into()),
                        group_idx: Some(0),
                        ..Default::default()
                    }),
                    stored_ev(KvBlocksStored {
                        blocks: vec![sized_block(11, 4, false)],
                        kv_cache_spec_kind: Some("sliding_window".into()),
                        group_idx: Some(1),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![removed(&[11])])),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![removed_ev(&[11], Some(1), None)]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(20, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(21, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                })]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![removed_ev(&[21], Some(1), None)]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored(None, &[30]),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(30)],
                        tier: Some(KvCacheTier::Host as i32),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![removed_ev(&[30], None, Some(KvCacheTier::Device))]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![kv_cache_cleared()])),
            BatchOutcome::Applied
        );
        assert_eq!(gauge(), Some(0.0));

        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![
                    stored(None, &[31]),
                    stored_ev(KvBlocksStored {
                        blocks: vec![kv_block(31)],
                        tier: Some(KvCacheTier::Host as i32),
                        ..Default::default()
                    }),
                ]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![removed_ev(&[31], None, Some(KvCacheTier::Device))]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r0),
                Some(0),
                vec![removed_ev(&[31], None, Some(KvCacheTier::Host))]
            )),
            BatchOutcome::Applied
        );
        assert_eq!(
            sim.feed(&batch(
                next(&mut r1),
                Some(1),
                vec![cleared_owned(Some("engine"))]
            )),
            BatchOutcome::Applied
        );
        assert!(!sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(0.0));

        let small_gap_seq = r0 + 5;
        let small_gap = batch(small_gap_seq, Some(0), vec![stored(None, &[50])]);
        assert_eq!(
            sim.feed(&small_gap),
            BatchOutcome::Gap {
                expected: r0 + 1,
                received: small_gap_seq,
            }
        );
        assert_eq!(sim.feed(&small_gap), BatchOutcome::Applied);
        r0 = small_gap_seq;
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
        assert_eq!(
            sim.feed(&batch(next(&mut r0), Some(0), vec![removed(&[50])])),
            BatchOutcome::Applied
        );
        assert_eq!(sim.indexer.worker_block_count(sim.worker), 0);
        assert!(sim.state.ranks[&0].is_degraded());
        assert_eq!(gauge(), Some(1.0));
    });
}

#[test]
fn pooled_main_signal_store_with_empty_group_store_sets_holds() {
    let mut sim = Sim::new();
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert!(sim
        .state
        .index
        .groups
        .as_deref()
        .is_some_and(|v| v.knows(1)));
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);

    assert_eq!(
        sim.feed(&batch(
            1,
            Some(0),
            vec![
                removed(&[1]),
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(sim.indexer.worker_block_count(sim.worker), 1);
    assert!(sim
        .state
        .index
        .blocks
        .contains_key(SequenceHash::from(2i64)));

    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        sim.state.ranks[&0].is_degraded(),
        "rank 0 held sole live block 2 via MainSignal"
    );

    assert_eq!(
        sim.feed(&batch(2, Some(0), vec![kv_cache_cleared()])),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(
            3,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![kv_block(10)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(
            3,
            Some(0),
            vec![
                removed(&[10]),
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(11)],
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(12)],
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(4, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        sim.state.ranks[&0].is_degraded(),
        "kindless MainAndGroup stores placed live blocks 11 and 12"
    );
}

#[test]
fn pooled_unshown_group_kindless_store_in_later_batch_sets_holds() {
    let mut sim = Sim::new();
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(
            2,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![],
                kv_cache_spec_kind: Some("full_attention".into()),
                group_idx: Some(1),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );

    assert_eq!(
        sim.feed(&batch(
            1,
            Some(0),
            vec![
                removed(&[1]),
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(2),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert!(sim
        .state
        .index
        .blocks
        .contains_key(SequenceHash::from(2i64)));

    assert_eq!(
        sim.feed(&batch(3, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        sim.state.ranks[&0].is_degraded(),
        "unshown group 1 kindless store routed to Main and placed block 2"
    );
}

#[test]
fn pooled_unlearned_overflow_group_store_routes_to_main_and_sets_holds() {
    let mut sim = Sim::new();
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![kv_block(1)],
                kv_cache_spec_kind: Some("full_attention".into()),
                group_idx: Some(0),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(99, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(17),
                    ..Default::default()
                }),
                removed(&[1]),
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    group_idx: Some(16),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert!(sim
        .state
        .index
        .blocks
        .contains_key(SequenceHash::from(2i64)));

    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        sim.state.ranks[&0].is_degraded(),
        "unlearned group 16 routed to Main and placed sole live block 2"
    );
}

#[test]
fn pooled_main_group_shown_drop_does_not_hide_group_pending_placement() {
    let cap = 1usize << 20;
    let filler: Vec<SequenceHash> = (10_000..10_000 + cap as u64).map(SequenceHash).collect();

    let mut sim = Sim::new();
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(15),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(15),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    let view = sim.state.index.groups.clone().expect("group view");
    assert_eq!(view.waiting(1u16 << 15, &filler), cap);
    assert_eq!(view.dropped_blocks(), 0);

    assert_eq!(
        sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(50)],
                    parent_block_hash: Some(999),
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(10_000, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(3),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(sim.state.index.counters.main_signal_dropped, 1);
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        sim.state.ranks[&0].is_degraded(),
        "rank 0 placed group-3 bit on existing pending block 10_000"
    );

    let mut overflow_sim = Sim::new();
    assert_eq!(
        overflow_sim.feed(&batch(
            1,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(16),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    let view = overflow_sim.state.index.groups.clone().expect("group view");
    assert_eq!(view.waiting(1u16 << 1, &filler), cap);
    assert_eq!(
        overflow_sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(50)],
                    parent_block_hash: Some(999),
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(9_000_000, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(3),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(
        overflow_sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        !overflow_sim.state.ranks[&0].is_degraded(),
        "signal group 16 skipped waiting, so the single drop was rank 0's store"
    );

    let mut multi_sim = Sim::new();
    assert_eq!(
        multi_sim.feed(&batch(
            1,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(2),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    let view = multi_sim.state.index.groups.clone().expect("group view");
    assert_eq!(view.waiting(1u16 << 1, &filler), cap);
    assert_eq!(
        multi_sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(50)],
                    parent_block_hash: Some(999),
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(9_000_000, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(3),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(view.dropped_blocks(), 1);
    assert_eq!(
        multi_sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        !multi_sim.state.ranks[&0].is_degraded(),
        "two signal groups skipped waiting, so the single drop was rank 0's store"
    );

    let mut named_unretained_sim = Sim::new();
    assert_eq!(
        named_unretained_sim.feed(&batch(
            1,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        named_unretained_sim.feed(&batch(
            2,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![kv_block(1)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    let view = named_unretained_sim
        .state
        .index
        .groups
        .clone()
        .expect("group view");
    assert_eq!((view.retained_blocks(), view.named_blocks()), (0, 1));
    assert_eq!(view.waiting(1u16 << 1, &filler), cap);
    assert_eq!(
        named_unretained_sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(50)],
                    parent_block_hash: Some(999),
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(9_000_000, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(3),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(view.dropped_blocks(), 2);
    assert_eq!(
        named_unretained_sim.feed(&batch(3, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        !named_unretained_sim.state.ranks[&0].is_degraded(),
        "unretained named block adds zero restarted drops, so rank 0's store was dropped"
    );

    let mut retained_sim = Sim::new();
    assert_eq!(
        retained_sim.feed(&batch(
            1,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 4, false)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        retained_sim.feed(&batch(
            2,
            Some(1),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![kv_block(1)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(1),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    let view = retained_sim.state.index.groups.clone().expect("group view");
    assert_eq!((view.retained_blocks(), view.named_blocks()), (1, 1));
    assert_eq!(view.waiting(1u16 << 1, &filler), cap);
    assert_eq!(
        retained_sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(50)],
                    parent_block_hash: Some(999),
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(10_000, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(3),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(view.dropped_blocks(), 2);
    assert_eq!(
        retained_sim.feed(&batch(3, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        retained_sim.state.ranks[&0].is_degraded(),
        "restarted + waiting accounted for both drops; rank 0 placed on pending 10_000"
    );
}

#[test]
fn pooled_main_stored_promotion_removed_in_same_batch_does_not_set_holds() {
    let mut sim = Sim::new();
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(2, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(1, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    let view = sim.state.index.groups.clone().expect("group view");
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.pending_blocks(), 1);

    assert_eq!(
        sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(1)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                removed(&[1]),
                removed_ev(&[1], Some(1), None),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(view.retained_blocks(), 1);
    assert_eq!(view.pending_blocks(), 0);

    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        !sim.state.ranks[&0].is_degraded(),
        "rank 0 removed both main and group 1 before batch end"
    );

    assert_eq!(
        sim.feed(&batch(
            3,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(2)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(2, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(3, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(
            2,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(3)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                removed(&[3]),
                removed_ev(&[3], Some(1), None),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(4, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        !sim.state.ranks[&0].is_degraded(),
        "empty group store beside removed main_stored promotion must not set holds"
    );

    assert_eq!(
        sim.feed(&batch(
            5,
            Some(1),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(4)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(5, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(
            3,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![kv_block(5)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                removed(&[5]),
                removed_ev(&[5], Some(1), None),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(4, 4, false)],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(15),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(
        sim.feed(&batch(6, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        sim.state.ranks[&0].is_degraded(),
        "group 15 store placed on named block 4 beside removed promotion"
    );
}

#[test]
fn pooled_deferred_store_uses_post_pass1_block_of_record() {
    let mut sim = Sim::new();
    assert_eq!(
        sim.feed(&batch(
            1,
            Some(1),
            vec![
                cleared_owned(Some("engine")),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(1, 16, true)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![],
                    kv_cache_spec_kind: Some("sliding_window".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(sim.state.index.block_of_record(), Some(16));

    assert_eq!(
        sim.feed(&batch(
            1,
            Some(0),
            vec![
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(1, 16, true)],
                    group_idx: Some(1),
                    tier: Some(KvCacheTier::Host as i32),
                    ..Default::default()
                }),
                stored_ev(KvBlocksStored {
                    blocks: vec![sized_block(99, 32, false)],
                    kv_cache_spec_kind: Some("full_attention".into()),
                    group_idx: Some(1),
                    ..Default::default()
                }),
            ]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(sim.state.index.block_of_record(), Some(32));
    assert_eq!(sim.state.index.counters.sub_block_stores, 1);

    assert_eq!(
        sim.feed(&batch(
            2,
            Some(0),
            vec![stored_ev(KvBlocksStored {
                blocks: vec![sized_block(1, 16, false)],
                kv_cache_spec_kind: Some("sliding_window".into()),
                group_idx: Some(2),
                ..Default::default()
            })]
        )),
        BatchOutcome::Applied
    );
    assert_eq!(sim.state.index.counters.sub_block_stores, 2);

    assert_eq!(
        sim.feed(&batch(2, Some(1), vec![cleared_owned(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert!(
        !sim.state.ranks[&0].is_degraded(),
        "both deferred kindless main store and group store were rejected as sub-block"
    );
}
