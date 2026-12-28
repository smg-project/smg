//! Memory reclamation invariants for `KvTables` across replay, restart, gap clear, and resync.
//! Every wave descends from one root anchor so shard placement never perturbs arena sizing.

use std::collections::BTreeMap;

use kv_index::ChainIndexStats;
use smg_worker::kv_events::port::{
    BatchFacts, BatchOutcome, KvCursor, ResyncReason, SnapshotChunk,
};

use super::{
    admitted, batch, chain, held, ranked, stored, Drive, Event, Kept, SequenceHash, StoredBlock,
    ABANDONED_CURSOR, GAP_CLEAR_THRESHOLD, MODEL,
};
use crate::engine::view::WorkerId;

const WAVE_BRANCHES: usize = 3;
const WAVE_RUNS: usize = 1 + WAVE_BRANCHES;
const WAVE_BLOCKS: usize = 4 + WAVE_BRANCHES * 4;
const SHARED_ANCHOR: u64 = 1;

struct Wave {
    stem_contents: Vec<u64>,
    stem: Vec<StoredBlock>,
    branch_contents: Vec<Vec<u64>>,
    branch_tails: Vec<Vec<StoredBlock>>,
}

impl Wave {
    fn new(anchor: u64, tag: u64, branches: usize) -> Self {
        let stem_contents = vec![anchor, tag + 1, tag + 2, tag + 3];
        let stem = chain(&stem_contents);
        let mut branch_contents = Vec::with_capacity(branches);
        let mut branch_tails = Vec::with_capacity(branches);
        for branch in 0..branches {
            let base = tag + 100 * (branch as u64 + 1);
            let contents = vec![anchor, tag + 1, base + 1, base + 2, base + 3, base + 4];
            let full = chain(&contents);
            branch_tails.push(full[2..].to_vec());
            branch_contents.push(contents);
        }
        Self {
            stem_contents,
            stem,
            branch_contents,
            branch_tails,
        }
    }

    fn stem_parent(&self) -> SequenceHash {
        self.stem[1].seq_hash
    }

    fn stem_event(&self) -> Vec<Event> {
        stored(None, &self.stem)
    }

    fn branch_event(&self, idx: usize) -> Vec<Event> {
        stored(Some(self.stem_parent()), &self.branch_tails[idx])
    }

    fn stem_hashes(&self) -> Vec<SequenceHash> {
        self.stem.iter().map(|block| block.seq_hash).collect()
    }

    fn branch_hashes(&self, idx: usize) -> Vec<SequenceHash> {
        self.branch_tails[idx]
            .iter()
            .map(|block| block.seq_hash)
            .collect()
    }

    fn snapshot_events(&self, indices: &[usize], first_chunk: bool) -> Vec<Event> {
        let mut events = Vec::with_capacity(indices.len() + if first_chunk { 2 } else { 0 });
        if first_chunk {
            events.push(Event::Cleared);
            events.push(Event::Stored {
                parent: None,
                blocks: self.stem.clone(),
            });
        }
        for &idx in indices {
            events.push(Event::Stored {
                parent: Some(self.stem_parent()),
                blocks: self.branch_tails[idx].clone(),
            });
        }
        events
    }
}

fn chain_stats(store: &Kept, model: &str) -> ChainIndexStats {
    let table = store.kv().table.lock();
    table
        .indexes
        .get(model)
        .expect("model index")
        .index
        .chain
        .stats()
}

fn chain_is_empty(store: &Kept, model: &str) -> bool {
    let table = store.kv().table.lock();
    table
        .indexes
        .get(model)
        .expect("model index")
        .index
        .chain
        .is_empty()
}

fn snapshot_facts(sequence: u64, unknown_before: bool) -> BatchFacts {
    BatchFacts {
        sequence,
        clears: false,
        snapshot: Some(SnapshotChunk { unknown_before }),
        publisher_incarnation: 0,
    }
}

fn populate_wave(store: &Kept, id: WorkerId, rank: u16, seq: &mut u64, wave: &Wave) -> u64 {
    *seq += 1;
    let first_seq = *seq;
    assert_eq!(
        store.drive(id, rank, batch(*seq), &wave.stem_event()),
        BatchOutcome::Applied
    );
    for idx in 0..wave.branch_tails.len() {
        *seq += 1;
        assert_eq!(
            store.drive(id, rank, batch(*seq), &wave.branch_event(idx)),
            BatchOutcome::Applied
        );
    }
    first_seq
}

fn drive_two_chunk_snapshot(
    store: &Kept,
    id: WorkerId,
    rank: u16,
    stamp: u64,
    unknown_before: bool,
    wave: &Wave,
) {
    assert_eq!(
        store.drive(
            id,
            rank,
            snapshot_facts(stamp, unknown_before),
            &wave.snapshot_events(&[0], true),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.cursor(id, rank),
        Some(KvCursor {
            applied: stamp,
            replay_pending: false,
            degraded: unknown_before,
            publisher_incarnation: 0,
        })
    );
    assert_eq!(
        store.drive(
            id,
            rank,
            snapshot_facts(stamp + 1, unknown_before),
            &wave.snapshot_events(&[1, 2], false),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.cursor(id, rank),
        Some(KvCursor {
            applied: stamp + 1,
            replay_pending: false,
            degraded: unknown_before,
            publisher_incarnation: 0,
        })
    );
}

fn assert_fully_reclaimed(
    store: &Kept,
    baseline: ChainIndexStats,
    context: &str,
) -> ChainIndexStats {
    let stats = chain_stats(store, MODEL);
    let baseline_live_slots = baseline.runs_allocated - baseline.runs_free;
    assert!(chain_is_empty(store, MODEL), "{context}: index not empty");
    assert_eq!(stats.runs_live, 0, "{context}: runs_live");
    assert_eq!(stats.blocks_live, 0, "{context}: blocks_live");
    assert_eq!(stats.child_entries, 0, "{context}: child_entries");
    assert_eq!(stats.child_tombstones, 0, "{context}: child_tombstones");
    assert_eq!(
        stats.runs_allocated - stats.runs_free,
        baseline_live_slots,
        "{context}: unrecycled run slots"
    );
    assert!(stats.arena_free_bytes > 0, "{context}: arena_free_bytes");
    assert_eq!(
        stats.arena_bytes - stats.arena_free_bytes,
        baseline.arena_bytes,
        "{context}: unreleased arena bytes"
    );
    stats
}

#[derive(Debug, PartialEq, Eq)]
struct StatsSnapshot {
    runs_allocated: usize,
    runs_free: usize,
    runs_live: usize,
    runs_died: usize,
    blocks_live: usize,
    arena_bytes: usize,
    arena_free_bytes: usize,
    child_entries: usize,
    child_tombstones: usize,
}

fn stats_snapshot(stats: ChainIndexStats) -> StatsSnapshot {
    StatsSnapshot {
        runs_allocated: stats.runs_allocated,
        runs_free: stats.runs_free,
        runs_live: stats.runs_live,
        runs_died: stats.runs_died,
        blocks_live: stats.blocks_live,
        arena_bytes: stats.arena_bytes,
        arena_free_bytes: stats.arena_free_bytes,
        child_entries: stats.child_entries,
        child_tombstones: stats.child_tombstones,
    }
}

#[test]
fn gap_replay_evictions_and_duplicate_batches_reclaim_runs_and_keep_arena_steady() {
    let store = Kept::new();
    let id = admitted(&store, "w");
    let baseline = chain_stats(&store, MODEL);

    let mut seq = 10u64;
    let mut steady = None;

    for wave_idx in 1..=5u64 {
        let wave = Wave::new(wave_idx * 1_000 + 1, wave_idx * 10_000, WAVE_BRANCHES);
        let first_seq = populate_wave(&store, id, 0, &mut seq, &wave);

        let live = chain_stats(&store, MODEL);
        assert_eq!(live.runs_live, WAVE_RUNS);
        assert_eq!(live.blocks_live, WAVE_BLOCKS);
        assert_eq!(live.child_entries, WAVE_BRANCHES);
        assert_eq!(store.indexed_blocks(id, 0), WAVE_BLOCKS);
        assert_eq!(
            held(&store, MODEL, &wave.branch_contents[0]),
            BTreeMap::from([(id, 6)])
        );

        let expected = seq + 1;
        let gap_seq = seq + 3;
        let stem_evict = vec![Event::Removed(wave.stem_hashes())];
        assert_eq!(
            store.drive(id, 0, batch(gap_seq), &stem_evict),
            BatchOutcome::Gap {
                expected,
                received: gap_seq,
            }
        );
        assert!(store.cursor(id, 0).expect("heard").replay_pending);
        assert_eq!(chain_stats(&store, MODEL).blocks_live, WAVE_BLOCKS);
        assert_eq!(store.indexed_blocks(id, 0), 16);

        let mut pair_hashes = wave.branch_hashes(0);
        pair_hashes.extend(wave.branch_hashes(1));
        assert_eq!(
            store.drive(id, 0, batch(expected), &[Event::Removed(pair_hashes)]),
            BatchOutcome::Applied
        );
        assert_eq!(store.indexed_blocks(id, 0), 8);
        assert_eq!(
            store.drive(
                id,
                0,
                batch(expected + 1),
                &[Event::Removed(wave.branch_hashes(2))],
            ),
            BatchOutcome::Applied
        );
        assert_eq!(store.indexed_blocks(id, 0), 4);
        assert_eq!(
            store.drive(id, 0, batch(gap_seq), &stem_evict),
            BatchOutcome::Applied
        );
        assert_eq!(store.indexed_blocks(id, 0), 0);
        seq = gap_seq;

        let cursor = store.cursor(id, 0).expect("heard");
        assert_eq!(
            cursor,
            KvCursor {
                applied: seq,
                replay_pending: false,
                degraded: false,
                publisher_incarnation: 0,
            }
        );
        assert!(held(&store, MODEL, &wave.branch_contents[0]).is_empty());

        let reclaimed = assert_fully_reclaimed(&store, baseline, &format!("wave {wave_idx}"));
        let expected_steady =
            *steady.get_or_insert((reclaimed.arena_bytes, reclaimed.runs_allocated));
        assert_eq!(
            (reclaimed.arena_bytes, reclaimed.runs_allocated),
            expected_steady,
            "wave {wave_idx}: steady-state arena grew"
        );

        let before_dups = stats_snapshot(reclaimed);
        for dup in 0..50u64 {
            let stale_seq = first_seq + (dup % (seq - first_seq + 1));
            let events = if dup % 2 == 0 {
                stem_evict.clone()
            } else {
                wave.stem_event()
            };
            assert_eq!(
                store.drive(id, 0, batch(stale_seq), &events),
                BatchOutcome::Skipped
            );
        }
        assert_eq!(
            stats_snapshot(chain_stats(&store, MODEL)),
            before_dups,
            "wave {wave_idx}: duplicate batches perturbed stats"
        );
    }
}

#[test]
fn publisher_restart_and_large_gap_clear_reclaim_blocks_and_reuse_arena_memory() {
    let store = Kept::new();
    let id = admitted(&store, "w");
    let baseline = chain_stats(&store, MODEL);

    let mut seq = 10u64;
    let mut steady = None;

    for cycle in 1..=4u64 {
        let wave_a = Wave::new(cycle * 10_000 + 1, cycle * 100_000, WAVE_BRANCHES);
        populate_wave(&store, id, 0, &mut seq, &wave_a);
        assert_eq!(chain_stats(&store, MODEL).runs_live, WAVE_RUNS);
        assert_eq!(chain_stats(&store, MODEL).blocks_live, WAVE_BLOCKS);

        if cycle % 2 == 1 {
            assert_eq!(store.drive(id, 0, batch(0), &[]), BatchOutcome::Applied);
            seq = 0;
        } else {
            store.reconnected(id);
            assert_eq!(store.drive(id, 0, batch(2), &[]), BatchOutcome::Applied);
            seq = 2;
        }
        assert_eq!(store.resyncs(ResyncReason::PublisherRestart), cycle);
        assert_eq!(store.indexed_blocks(id, 0), 0);
        assert!(held(&store, MODEL, &wave_a.branch_contents[0]).is_empty());

        let after_restart =
            assert_fully_reclaimed(&store, baseline, &format!("cycle {cycle} restart"));
        let expected_steady =
            *steady.get_or_insert((after_restart.arena_bytes, after_restart.runs_allocated));
        assert_eq!(
            (after_restart.arena_bytes, after_restart.runs_allocated),
            expected_steady,
            "cycle {cycle} restart: steady-state arena grew"
        );

        let wave_b = Wave::new(
            cycle * 10_000 + 5_001,
            cycle * 100_000 + 50_000,
            WAVE_BRANCHES,
        );
        populate_wave(&store, id, 0, &mut seq, &wave_b);
        assert_eq!(chain_stats(&store, MODEL).runs_live, WAVE_RUNS);
        assert_eq!(chain_stats(&store, MODEL).blocks_live, WAVE_BLOCKS);

        let expected = seq + 1;
        assert_eq!(
            store.drive(id, 0, batch(expected + 10), &[]),
            BatchOutcome::Gap {
                expected,
                received: expected + 10,
            }
        );
        let far = expected + GAP_CLEAR_THRESHOLD + 1;
        assert_eq!(store.drive(id, 0, batch(far), &[]), BatchOutcome::Applied);
        seq = far;

        assert_eq!(store.resyncs(ResyncReason::GapCleared), cycle);
        assert!(store.cursor(id, 0).expect("heard").degraded);
        assert_eq!(store.indexed_blocks(id, 0), 0);
        assert!(held(&store, MODEL, &wave_b.branch_contents[0]).is_empty());

        let after_gap =
            assert_fully_reclaimed(&store, baseline, &format!("cycle {cycle} gap clear"));
        assert_eq!(
            (after_gap.arena_bytes, after_gap.runs_allocated),
            expected_steady,
            "cycle {cycle} gap clear: steady-state arena grew"
        );
    }
}

#[test]
fn resync_and_abandoned_snapshot_recovery_reclaim_runs_and_keep_arena_steady() {
    let store = Kept::new();
    let id = admitted(&store, "w");
    let baseline = chain_stats(&store, MODEL);

    let mut seq = 0u64;
    let initial = Wave::new(1, 1_000, WAVE_BRANCHES);
    populate_wave(&store, id, 0, &mut seq, &initial);
    assert_eq!(chain_stats(&store, MODEL).runs_live, WAVE_RUNS);
    assert_eq!(chain_stats(&store, MODEL).blocks_live, WAVE_BLOCKS);

    let mut steady = None;

    for cycle in 1..=4u64 {
        let base = cycle * 100_000;

        store.resync(id, Some(0), ResyncReason::DataLoss);
        assert_eq!(store.indexed_blocks(id, 0), 0);
        let after_dl = assert_fully_reclaimed(&store, baseline, &format!("cycle {cycle} DataLoss"));
        let expected_steady =
            *steady.get_or_insert((after_dl.arena_bytes, after_dl.runs_allocated));
        assert_eq!(
            (after_dl.arena_bytes, after_dl.runs_allocated),
            expected_steady,
            "cycle {cycle} DataLoss: steady-state arena grew"
        );

        let wave_dl = Wave::new(base + 1, base + 10_000, WAVE_BRANCHES);
        drive_two_chunk_snapshot(&store, id, 0, cycle * 100 + 10, false, &wave_dl);
        let live_dl = chain_stats(&store, MODEL);
        assert_eq!(live_dl.runs_live, WAVE_RUNS);
        assert_eq!(live_dl.blocks_live, WAVE_BLOCKS);
        assert_eq!(
            (live_dl.arena_bytes, live_dl.runs_allocated),
            expected_steady
        );
        assert_eq!(
            held(&store, MODEL, &wave_dl.branch_contents[2]),
            BTreeMap::from([(id, 6)])
        );

        store.resync(id, Some(0), ResyncReason::OutOfRange);
        assert_eq!(store.indexed_blocks(id, 0), 0);
        assert!(held(&store, MODEL, &wave_dl.branch_contents[0]).is_empty());
        let after_oor =
            assert_fully_reclaimed(&store, baseline, &format!("cycle {cycle} OutOfRange"));
        assert_eq!(
            (after_oor.arena_bytes, after_oor.runs_allocated),
            expected_steady,
            "cycle {cycle} OutOfRange: steady-state arena grew"
        );

        let wave_oor = Wave::new(base + 2, base + 20_000, WAVE_BRANCHES);
        drive_two_chunk_snapshot(&store, id, 0, cycle * 100 + 20, true, &wave_oor);
        assert!(store.cursor(id, 0).expect("heard").degraded);
        assert_eq!(chain_stats(&store, MODEL).runs_live, WAVE_RUNS);
        assert_eq!(chain_stats(&store, MODEL).blocks_live, WAVE_BLOCKS);

        store.resync(id, Some(0), ResyncReason::Snapshot);
        let after_snap = assert_fully_reclaimed(
            &store,
            baseline,
            &format!("cycle {cycle} pre-partial snapshot"),
        );
        assert_eq!(
            (after_snap.arena_bytes, after_snap.runs_allocated),
            expected_steady
        );

        let wave_partial = Wave::new(base + 3, base + 30_000, WAVE_BRANCHES);
        let partial_facts = snapshot_facts(cycle * 100 + 30, false);
        assert_eq!(
            store.drive(
                id,
                0,
                partial_facts,
                &wave_partial.snapshot_events(&[0], true),
            ),
            BatchOutcome::Applied
        );
        assert_eq!(
            store.cursor(id, 0).expect("heard").applied,
            cycle * 100 + 30
        );
        assert_eq!(chain_stats(&store, MODEL).runs_live, 2);
        assert_eq!(chain_stats(&store, MODEL).blocks_live, 8);

        store.resync(id, Some(0), ResyncReason::SnapshotAbandoned);
        assert_eq!(store.cursor(id, 0), Some(ABANDONED_CURSOR));
        assert_eq!(store.indexed_blocks(id, 0), 0);
        let after_abandon = assert_fully_reclaimed(
            &store,
            baseline,
            &format!("cycle {cycle} abandoned snapshot"),
        );
        assert_eq!(
            (after_abandon.arena_bytes, after_abandon.runs_allocated),
            expected_steady,
            "cycle {cycle} abandoned snapshot: steady-state arena grew"
        );

        store.resync(id, Some(0), ResyncReason::Snapshot);
        assert_eq!(store.indexed_blocks(id, 0), 0);
        assert!(held(&store, MODEL, &wave_partial.branch_contents[0]).is_empty());
        let after_replace_clear = assert_fully_reclaimed(
            &store,
            baseline,
            &format!("cycle {cycle} replacement snapshot"),
        );
        assert_eq!(
            (
                after_replace_clear.arena_bytes,
                after_replace_clear.runs_allocated
            ),
            expected_steady,
            "cycle {cycle} replacement snapshot: steady-state arena grew"
        );

        let wave_replace = Wave::new(base + 4, base + 40_000, WAVE_BRANCHES);
        drive_two_chunk_snapshot(&store, id, 0, cycle * 100 + 40, false, &wave_replace);
        let live_replace = chain_stats(&store, MODEL);
        assert_eq!(live_replace.runs_live, WAVE_RUNS);
        assert_eq!(live_replace.blocks_live, WAVE_BLOCKS);
        assert_eq!(
            (live_replace.arena_bytes, live_replace.runs_allocated),
            expected_steady
        );
        assert_eq!(
            held(&store, MODEL, &wave_replace.branch_contents[1]),
            BTreeMap::from([(id, 6)])
        );
    }

    assert_eq!(store.resyncs(ResyncReason::DataLoss), 4);
    assert_eq!(store.resyncs(ResyncReason::OutOfRange), 4);
    assert_eq!(store.resyncs(ResyncReason::SnapshotAbandoned), 4);
    assert_eq!(store.resyncs(ResyncReason::Snapshot), 8);
}

#[test]
fn single_dp_rank_restart_reclaims_only_restarted_rank_and_keeps_sibling_live() {
    const WARMUP_WAVES: u64 = 6;
    const TOTAL_WAVES: u64 = 14;

    let store = Kept::new();
    let r0 = store.upsert(ranked("engine", 0, 2)).id();
    let r1 = store.upsert(ranked("engine", 1, 2)).id();
    let baseline = chain_stats(&store, MODEL);

    let mut r1_seq = 0u64;
    let r1_wave = Wave::new(SHARED_ANCHOR, 100, 1);
    populate_wave(&store, r1, 1, &mut r1_seq, &r1_wave);
    assert_eq!(store.indexed_blocks(r1, 1), 8);
    assert_eq!(
        held(&store, MODEL, &r1_wave.branch_contents[0]),
        BTreeMap::from([(r1, 6)])
    );

    let mut r0_seq = 9u64;
    let mut steady = None;

    for wave_idx in 1..=TOTAL_WAVES {
        let r0_wave = Wave::new(SHARED_ANCHOR, wave_idx * 1_000, 2);
        populate_wave(&store, r0, 0, &mut r0_seq, &r0_wave);

        let populated = chain_stats(&store, MODEL);
        assert_eq!(populated.runs_live, 5);
        assert_eq!(populated.blocks_live, 19);
        assert_eq!(populated.partial_entries, 1);
        assert_eq!(store.indexed_blocks(r0, 0), 12);
        assert_eq!(store.indexed_blocks(r1, 1), 8);
        assert_eq!(
            held(&store, MODEL, &r0_wave.branch_contents[0]),
            BTreeMap::from([(r0, 6), (r1, 1)])
        );
        assert_eq!(
            held(&store, MODEL, &r1_wave.branch_contents[0]),
            BTreeMap::from([(r0, 1), (r1, 6)])
        );

        if wave_idx % 2 == 1 {
            assert_eq!(store.drive(r0, 0, batch(0), &[]), BatchOutcome::Applied);
            r0_seq = 0;
        } else {
            store.reconnected(r0);
            assert_eq!(store.drive(r0, 0, batch(2), &[]), BatchOutcome::Applied);
            r0_seq = 2;
        }

        let after_restart = chain_stats(&store, MODEL);
        assert_eq!(store.resyncs(ResyncReason::PublisherRestart), wave_idx);
        assert_eq!(store.indexed_blocks(r0, 0), 0);
        assert_eq!(store.indexed_blocks(r1, 1), 8);
        assert_eq!(after_restart.runs_live, 2);
        assert_eq!(after_restart.blocks_live, 8);
        assert_eq!(after_restart.partial_entries, 0);
        assert!(after_restart.arena_free_bytes > populated.arena_free_bytes);
        assert_eq!(
            store.cursor(r1, 1),
            Some(KvCursor {
                applied: r1_seq,
                replay_pending: false,
                degraded: false,
                publisher_incarnation: 0,
            })
        );
        assert_eq!(
            held(&store, MODEL, &r1_wave.stem_contents),
            BTreeMap::from([(r1, 4)])
        );
        assert_eq!(
            held(&store, MODEL, &r1_wave.branch_contents[0]),
            BTreeMap::from([(r1, 6)])
        );
        assert_eq!(
            held(&store, MODEL, &r0_wave.branch_contents[0]),
            BTreeMap::from([(r1, 1)])
        );

        if wave_idx == WARMUP_WAVES {
            steady = Some((after_restart.arena_bytes, after_restart.runs_allocated));
        } else if let Some(expected_steady) = steady {
            assert_eq!(
                (populated.arena_bytes, populated.runs_allocated),
                expected_steady,
                "wave {wave_idx} populated: steady-state arena grew"
            );
            assert_eq!(
                (after_restart.arena_bytes, after_restart.runs_allocated),
                expected_steady,
                "wave {wave_idx} restart: steady-state arena grew"
            );
        }
    }

    store.resync(r1, Some(1), ResyncReason::DataLoss);
    assert_fully_reclaimed(&store, baseline, "final sibling clear");
}

#[test]
fn a_large_unrecovered_gap_clears_blocks_and_marks_lane_degraded_until_resync_or_removal() {
    let store = Kept::new();
    let a = admitted(&store, "a");
    let pre_gap = chain(&[1, 2, 3]);
    let post_gap = chain(&[7, 8]);
    assert_eq!(
        store.drive(a, 0, batch(1), &stored(None, &pre_gap)),
        BatchOutcome::Applied
    );
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(a, 3)]));

    let far = 2 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        store.drive(a, 0, batch(far), &stored(None, &post_gap[..1])),
        BatchOutcome::Gap {
            expected: 2,
            received: far,
        }
    );
    assert_eq!(
        store.drive(a, 0, batch(far), &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3]),
        BTreeMap::new(),
        "no phantom pre-gap blocks stay credited"
    );
    assert_eq!(held(&store, MODEL, &[7]), BTreeMap::from([(a, 1)]));
    assert!(store.cursor(a, 0).expect("heard").degraded);
    assert_eq!(store.resyncs(ResyncReason::GapCleared), 1);
    #[cfg(feature = "controller")]
    {
        assert_eq!(store.kv().lane_metrics().get(&a), Some(&(1, true)));
        let summary = store.kv().summary(&[]);
        assert_eq!((summary.live, summary.resyncing), (0, 1));
    }

    assert_eq!(
        store.drive(
            a,
            0,
            batch(far + 1),
            &stored(Some(post_gap[0].seq_hash), &post_gap[1..])
        ),
        BatchOutcome::Applied
    );
    assert!(store.cursor(a, 0).expect("heard").degraded);

    let partial = snapshot_facts(far + 5, true);
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(a, 0, partial, &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert!(store.cursor(a, 0).expect("heard").degraded);
    #[cfg(feature = "controller")]
    {
        assert_eq!(store.kv().lane_metrics().get(&a), Some(&(1, true)));
        let summary = store.kv().summary(&[]);
        assert_eq!((summary.live, summary.resyncing), (0, 1));
    }

    let whole = snapshot_facts(far + 10, false);
    store.resync(a, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(a, 0, whole, &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert!(!store.cursor(a, 0).expect("heard").degraded);
    #[cfg(feature = "controller")]
    {
        assert_eq!(store.kv().lane_metrics().get(&a), Some(&(1, false)));
        let summary = store.kv().summary(&[]);
        assert_eq!((summary.live, summary.resyncing), (1, 0));
    }

    let far2 = far + 11 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        store.drive(a, 0, batch(far2), &stored(None, &post_gap[..1])),
        BatchOutcome::Gap {
            expected: far + 11,
            received: far2,
        }
    );
    assert_eq!(
        store.drive(a, 0, batch(far2), &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert!(store.cursor(a, 0).expect("heard").degraded);
    assert_eq!(
        store.drive(a, 0, batch(far2 + 1), &[Event::Cleared]),
        BatchOutcome::Applied
    );
    assert_eq!(store.indexed_blocks(a, 0), 0);
    assert!(!store.cursor(a, 0).expect("heard").degraded);
    #[cfg(feature = "controller")]
    {
        assert_eq!(store.kv().lane_metrics().get(&a), Some(&(0, false)));
        let summary = store.kv().summary(&[]);
        assert_eq!((summary.live, summary.resyncing), (1, 0));
    }

    let far3 = far2 + 2 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        store.drive(a, 0, batch(far3), &stored(None, &post_gap[..1])),
        BatchOutcome::Gap {
            expected: far2 + 2,
            received: far3,
        }
    );
    assert_eq!(
        store.drive(a, 0, batch(far3), &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert!(store.cursor(a, 0).expect("heard").degraded);
    assert_eq!(
        store.drive(a, 0, batch(far3 - 2), &stored(None, &post_gap[..1])),
        BatchOutcome::Skipped
    );
    assert!(store.cursor(a, 0).expect("heard").degraded);
    store.reconnected(a);
    assert_eq!(
        store.drive(a, 0, batch(far3 - 2), &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert!(!store.cursor(a, 0).expect("heard").degraded);

    let far4 = far3 - 1 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        store.drive(a, 0, batch(far4), &stored(None, &post_gap[..1])),
        BatchOutcome::Gap {
            expected: far3 - 1,
            received: far4,
        }
    );
    assert_eq!(
        store.drive(a, 0, batch(far4), &stored(None, &post_gap[..1])),
        BatchOutcome::Applied
    );
    assert!(store.cursor(a, 0).expect("heard").degraded);
    #[cfg(feature = "controller")]
    assert_eq!(store.kv().summary(&[]).resyncing, 1);

    let revision = store.row(a).expect("row").revision;
    store.remove(a, revision).expect("removed");
    assert_eq!(store.cursor(a, 0), None);
    #[cfg(feature = "controller")]
    {
        assert!(!store.kv().lane_metrics().contains_key(&a));
        let summary = store.kv().summary(&[]);
        assert_eq!((summary.lanes, summary.live, summary.resyncing), (0, 0, 0));
    }
}

#[test]
fn rank_cursor_admit_clear_separates_restart_from_cache_clear() {
    use crate::worker_host::kv_cursor::{BatchAdmission, RankCursor};

    let mut cursor = RankCursor::default();
    assert_eq!(cursor.admit(1, false, 0), BatchAdmission::Apply);
    let far = 2 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        cursor.admit(far, false, 0),
        BatchAdmission::Replay { expected: 2 }
    );
    assert_eq!(
        cursor.admit(far, false, 0),
        BatchAdmission::Unrecovered {
            missed: far - 2,
            cleared: true,
        }
    );
    assert_eq!(
        cursor.view(),
        KvCursor {
            applied: far,
            replay_pending: false,
            degraded: true,
            publisher_incarnation: 0,
        }
    );
    assert_eq!(
        cursor.admit_clear(far - 2, false, true, 0),
        BatchAdmission::Stale
    );
    assert!(cursor.view().degraded);
    assert_eq!(
        cursor.admit_clear(far + 1, false, false, 0),
        BatchAdmission::Apply
    );
    assert!(cursor.view().degraded);
    assert_eq!(
        cursor.admit_clear(far + 2, false, true, 0),
        BatchAdmission::Apply
    );
    assert!(!cursor.view().degraded);

    assert_eq!(
        cursor.admit_clear(far + 6, false, true, 0),
        BatchAdmission::Replay { expected: far + 3 }
    );
    assert_eq!(
        cursor.admit_clear(far + 6, false, true, 0),
        BatchAdmission::Unrecovered {
            missed: 3,
            cleared: false,
        }
    );
    assert!(!cursor.view().degraded);

    let far2 = far + 7 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        cursor.admit_clear(far2, false, true, 0),
        BatchAdmission::Replay { expected: far + 7 }
    );
    assert_eq!(
        cursor.admit_clear(far2, false, true, 0),
        BatchAdmission::Unrecovered {
            missed: far2 - (far + 7),
            cleared: true,
        }
    );
    assert!(!cursor.view().degraded);

    let far3 = far2 + 2 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        cursor.admit(far3, false, 0),
        BatchAdmission::Replay { expected: far2 + 1 }
    );
    assert_eq!(
        cursor.admit(far3, false, 0),
        BatchAdmission::Unrecovered {
            missed: far3 - (far2 + 1),
            cleared: true,
        }
    );
    assert!(cursor.view().degraded);
    assert_eq!(
        cursor.admit_clear(far3 - 2, true, true, 0),
        BatchAdmission::Restart
    );
    assert!(!cursor.view().degraded);

    let far4 = far3 + GAP_CLEAR_THRESHOLD + 1;
    assert_eq!(
        cursor.admit(far4, false, 0),
        BatchAdmission::Replay { expected: far3 - 1 }
    );
    assert_eq!(
        cursor.admit(far4, false, 0),
        BatchAdmission::Unrecovered {
            missed: far4 - (far3 - 1),
            cleared: true,
        }
    );
    assert!(cursor.view().degraded);
    assert_eq!(
        cursor.admit_clear(far4 - 2, false, false, 0),
        BatchAdmission::Stale
    );
    assert!(cursor.view().degraded);
    cursor.reconnected();
    assert_eq!(
        cursor.admit_clear(far4 - 2, false, false, 0),
        BatchAdmission::Restart
    );
    assert!(!cursor.view().degraded);
}

#[test]
fn kv_adapter_clears_degraded_only_on_effective_cache_clears() {
    use std::sync::Arc;

    use smg_worker::{
        common_proto::{
            kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheCleared, KvCacheEvent,
            KvEventBatch,
        },
        kv_events::{batch_facts, port::KvEventSink, KvEventHost},
        registry::WorkerRegistry,
    };

    use crate::{
        store::{MemoryStore, Registrant, Signals, WorkerFacts},
        worker_host::{KvHost, KvTables, Members, Objects},
    };

    fn make_batch(sequence_number: u64, events: Vec<Data>) -> KvEventBatch {
        KvEventBatch {
            sequence_number,
            events: events
                .into_iter()
                .map(|data| KvCacheEvent {
                    data: Some(data),
                    ..KvCacheEvent::default()
                })
                .collect(),
            ..KvEventBatch::default()
        }
    }

    fn store_event(block_hash: i64, width: i32) -> Data {
        Data::Stored(KvBlocksStored {
            blocks: vec![KvBlock {
                block_hash,
                token_ids: (0..width as u32)
                    .map(|i| block_hash as u32 * 64 + i)
                    .collect(),
                block_size: width,
                ..KvBlock::default()
            }],
            ..KvBlocksStored::default()
        })
    }

    fn clear_event(ownership: Option<&str>) -> Data {
        Data::Cleared(KvCacheCleared {
            ownership: ownership.map(str::to_owned),
        })
    }

    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(Arc::clone(&tables)));
    let url = "grpc://w-clear:1";
    let row = objects
        .upsert(
            &store,
            WorkerFacts {
                key: url.into(),
                engine: url.into(),
                incarnation: 1,
                models: vec![MODEL.into()],
                dp_size: 1,
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("upsert")
        .id();
    let worker = registry.get_by_url(url).expect("worker");
    let host = KvHost::new(Arc::clone(&objects));
    let ticket = host.enroll(&worker, MODEL);
    let (sink, feed_id) = host.open(ticket, &worker, MODEL).expect("open feed");
    assert_eq!(feed_id, row);

    let feed = |b: &KvEventBatch| sink.admit(feed_id, 0, batch_facts(b), b);

    assert_eq!(
        feed(&make_batch(1, vec![store_event(1, 16)])),
        BatchOutcome::Applied
    );
    assert_eq!(tables.indexed_blocks(row, 0), 1);
    assert!(!tables.cursor(row, 0).expect("heard").degraded);

    let far = 2 + GAP_CLEAR_THRESHOLD + 1;
    let gap = make_batch(far, vec![store_event(2, 16)]);
    assert_eq!(
        feed(&gap),
        BatchOutcome::Gap {
            expected: 2,
            received: far,
        }
    );
    assert_eq!(feed(&gap), BatchOutcome::Applied);
    assert_eq!(tables.indexed_blocks(row, 0), 1);
    assert!(tables.cursor(row, 0).expect("heard").degraded);
    #[cfg(feature = "controller")]
    {
        assert_eq!(tables.lane_metrics().get(&row), Some(&(1, true)));
        assert_eq!(tables.summary(&[]).resyncing, 1);
    }

    assert_eq!(
        feed(&make_batch(far + 1, vec![clear_event(Some("kvcr"))])),
        BatchOutcome::Applied
    );
    assert_eq!(tables.indexed_blocks(row, 0), 1);
    assert!(tables.cursor(row, 0).expect("heard").degraded);

    assert_eq!(
        feed(&make_batch(far + 2, vec![clear_event(Some("KVCR"))])),
        BatchOutcome::Applied
    );
    assert_eq!(tables.indexed_blocks(row, 0), 1);
    assert!(tables.cursor(row, 0).expect("heard").degraded);

    assert_eq!(
        feed(&make_batch(far, vec![clear_event(Some("engine"))])),
        BatchOutcome::Skipped
    );
    assert_eq!(tables.indexed_blocks(row, 0), 1);
    assert!(tables.cursor(row, 0).expect("heard").degraded);

    assert_eq!(
        feed(&make_batch(far + 3, vec![clear_event(Some("engine"))])),
        BatchOutcome::Applied
    );
    assert_eq!(tables.indexed_blocks(row, 0), 0);
    assert!(!tables.cursor(row, 0).expect("heard").degraded);
    #[cfg(feature = "controller")]
    {
        assert_eq!(tables.lane_metrics().get(&row), Some(&(0, false)));
        let summary = tables.summary(&[]);
        assert_eq!((summary.live, summary.resyncing), (1, 0));
    }

    let far2 = far + 4 + GAP_CLEAR_THRESHOLD + 1;
    let kvcr_gap = make_batch(far2, vec![clear_event(Some("kvcr")), store_event(3, 16)]);
    assert_eq!(
        feed(&kvcr_gap),
        BatchOutcome::Gap {
            expected: far + 4,
            received: far2,
        }
    );
    assert_eq!(feed(&kvcr_gap), BatchOutcome::Applied);
    assert!(tables.cursor(row, 0).expect("heard").degraded);

    let clear_and_store = make_batch(far2 + 1, vec![clear_event(None), store_event(4, 32)]);
    assert_eq!(feed(&clear_and_store), BatchOutcome::Applied);
    assert!(!tables.cursor(row, 0).expect("heard").degraded);
    assert_eq!(tables.indexed_blocks(row, 0), 1);
    assert_eq!(tables.block_size(MODEL), Some(32));

    let far3 = far2 + 2 + GAP_CLEAR_THRESHOLD + 1;
    let engine_gap = make_batch(far3, vec![clear_event(Some("engine"))]);
    assert_eq!(
        feed(&engine_gap),
        BatchOutcome::Gap {
            expected: far2 + 2,
            received: far3,
        }
    );
    assert_eq!(feed(&engine_gap), BatchOutcome::Applied);
    assert!(!tables.cursor(row, 0).expect("heard").degraded);
    assert_eq!(tables.indexed_blocks(row, 0), 0);

    let small_gap = make_batch(far3 + 5, vec![store_event(5, 32)]);
    assert_eq!(
        feed(&small_gap),
        BatchOutcome::Gap {
            expected: far3 + 1,
            received: far3 + 5,
        }
    );
    assert_eq!(feed(&small_gap), BatchOutcome::Applied);
    assert!(tables.cursor(row, 0).expect("heard").degraded);
    assert_eq!(
        feed(&make_batch(far3 + 3, vec![clear_event(None)])),
        BatchOutcome::Applied
    );
    assert!(!tables.cursor(row, 0).expect("heard").degraded);
    assert_eq!(tables.resyncs(ResyncReason::PublisherRestart), 1);
}
