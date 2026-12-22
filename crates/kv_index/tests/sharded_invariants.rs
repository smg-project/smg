//! Public-API invariants for `ShardedChainIndex`: shard sizing, multi-shard lookup and head
//! tracking, worker lifecycle isolation, and per-shard counter aggregation.
#![expect(clippy::expect_used)]

mod common;

use common::{blocks_of, content};
use kv_index::{
    ApplyError, ChainBlockMap, ChainIndexStats, ContentHash, OverlapScores, ReferenceIndexer,
    SequenceHash, ShardedChainIndex, StoredBlock, SHARD_SHIFT,
};

fn sorted_scores(scores: OverlapScores) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = scores.scores.into_iter().collect();
    out.sort_unstable();
    out
}

fn chain(stream: u64, len: usize) -> Vec<ContentHash> {
    (0..len).map(|pos| content(stream, pos)).collect()
}

fn stats_fields(stats: &ChainIndexStats) -> [(&'static str, usize); 19] {
    let ChainIndexStats {
        runs_allocated,
        runs_free,
        runs_live,
        blocks_live,
        arena_bytes,
        arena_free_bytes,
        arena_chunk_bytes,
        header_bytes,
        slab_bytes,
        engine_conflicts,
        cap_refusals,
        landing_mismatches: _,
        moved_hashes,
        splits_by_branch: _,
        splits_by_hole,
        splits_by_mid_run_store,
        splits_by_prefix_holders,
        runs_died,
        partial_entries,
        max_partials: _,
        child_entries,
        child_tombstones,
    } = *stats;
    [
        ("runs_allocated", runs_allocated),
        ("runs_free", runs_free),
        ("runs_live", runs_live),
        ("blocks_live", blocks_live),
        ("arena_bytes", arena_bytes),
        ("arena_free_bytes", arena_free_bytes),
        ("arena_chunk_bytes", arena_chunk_bytes),
        ("header_bytes", header_bytes),
        ("slab_bytes", slab_bytes),
        ("engine_conflicts", engine_conflicts),
        ("cap_refusals", cap_refusals),
        ("moved_hashes", moved_hashes),
        ("splits_by_hole", splits_by_hole),
        ("splits_by_mid_run_store", splits_by_mid_run_store),
        ("splits_by_prefix_holders", splits_by_prefix_holders),
        ("runs_died", runs_died),
        ("partial_entries", partial_entries),
        ("child_entries", child_entries),
        ("child_tombstones", child_tombstones),
    ]
}

fn assert_stats_eq(left: &ChainIndexStats, right: &ChainIndexStats) {
    assert_eq!(stats_fields(left), stats_fields(right));
    assert_eq!(left.max_partials, right.max_partials);
    assert_eq!(left.splits_by_branch, right.splits_by_branch);
    assert_eq!(left.landing_mismatches, right.landing_mismatches);
}

#[test]
fn with_shards_and_default_preserve_requested_or_clamped_shard_count() {
    assert_eq!(ShardedChainIndex::default().shards(), 1);
    assert_eq!(ShardedChainIndex::with_shards(0).shards(), 1);
    assert_eq!(ShardedChainIndex::new(0, 4).shards(), 1);
    assert_eq!(ShardedChainIndex::with_shards(4).shards(), 4);

    let index = ShardedChainIndex::with_shards(2);
    assert_eq!(index.shards(), 2);
    assert!(index.is_empty());

    let w0 = index.intern_worker_in(0, "s0").unwrap();
    let mut last_s1 = 0;
    for i in 0..65 {
        last_s1 = index.intern_worker_in(1, &format!("s1_{i}")).unwrap();
    }
    assert_eq!(ShardedChainIndex::shard_of(w0), 0);
    assert_eq!(ShardedChainIndex::shard_of(last_s1), 1);
    assert_eq!(ShardedChainIndex::local_id(last_s1), 64);

    let contents = chain(1, 6);
    let blocks = blocks_of(&contents);
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    index.apply_stored(w0, &blocks[..4], None, &mut m0).unwrap();
    index.apply_stored(last_s1, &blocks, None, &mut m1).unwrap();

    let mut expected = vec![(w0, 4), (last_s1, 6)];
    expected.sort_unstable();
    assert_eq!(
        sorted_scores(index.find_matches(&contents, false)),
        expected
    );
}

#[test]
#[should_panic(expected = "at most")]
fn new_panics_when_shard_count_exceeds_id_bit_width() {
    let _ = ShardedChainIndex::new((1 << (32 - SHARD_SHIFT)) + 1, 1);
}

#[test]
#[should_panic(expected = "shard 2 of 2")]
fn intern_worker_in_panics_on_out_of_range_shard() {
    let index = ShardedChainIndex::with_shards(2);
    let _ = index.intern_worker_in(2, "out_of_range");
}

#[test]
fn score_into_sums_runs_walked_and_merges_matches_across_shards() {
    struct Tagged(u64);

    let index = ShardedChainIndex::with_shards(3);
    let w0 = index.intern_worker_in(0, "s0").unwrap();
    let w1 = index.intern_worker_in(1, "s1").unwrap();
    let w2a = index.intern_worker_in(2, "s2a").unwrap();
    let w2b = index.intern_worker_in(2, "s2b").unwrap();
    assert_eq!(w2a, 2 << SHARD_SHIFT);
    assert_eq!(w2b, (2 << SHARD_SHIFT) | 1);

    let query = chain(10, 6);
    let blocks = blocks_of(&query);
    let unrelated = blocks_of(&chain(11, 4));
    let (mut m0, mut m1, mut m2a, mut m2b) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    // Shard 0 holds one 6-block run; shard 1 holds an unrelated chain; shard 2 hangs a 3-block
    // child off the shared 3-block run, so walking the full query traverses 1 + 0 + 2 = 3 runs.
    index.apply_stored(w0, &blocks, None, &mut m0).unwrap();
    index.apply_stored(w1, &unrelated, None, &mut m1).unwrap();
    index
        .apply_stored(w2a, &blocks[..3], None, &mut m2a)
        .unwrap();
    index
        .apply_stored(w2b, &blocks[..3], None, &mut m2b)
        .unwrap();
    index
        .apply_stored(w2b, &blocks[3..], Some(blocks[2].seq_hash), &mut m2b)
        .unwrap();

    let mut empty_reports = Vec::new();
    assert_eq!(
        index.score_into(
            &[] as &[ContentHash],
            |c| c.0,
            false,
            |w, s| {
                empty_reports.push((w, s));
            }
        ),
        0
    );
    assert!(empty_reports.is_empty());

    let missing = [content(999, 0)];
    assert_eq!(
        index.score_into(
            &missing,
            |c| c.0,
            false,
            |w, s| {
                empty_reports.push((w, s));
            }
        ),
        0
    );
    assert!(empty_reports.is_empty());

    let per_shard_walked: Vec<usize> = (0..3)
        .map(|shard| index.score_shard_into(shard, &query, |c| c.0, false, |_, _| {}))
        .collect();
    assert_eq!(per_shard_walked, vec![1, 0, 2]);

    let tagged: Vec<Tagged> = query.iter().map(|c| Tagged(c.0)).collect();
    let mut reported = Vec::new();
    let walked = index.score_into(&tagged, |t| t.0, false, |w, s| reported.push((w, s)));
    reported.sort_unstable();
    assert_eq!(walked, 3);
    assert_eq!(reported, sorted_scores(index.find_matches(&query, false)));
    assert_eq!(reported, vec![(w0, 6), (w2a, 3), (w2b, 6)]);

    let mut early = Vec::new();
    let early_walked = index.score_into(&query, |c| c.0, true, |w, s| early.push((w, s)));
    early.sort_unstable();
    assert_eq!(early_walked, 2);
    assert_eq!(early, sorted_scores(index.find_matches(&query, true)));
    assert_eq!(early, vec![(w0, 1), (w2a, 1), (w2b, 1)]);

    let single = ShardedChainIndex::with_shards(1);
    let sw = single.intern_worker("only").unwrap();
    let mut sm = ChainBlockMap::default();
    single.apply_stored(sw, &blocks, None, &mut sm).unwrap();
    let mut single_reports = Vec::new();
    assert_eq!(
        single.score_into(&query, |c| c.0, false, |w, s| single_reports.push((w, s))),
        1
    );
    assert_eq!(single_reports, vec![(sw, 6)]);
}

#[test]
fn shards_holding_head_tracks_live_roots_through_stores_and_evictions() {
    let index = ShardedChainIndex::with_shards(3);
    let w0a = index.intern_worker_in(0, "w0a").unwrap();
    let w0b = index.intern_worker_in(0, "w0b").unwrap();
    let w1 = index.intern_worker_in(1, "w1").unwrap();
    let w2 = index.intern_worker_in(2, "w2").unwrap();

    let head = content(20, 0);
    let unused_head = content(21, 0);
    let chain_a = blocks_of(&[head, content(20, 1)]);
    let chain_b = blocks_of(&[head, content(22, 1)]);
    let chain_c = blocks_of(&[head, content(23, 1)]);

    let (mut m0a, mut m0b, mut m1, mut m2) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    assert_eq!(index.shards_holding_head(head.0), 0);
    assert_eq!(index.shards_holding_head(unused_head.0), 0);

    index.apply_stored(w0a, &chain_a, None, &mut m0a).unwrap();
    assert_eq!(index.shards_holding_head(head.0), 1);

    // A second worker on the same shard does not double-count the shard.
    index.apply_stored(w0b, &chain_a, None, &mut m0b).unwrap();
    assert_eq!(index.shards_holding_head(head.0), 1);

    index.apply_stored(w2, &chain_b, None, &mut m2).unwrap();
    assert_eq!(index.shards_holding_head(head.0), 2);

    index.apply_stored(w1, &chain_c, None, &mut m1).unwrap();
    assert_eq!(index.shards_holding_head(head.0), 3);
    assert_eq!(index.shards_holding_head(unused_head.0), 0);

    index.apply_cleared(w2, &mut m2);
    assert_eq!(index.shards_holding_head(head.0), 2);

    index.remove_worker(w1, m1);
    assert_eq!(index.shards_holding_head(head.0), 1);

    let removed_a: Vec<SequenceHash> = chain_a.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0a, &removed_a, &mut m0a);
    assert_eq!(index.shards_holding_head(head.0), 1);

    index.apply_cleared(w0b, &mut m0b);
    assert_eq!(index.shards_holding_head(head.0), 0);
    assert!(index.is_empty());
}

#[test]
fn worker_lifecycle_stays_isolated_across_shards_and_reuses_freed_slots() {
    let index = ShardedChainIndex::new(2, 2);
    let mut reference = ReferenceIndexer::new();

    let a = index.intern_worker("a").unwrap();
    let b = index.intern_worker("b").unwrap();
    assert_eq!(ShardedChainIndex::shard_of(a), 0);
    assert_eq!(ShardedChainIndex::shard_of(b), 1);
    // Re-interning an existing name is idempotent and does not advance round-robin.
    assert_eq!(index.intern_worker("a").unwrap(), a);
    assert_eq!(index.intern_worker_in(1, "a").unwrap(), a);
    let c = index.intern_worker("c").unwrap();
    assert_eq!(ShardedChainIndex::shard_of(c), 0);
    assert!(index.intern_worker_in(0, "shard0_full").is_err());
    let d = index.intern_worker_in(1, "d").unwrap();
    assert_eq!(ShardedChainIndex::shard_of(d), 1);
    assert!(index.intern_worker_in(1, "shard1_full").is_err());

    let shared = chain(30, 5);
    let blocks = blocks_of(&shared);
    let (mut ma, mut mb, mut mc, mut md) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    assert!(matches!(
        index.apply_stored(a, &blocks[1..2], Some(blocks[0].seq_hash), &mut ma),
        Err(ApplyError::WorkerNotTracked)
    ));
    index.apply_stored(a, &blocks[..3], None, &mut ma).unwrap();
    reference.apply_stored(a, &blocks[..3], None).unwrap();
    assert!(matches!(
        index.apply_stored(a, &blocks[4..5], Some(blocks[3].seq_hash), &mut ma),
        Err(ApplyError::ParentBlockNotFound)
    ));

    index.apply_stored(c, &blocks[..3], None, &mut mc).unwrap();
    reference.apply_stored(c, &blocks[..3], None).unwrap();
    // Same content stored on shard 0 by two workers counts once in shard 0's distinct entries.
    assert_eq!(index.shard(0).entry_count(), 3);
    assert_eq!(index.entry_count(), 3);
    assert_eq!(index.current_size(), 6);

    // Storing identical content on shard 1 counts once per shard.
    index.apply_stored(b, &blocks, None, &mut mb).unwrap();
    reference.apply_stored(b, &blocks, None).unwrap();
    assert_eq!(index.shard(1).entry_count(), 5);
    assert_eq!(index.entry_count(), 8);
    assert_eq!(index.current_size(), 11);

    // Removing `a` frees its slot and clearing `c` (which keeps its slot) empties shard 0 only.
    index.remove_worker(a, ma);
    reference.remove_worker(a);
    assert_eq!(index.worker_id("a"), None);
    index.apply_cleared(c, &mut mc);
    reference.apply_cleared(c);
    assert_eq!(index.worker_id("c"), Some(c));
    assert!(index.shard(0).is_empty());
    assert!(!index.is_empty());
    assert_eq!(index.worker_block_count(c), 0);
    assert_eq!(index.worker_block_count(b), 5);
    assert!(index.is_held(b, &mb, blocks[4].seq_hash));
    assert!(!index.is_held(c, &mc, blocks[0].seq_hash));

    // Freed slot on shard 0 accepts a new worker; removed name can be re-interned there.
    let a_reborn = index.intern_worker_in(0, "a").unwrap();
    assert_eq!(ShardedChainIndex::shard_of(a_reborn), 0);
    assert_eq!(
        ShardedChainIndex::local_id(a_reborn),
        ShardedChainIndex::local_id(a)
    );
    assert_eq!(index.worker_id("a"), Some(a_reborn));

    index.apply_stored(d, &blocks[..2], None, &mut md).unwrap();
    reference.apply_stored(d, &blocks[..2], None).unwrap();
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(
        sorted_scores(index.find_matches(&shared, false)),
        reference
            .find_matches(&shared)
            .into_iter()
            .collect::<Vec<_>>()
    );
}

struct ShardWorkload {
    stream_base: u64,
    prefix_splits: usize,
    extra_partials: usize,
    hole_splits: usize,
    mid_run_splits: usize,
    engine_conflict_pairs: usize,
    landing_mismatches: usize,
    moved_hashes: usize,
    child_tombstone_groups: usize,
    cap_refusals: usize,
    freed_ephemerals: usize,
}

fn populate_shard_with_all_live_counters(
    index: &ShardedChainIndex,
    shard: usize,
    workload: &ShardWorkload,
    oversized: &[StoredBlock],
) {
    let mut workers = Vec::with_capacity(18);
    let mut maps = Vec::with_capacity(18);
    for i in 0..18 {
        let w = index
            .intern_worker_in(shard, &format!("s{shard}_w{i}"))
            .expect("intern worker");
        workers.push(w);
        maps.push(ChainBlockMap::default());
    }

    let mut next_stream = workload.stream_base;
    let mut alloc_stream = || {
        let s = next_stream;
        next_stream += 1;
        s
    };

    // 1. Prefix-holder splits: 17 workers share the exact 4-block head of a 20-block run.
    for _ in 0..workload.prefix_splits {
        let prefix_blocks = blocks_of(&chain(alloc_stream(), 20));
        index
            .apply_stored(workers[0], &prefix_blocks, None, &mut maps[0])
            .expect("store full run");
        for i in 1..18 {
            index
                .apply_stored(workers[i], &prefix_blocks[..4], None, &mut maps[i])
                .expect("store shared prefix");
        }
    }

    // 2. Partial entries on a dedicated run.
    let partial_blocks = blocks_of(&chain(alloc_stream(), 8));
    index
        .apply_stored(workers[0], &partial_blocks, None, &mut maps[0])
        .expect("store partial base");
    for i in 0..workload.extra_partials {
        let len = 2 + i;
        index
            .apply_stored(
                workers[i + 1],
                &partial_blocks[..len],
                None,
                &mut maps[i + 1],
            )
            .expect("store partial prefix");
    }

    // 3. Hole splits: remove an interior block so one worker spans both sides of a hole.
    for _ in 0..workload.hole_splits {
        let hole_blocks = blocks_of(&chain(alloc_stream(), 6));
        index
            .apply_stored(workers[0], &hole_blocks, None, &mut maps[0])
            .expect("store hole chain");
        index.apply_removed(workers[0], &[hole_blocks[2].seq_hash], &mut maps[0]);
    }

    // 4. Mid-run store splits: store twin seq_hashes, drop original tail, then store under a twin.
    for _ in 0..workload.mid_run_splits {
        let s = alloc_stream();
        let mid_blocks = blocks_of(&chain(s, 8));
        index
            .apply_stored(workers[0], &mid_blocks, None, &mut maps[0])
            .expect("store mid-run base");
        let twins: Vec<StoredBlock> = mid_blocks[4..8]
            .iter()
            .enumerate()
            .map(|(i, b)| StoredBlock {
                seq_hash: SequenceHash((s << 32) | 0x1000 | i as u64),
                content_hash: b.content_hash,
            })
            .collect();
        index
            .apply_stored(
                workers[0],
                &twins,
                Some(mid_blocks[3].seq_hash),
                &mut maps[0],
            )
            .expect("store twin tail");
        let drop_tail: Vec<SequenceHash> = mid_blocks[4..8].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(workers[0], &drop_tail, &mut maps[0]);
        index
            .apply_stored(
                workers[0],
                &mid_blocks[6..8],
                Some(twins[1].seq_hash),
                &mut maps[0],
            )
            .expect("store under twin parent");
    }

    // 5. Engine conflicts: same content under different seq_hashes on the same worker (twins).
    for _ in 0..workload.engine_conflict_pairs {
        let s = alloc_stream();
        let conflict_contents = chain(s, 2);
        let conflict_a = blocks_of(&conflict_contents);
        let conflict_b = [
            StoredBlock {
                seq_hash: SequenceHash((s << 32) | 0x2001),
                content_hash: conflict_contents[0],
            },
            StoredBlock {
                seq_hash: SequenceHash((s << 32) | 0x2002),
                content_hash: conflict_contents[1],
            },
        ];
        index
            .apply_stored(workers[0], &conflict_a, None, &mut maps[0])
            .expect("store conflict base");
        index
            .apply_stored(workers[0], &conflict_b, None, &mut maps[0])
            .expect("store conflicting seq_hashes");
    }

    // 6. Landing mismatches: matching seq_hash at landing with different content hash.
    for _ in 0..workload.landing_mismatches {
        let s = alloc_stream();
        let other = alloc_stream();
        let landing_a = blocks_of(&chain(s, 2));
        let landing_b = [
            landing_a[0],
            StoredBlock {
                seq_hash: landing_a[1].seq_hash,
                content_hash: content(other, 1),
            },
        ];
        index
            .apply_stored(workers[0], &landing_a, None, &mut maps[0])
            .expect("store landing base");
        index
            .apply_stored(workers[1], &landing_b, None, &mut maps[1])
            .expect("store mismatched landing");
    }

    // 7. Moved hashes: same seq_hash stored at position 0, then moved to position 1.
    for _ in 0..workload.moved_hashes {
        let s = alloc_stream();
        let moved_block = StoredBlock {
            seq_hash: SequenceHash((s << 32) | 0x3001),
            content_hash: content(s, 0),
        };
        let moved_prefix = StoredBlock {
            seq_hash: SequenceHash((s << 32) | 0x3002),
            content_hash: content(s, 1),
        };
        index
            .apply_stored(workers[0], &[moved_block], None, &mut maps[0])
            .expect("store initial position");
        index
            .apply_stored(workers[0], &[moved_prefix, moved_block], None, &mut maps[0])
            .expect("move hash to position 1");
    }

    // 8. Child tombstones: four branches under one parent, then remove one child without compacting.
    for _ in 0..workload.child_tombstone_groups {
        let parent = content(alloc_stream(), 0);
        let mut branch_children = Vec::new();
        for _ in 0..4 {
            let branch = blocks_of(&[parent, content(alloc_stream(), 1)]);
            index
                .apply_stored(workers[0], &branch, None, &mut maps[0])
                .expect("store child branch");
            branch_children.push(branch[1].seq_hash);
        }
        index.apply_removed(workers[0], &[branch_children[1]], &mut maps[0]);
    }

    // 9. Cap refusals: a single run exceeding one arena chunk is refused immediately.
    for _ in 0..workload.cap_refusals {
        assert!(matches!(
            index.apply_stored(workers[0], oversized, None, &mut maps[0]),
            Err(ApplyError::ArenaCapReached { placed: 0 })
        ));
    }

    // 10. Ephemeral runs stored before bulk removal keep headers and arena arrays on free lists.
    let mut ephemeral_batches = Vec::with_capacity(workload.freed_ephemerals);
    for _ in 0..workload.freed_ephemerals {
        let ephemeral = blocks_of(&chain(alloc_stream(), 4));
        index
            .apply_stored(workers[0], &ephemeral, None, &mut maps[0])
            .expect("store ephemeral run");
        ephemeral_batches.push(ephemeral.iter().map(|b| b.seq_hash).collect::<Vec<_>>());
    }
    for hashes in ephemeral_batches {
        index.apply_removed(workers[0], &hashes, &mut maps[0]);
    }
}

#[test]
fn stats_sums_all_live_counters_and_bytes_across_shards() {
    let index = ShardedChainIndex::new(2, 32);
    let oversized = vec![
        StoredBlock {
            seq_hash: SequenceHash(u64::MAX - 1),
            content_hash: ContentHash(u64::MAX - 1),
        };
        1 << 20
    ];

    let shard0 = ShardWorkload {
        stream_base: 100,
        prefix_splits: 1,
        extra_partials: 3,
        hole_splits: 1,
        mid_run_splits: 1,
        engine_conflict_pairs: 2,
        landing_mismatches: 2,
        moved_hashes: 2,
        child_tombstone_groups: 3,
        cap_refusals: 3,
        freed_ephemerals: 6,
    };
    let shard1 = ShardWorkload {
        stream_base: 1000,
        prefix_splits: 2,
        extra_partials: 1,
        hole_splits: 4,
        mid_run_splits: 3,
        engine_conflict_pairs: 4,
        landing_mismatches: 5,
        moved_hashes: 4,
        child_tombstone_groups: 5,
        cap_refusals: 6,
        freed_ephemerals: 8,
    };

    populate_shard_with_all_live_counters(&index, 0, &shard0, &oversized);
    populate_shard_with_all_live_counters(&index, 1, &shard1, &oversized);

    let per_shard = index.shard_stats();
    assert_eq!(per_shard.len(), 2);
    for (shard, stats) in per_shard.iter().enumerate() {
        assert_stats_eq(stats, &index.shard(shard).stats());
    }

    let total = index.stats();
    let total_fields = stats_fields(&total);
    let s0 = stats_fields(&per_shard[0]);
    let s1 = stats_fields(&per_shard[1]);
    for ((name, sum), ((_, left), (_, right))) in
        total_fields.into_iter().zip(s0.into_iter().zip(s1))
    {
        assert!(left > 0, "shard 0 {name} must be non-zero");
        assert!(right > 0, "shard 1 {name} must be non-zero");
        assert_eq!(sum, left + right, "total {name} must equal shard sum");
    }

    for (i, (name_a, val_a)) in total_fields.iter().enumerate() {
        for (name_b, val_b) in &total_fields[i + 1..] {
            assert_ne!(
                val_a, val_b,
                "summed stats fields {name_a} and {name_b} collide at {val_a}"
            );
        }
    }

    assert_eq!(total.arena_chunk_bytes, 2 * 8 * 1024 * 1024);
    assert_eq!(total.splits_by_branch, 0);
    assert_eq!(per_shard[0].splits_by_branch, 0);
    assert_eq!(per_shard[1].splits_by_branch, 0);
    assert_eq!(total.landing_mismatches, 0);
    assert_eq!(per_shard[0].landing_mismatches, 0);
    assert_eq!(per_shard[1].landing_mismatches, 0);
    assert_eq!(
        total.max_partials,
        per_shard[0].max_partials.max(per_shard[1].max_partials)
    );
}

#[test]
fn stats_takes_maximum_of_max_partials_across_shards() {
    let index = ShardedChainIndex::new(3, 8);
    for (shard, partial_count) in [(0usize, 1usize), (1, 3), (2, 2)] {
        let base = blocks_of(&chain(500 + shard as u64, 8));
        let full = index
            .intern_worker_in(shard, &format!("full_{shard}"))
            .unwrap();
        let mut full_map = ChainBlockMap::default();
        index
            .apply_stored(full, &base, None, &mut full_map)
            .unwrap();
        for p in 0..partial_count {
            let w = index
                .intern_worker_in(shard, &format!("partial_{shard}_{p}"))
                .unwrap();
            let mut map = ChainBlockMap::default();
            index
                .apply_stored(w, &base[..2 + p], None, &mut map)
                .unwrap();
        }
    }

    let per_shard = index.shard_stats();
    let per_shard_max: Vec<usize> = per_shard.iter().map(|s| s.max_partials).collect();
    assert_eq!(per_shard_max, vec![1, 3, 2]);

    let total = index.stats();
    assert_eq!(total.max_partials, 3);
    assert_eq!(total.partial_entries, 6);
}
