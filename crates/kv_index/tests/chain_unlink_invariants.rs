//! Unlink, cascade, tombstone, splitting, append, and removal invariants of `ChainIndex`.

use std::collections::BTreeMap;

use kv_index::{ApplyError, ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock};

mod common;
use common::{blocks_of, content};

fn chain_contents(stream: u64, len: usize) -> Vec<ContentHash> {
    (0..len).map(|pos| content(stream, pos)).collect()
}

fn extended_contents(prefix: &[ContentHash], stream: u64, tail_len: usize) -> Vec<ContentHash> {
    let mut out = prefix.to_vec();
    for pos in 0..tail_len {
        out.push(content(stream, pos));
    }
    out
}

fn seq_hashes(blocks: &[StoredBlock]) -> Vec<SequenceHash> {
    blocks.iter().map(|block| block.seq_hash).collect()
}

fn scores_of(index: &ChainIndex, contents: &[ContentHash]) -> BTreeMap<u32, u32> {
    index
        .find_matches(contents, false)
        .scores
        .into_iter()
        .collect()
}

#[test]
fn clearing_an_in_place_extended_chain_releases_the_root_child_table() {
    let index = ChainIndex::with_max_workers(8);
    let empty_arena_bytes = index.stats().arena_bytes;
    let w = index.intern_worker("w").expect("worker id");
    let mut map = ChainBlockMap::default();
    let live_arena = || {
        let stats = index.stats();
        stats.arena_bytes - stats.arena_free_bytes
    };

    let head_a = content(1, 0);
    let probe_a = blocks_of(&[head_a]);
    index
        .apply_stored(w, &probe_a, None, &mut map)
        .expect("probe first head");
    let one_run_live = live_arena() - empty_arena_bytes;
    let mut head_b = None;
    for attempt in 0..10_000u64 {
        let candidate = content(2 + attempt, 0);
        if candidate == head_a {
            continue;
        }
        let probe_b = blocks_of(&[candidate]);
        index
            .apply_stored(w, &probe_b, None, &mut map)
            .expect("probe colliding head");
        let promoted = live_arena() - empty_arena_bytes > 2 * one_run_live;
        index.apply_removed(w, &[probe_b[0].seq_hash], &mut map);
        if promoted {
            head_b = Some(candidate);
            break;
        }
    }
    assert!(
        head_b.is_some(),
        "root sharding did not find a second head in the same shard within 10_000 attempts"
    );
    let head_b = head_b.expect("colliding head");
    index.apply_cleared(w, &mut map);

    // Two colliding heads promote their root shard to a table; four blocks take the smallest
    // hash-array class (8 slots), and appending four more fills each array completely in place.
    let contents_a = extended_contents(&[head_a], 10_001, 7);
    let contents_b = extended_contents(&[head_b], 10_002, 7);
    let blocks_a = blocks_of(&contents_a);
    let blocks_b = blocks_of(&contents_b);
    index
        .apply_stored(w, &blocks_a[..4], None, &mut map)
        .expect("initial 4-block store a");
    index
        .apply_stored(w, &blocks_b[..4], None, &mut map)
        .expect("initial 4-block store b");
    assert!(live_arena() - empty_arena_bytes > 2 * one_run_live);
    let before_append = index.stats().arena_bytes;
    index
        .apply_stored(w, &blocks_a[4..8], Some(blocks_a[3].seq_hash), &mut map)
        .expect("in-place 4-block append a");
    index
        .apply_stored(w, &blocks_b[4..8], Some(blocks_b[3].seq_hash), &mut map)
        .expect("in-place 4-block append b");
    assert_eq!(index.stats().arena_bytes, before_append);

    assert!(!index.is_empty());
    assert_eq!(scores_of(&index, &contents_a), BTreeMap::from([(w, 8)]));
    assert_eq!(scores_of(&index, &contents_b), BTreeMap::from([(w, 8)]));
    let live = index.stats();
    assert_eq!(live.runs_live, 2);
    assert_eq!(live.blocks_live, 16);

    index.apply_cleared(w, &mut map);
    let cleared = index.stats();
    assert!(index.is_empty());
    assert_eq!(cleared.runs_live, 0);
    assert_eq!(cleared.blocks_live, 0);
    assert_eq!(
        cleared.arena_bytes - cleared.arena_free_bytes,
        empty_arena_bytes
    );
    assert!(scores_of(&index, &contents_a).is_empty());
    assert!(scores_of(&index, &contents_b).is_empty());

    let steady_arena_bytes = cleared.arena_bytes;
    for cycle in 2..=9u64 {
        let next_a = extended_contents(&[head_a], 10_000 + cycle * 2, 7);
        let next_b = extended_contents(&[head_b], 10_001 + cycle * 2, 7);
        let next_blocks_a = blocks_of(&next_a);
        let next_blocks_b = blocks_of(&next_b);
        index
            .apply_stored(w, &next_blocks_a[..4], None, &mut map)
            .expect("cycle store a");
        index
            .apply_stored(w, &next_blocks_b[..4], None, &mut map)
            .expect("cycle store b");
        assert!(live_arena() - empty_arena_bytes > 2 * one_run_live);
        let before_append = index.stats().arena_bytes;
        index
            .apply_stored(
                w,
                &next_blocks_a[4..8],
                Some(next_blocks_a[3].seq_hash),
                &mut map,
            )
            .expect("cycle append a");
        index
            .apply_stored(
                w,
                &next_blocks_b[4..8],
                Some(next_blocks_b[3].seq_hash),
                &mut map,
            )
            .expect("cycle append b");
        assert_eq!(index.stats().arena_bytes, before_append);
        index.apply_cleared(w, &mut map);

        let stats = index.stats();
        assert!(index.is_empty());
        assert_eq!(stats.runs_live, 0);
        assert_eq!(stats.blocks_live, 0);
        assert_eq!(stats.arena_bytes, steady_arena_bytes);
        assert_eq!(
            stats.arena_bytes - stats.arena_free_bytes,
            empty_arena_bytes
        );
    }
}

#[test]
fn unlinking_one_child_keeps_a_non_empty_child_table_live_until_emptied() {
    let index = ChainIndex::with_max_workers(8);
    let empty_arena_bytes = index.stats().arena_bytes;
    let w_parent = index.intern_worker("parent").expect("parent worker");
    let w_a = index.intern_worker("a").expect("worker a");
    let w_b = index.intern_worker("b").expect("worker b");
    let (mut m_parent, mut m_a, mut m_b) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    let parent_contents = chain_contents(10, 4);
    let parent_blocks = blocks_of(&parent_contents);
    index
        .apply_stored(w_parent, &parent_blocks, None, &mut m_parent)
        .expect("parent store");

    let a_contents = extended_contents(&parent_contents[..2], 11, 8);
    let a_blocks = blocks_of(&a_contents);
    index
        .apply_stored(w_a, &a_blocks[..6], None, &mut m_a)
        .expect("first child 4-block tail");
    let before_append = index.stats().arena_bytes;
    index
        .apply_stored(w_a, &a_blocks[6..10], Some(a_blocks[5].seq_hash), &mut m_a)
        .expect("first child in-place append");
    assert_eq!(index.stats().arena_bytes, before_append);

    let b_contents = extended_contents(&parent_contents[..2], 12, 2);
    let b_blocks = blocks_of(&b_contents);
    index
        .apply_stored(w_b, &b_blocks, None, &mut m_b)
        .expect("sibling child store");

    assert_eq!(index.stats().child_entries, 2);
    assert_eq!(
        scores_of(&index, &a_contents),
        BTreeMap::from([(w_parent, 2), (w_a, 10), (w_b, 2)])
    );
    assert_eq!(
        scores_of(&index, &b_contents),
        BTreeMap::from([(w_parent, 2), (w_a, 2), (w_b, 4)])
    );

    index.apply_cleared(w_a, &mut m_a);
    let after_a = index.stats();
    assert!(!index.is_empty());
    assert_eq!(after_a.runs_live, 2);
    assert_eq!(after_a.child_entries, 1);
    assert_eq!(
        scores_of(&index, &b_contents),
        BTreeMap::from([(w_parent, 2), (w_b, 4)])
    );
    assert_eq!(
        scores_of(&index, &a_contents),
        BTreeMap::from([(w_parent, 2), (w_b, 2)])
    );

    index.apply_cleared(w_b, &mut m_b);
    let after_b = index.stats();
    assert!(!index.is_empty());
    assert_eq!(after_b.runs_live, 1);
    assert_eq!(after_b.blocks_live, 4);
    assert_eq!(after_b.child_entries, 0);
    assert_eq!(after_b.child_tombstones, 0);
    assert_eq!(
        scores_of(&index, &parent_contents),
        BTreeMap::from([(w_parent, 4)])
    );

    index.apply_cleared(w_parent, &mut m_parent);
    let final_stats = index.stats();
    assert!(index.is_empty());
    assert_eq!(final_stats.runs_live, 0);
    assert_eq!(final_stats.blocks_live, 0);
    assert_eq!(
        final_stats.arena_bytes - final_stats.arena_free_bytes,
        empty_arena_bytes + size_of::<u64>(),
        "word 0 plus the 1-word even-alignment pad before the parent's partial table"
    );
}

#[test]
fn removing_the_last_child_cascades_unlink_through_uncovered_ancestors() {
    let index = ChainIndex::with_max_workers(8);
    let empty_arena_bytes = index.stats().arena_bytes;
    let w = index.intern_worker("w").expect("worker id");
    let mut map = ChainBlockMap::default();

    let gp_contents = chain_contents(20, 4);
    let gp_blocks = blocks_of(&gp_contents);
    index
        .apply_stored(w, &gp_blocks, None, &mut map)
        .expect("grandparent store");

    let parent_contents = extended_contents(&gp_contents[..2], 21, 4);
    let parent_blocks = blocks_of(&parent_contents);
    index
        .apply_stored(
            w,
            &parent_blocks[2..],
            Some(gp_blocks[1].seq_hash),
            &mut map,
        )
        .expect("parent store");

    let child_contents = extended_contents(&parent_contents[..4], 22, 2);
    let child_blocks = blocks_of(&child_contents);
    index
        .apply_stored(
            w,
            &child_blocks[4..],
            Some(parent_blocks[3].seq_hash),
            &mut map,
        )
        .expect("child store");

    let before = index.stats();
    assert_eq!(before.runs_live, 3);
    assert_eq!(before.blocks_live, 10);
    assert_eq!(before.child_entries, 2);

    index.apply_removed(w, &seq_hashes(&gp_blocks), &mut map);
    index.apply_removed(w, &seq_hashes(&parent_blocks[2..]), &mut map);
    let uncovered = index.stats();
    assert!(!index.is_empty());
    assert_eq!(uncovered.runs_live, 3);
    assert_eq!(uncovered.blocks_live, 10);
    assert_eq!(uncovered.child_entries, 2);
    assert_eq!(index.worker_block_count(w), 2);

    index.apply_removed(w, &seq_hashes(&child_blocks[4..]), &mut map);
    let after = index.stats();
    assert!(index.is_empty());
    assert_eq!(after.runs_live, 0);
    assert_eq!(after.blocks_live, 0);
    assert_eq!(after.child_entries, 0);
    assert_eq!(after.runs_died, 3);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(
        after.arena_bytes - after.arena_free_bytes,
        empty_arena_bytes
    );
}

#[test]
fn cascading_unlink_stops_at_an_ancestor_with_a_live_sibling() {
    let index = ChainIndex::with_max_workers(8);
    let empty_arena_bytes = index.stats().arena_bytes;
    let w1 = index.intern_worker("w1").expect("worker 1");
    let w2 = index.intern_worker("w2").expect("worker 2");
    let (mut m1, mut m2) = (ChainBlockMap::default(), ChainBlockMap::default());

    let gp_contents = chain_contents(30, 4);
    let gp_blocks = blocks_of(&gp_contents);
    index
        .apply_stored(w1, &gp_blocks, None, &mut m1)
        .expect("grandparent store");

    let parent_contents = extended_contents(&gp_contents[..2], 31, 4);
    let parent_blocks = blocks_of(&parent_contents);
    index
        .apply_stored(
            w1,
            &parent_blocks[2..],
            Some(gp_blocks[1].seq_hash),
            &mut m1,
        )
        .expect("parent store");

    let child_contents = extended_contents(&parent_contents[..4], 32, 2);
    let child_blocks = blocks_of(&child_contents);
    index
        .apply_stored(
            w1,
            &child_blocks[4..],
            Some(parent_blocks[3].seq_hash),
            &mut m1,
        )
        .expect("child store");

    let sibling_contents = extended_contents(&gp_contents[..2], 33, 2);
    let sibling_blocks = blocks_of(&sibling_contents);
    index
        .apply_stored(w2, &sibling_blocks, None, &mut m2)
        .expect("sibling store");

    // Drop w2's coverage of the grandparent prefix first so gp has no holders left when w1's
    // cascade reaches it; only the live sibling child keeps gp alive.
    index.apply_removed(w2, &seq_hashes(&sibling_blocks[..2]), &mut m2);
    index.apply_removed(w1, &seq_hashes(&gp_blocks), &mut m1);
    index.apply_removed(w1, &seq_hashes(&parent_blocks[2..]), &mut m1);
    index.apply_removed(w1, &seq_hashes(&child_blocks[4..]), &mut m1);

    let mid = index.stats();
    assert!(!index.is_empty());
    assert_eq!(mid.runs_live, 2);
    assert_eq!(mid.blocks_live, 6);
    assert_eq!(mid.child_entries, 1);
    assert_eq!(mid.partial_entries, 0);
    assert_eq!(mid.runs_died, 2);
    assert!(scores_of(&index, &sibling_contents).is_empty());
    assert!(scores_of(&index, &child_contents).is_empty());
    assert_eq!(index.worker_block_count(w2), 2);

    index.apply_removed(w2, &seq_hashes(&sibling_blocks[2..]), &mut m2);

    let after = index.stats();
    assert!(index.is_empty());
    assert_eq!(after.runs_live, 0);
    assert_eq!(after.blocks_live, 0);
    assert_eq!(after.child_entries, 0);
    assert_eq!(after.runs_died, 4);
    assert_eq!(
        after.arena_bytes - after.arena_free_bytes,
        empty_arena_bytes
    );
}

#[test]
fn unlinking_past_half_of_a_child_table_compacts_tombstones() {
    let index = ChainIndex::with_max_workers(8);
    let empty_arena_bytes = index.stats().arena_bytes;
    let w1 = index.intern_worker("w1").expect("worker 1");
    let w2 = index.intern_worker("w2").expect("worker 2");
    let (mut m1, mut m2) = (ChainBlockMap::default(), ChainBlockMap::default());

    let parent_contents = chain_contents(40, 2);
    let parent_blocks = blocks_of(&parent_contents);
    index
        .apply_stored(w1, &parent_blocks, None, &mut m1)
        .expect("parent store");

    // Twelve diverging children fill a 16-slot child table to its 3/4 load bound.
    let children: Vec<(Vec<ContentHash>, Vec<StoredBlock>)> = (0..15u64)
        .map(|i| {
            let contents = extended_contents(&parent_contents[..1], 100 + i, 2);
            let blocks = blocks_of(&contents);
            (contents, blocks)
        })
        .collect();

    for (_, blocks) in &children[..12] {
        index
            .apply_stored(w1, &blocks[1..], Some(parent_blocks[0].seq_hash), &mut m1)
            .expect("child store");
    }
    index
        .apply_stored(w2, &children[9].1, None, &mut m2)
        .expect("shared child 9");
    index
        .apply_stored(w2, &children[11].1, None, &mut m2)
        .expect("shared child 11");

    let full = index.stats();
    assert_eq!(full.child_entries, 12);
    assert_eq!(full.child_tombstones, 0);

    for (_, blocks) in &children[..8] {
        index.apply_removed(w1, &seq_hashes(&blocks[1..]), &mut m1);
    }
    let half_16 = index.stats();
    assert_eq!(half_16.child_entries, 4);
    assert_eq!(half_16.child_tombstones, 8);

    index.apply_removed(w1, &seq_hashes(&children[8].1[1..]), &mut m1);

    let compacted_16 = index.stats();
    assert_eq!(compacted_16.child_entries, 3);
    assert_eq!(compacted_16.child_tombstones, 0);
    assert_eq!(
        scores_of(&index, &children[9].0),
        BTreeMap::from([(w1, 3), (w2, 3)])
    );
    assert_eq!(
        scores_of(&index, &children[10].0),
        BTreeMap::from([(w1, 3), (w2, 1)])
    );
    assert_eq!(
        scores_of(&index, &children[11].0),
        BTreeMap::from([(w1, 3), (w2, 3)])
    );
    assert_eq!(
        scores_of(&index, &parent_contents),
        BTreeMap::from([(w1, 2), (w2, 1)])
    );
    for (contents, _) in &children[..9] {
        assert_eq!(
            scores_of(&index, contents),
            BTreeMap::from([(w1, 1), (w2, 1)])
        );
    }

    // Adding three more children fills the compacted 8-slot table; unlinking five triggers a
    // second compaction down to one live child.
    for (_, blocks) in &children[12..15] {
        index
            .apply_stored(w1, &blocks[1..], Some(parent_blocks[0].seq_hash), &mut m1)
            .expect("post-compaction child store");
    }
    assert_eq!(index.stats().child_entries, 6);
    assert_eq!(index.stats().child_tombstones, 0);

    index.apply_removed(w2, &seq_hashes(&children[9].1[1..]), &mut m2);
    for idx in [9, 10, 12, 13] {
        index.apply_removed(w1, &seq_hashes(&children[idx].1[1..]), &mut m1);
    }
    let half_8 = index.stats();
    assert_eq!(half_8.child_entries, 2);
    assert_eq!(half_8.child_tombstones, 4);

    index.apply_removed(w1, &seq_hashes(&children[14].1[1..]), &mut m1);

    let compacted_8 = index.stats();
    assert_eq!(compacted_8.child_entries, 1);
    assert_eq!(compacted_8.child_tombstones, 0);
    assert_eq!(
        scores_of(&index, &children[11].0),
        BTreeMap::from([(w1, 3), (w2, 3)])
    );

    index.apply_cleared(w1, &mut m1);
    index.apply_cleared(w2, &mut m2);
    let final_stats = index.stats();
    assert!(index.is_empty());
    assert_eq!(final_stats.runs_live, 0);
    assert_eq!(final_stats.blocks_live, 0);
    assert_eq!(
        final_stats.arena_bytes - final_stats.arena_free_bytes,
        empty_arena_bytes
    );
}

struct ReincarnatedSuffix {
    index: ChainIndex,
    worker: u32,
    map: ChainBlockMap,
    stale_twin: SequenceHash,
    unrelated: Vec<StoredBlock>,
}

/// Splits a run, frees its suffix while a twin engine hash still points at the old offset in the
/// prefix, and stores an unrelated chain to reuse the freed suffix slot at a higher generation.
fn reincarnated_suffix_fixture() -> Result<ReincarnatedSuffix, Box<dyn std::error::Error>> {
    let index = ChainIndex::new();
    let worker = index.intern_worker("w")?;
    let mut map = ChainBlockMap::default();

    let original = blocks_of(&chain_contents(1, 4));
    index.apply_stored(worker, &original, None, &mut map)?;

    // Twin engine hashes share the tail's content so `map` retains an entry into the prefix even
    // after the original tail hashes are evicted and the suffix run is recycled.
    let twins = [
        StoredBlock {
            seq_hash: SequenceHash(original[2].seq_hash.0 ^ 1),
            content_hash: original[2].content_hash,
        },
        StoredBlock {
            seq_hash: SequenceHash(original[3].seq_hash.0 ^ 1),
            content_hash: original[3].content_hash,
        },
    ];
    index.apply_stored(worker, &twins, Some(original[1].seq_hash), &mut map)?;

    index.apply_removed(worker, &[original[1].seq_hash], &mut map);
    assert_eq!(index.stats().splits_by_hole, 1);
    assert_eq!(index.stats().runs_live, 2);

    index.apply_removed(
        worker,
        &[original[2].seq_hash, original[3].seq_hash],
        &mut map,
    );
    assert_eq!(index.stats().runs_live, 1);
    assert_eq!(index.stats().runs_free, 1);

    let unrelated = blocks_of(&chain_contents(2, 3));
    index.apply_stored(worker, &unrelated, None, &mut map)?;
    assert_eq!(index.stats().runs_free, 0);
    assert_eq!(index.stats().runs_live, 2);
    assert!(
        map.contains_key(twins[0].seq_hash),
        "stale twin hash must remain in `map` after suffix reincarnation"
    );

    Ok(ReincarnatedSuffix {
        index,
        worker,
        map,
        stale_twin: twins[0].seq_hash,
        unrelated,
    })
}

#[test]
fn stale_forwarded_store_is_rejected_after_suffix_reincarnation() {
    let ReincarnatedSuffix {
        index,
        worker,
        mut map,
        stale_twin,
        unrelated,
    } = reincarnated_suffix_fixture().unwrap();
    let child = blocks_of(&chain_contents(3, 1))[0];

    let result = index.apply_stored(worker, &[child], Some(stale_twin), &mut map);
    assert!(
        matches!(result, Err(ApplyError::ParentBlockNotFound)),
        "a stale forwarded parent must not resolve onto a reincarnated suffix run, got {result:?}"
    );

    let probe = [unrelated[0].content_hash, child.content_hash];
    assert_eq!(
        index.find_matches(&probe, false).scores.get(&worker),
        Some(&1),
        "rejected store must not attach its block onto the unrelated reincarnated run"
    );
    let unrelated_contents: Vec<_> = unrelated.iter().map(|b| b.content_hash).collect();
    assert_eq!(
        index
            .find_matches(&unrelated_contents, false)
            .scores
            .get(&worker),
        Some(&3)
    );
}

#[test]
fn stale_forwarded_removal_is_ignored_after_suffix_reincarnation() {
    let ReincarnatedSuffix {
        index,
        worker,
        mut map,
        stale_twin,
        unrelated,
    } = reincarnated_suffix_fixture().unwrap();

    index.apply_removed(worker, &[stale_twin], &mut map);

    let unrelated_contents: Vec<_> = unrelated.iter().map(|b| b.content_hash).collect();
    assert_eq!(
        index
            .find_matches(&unrelated_contents, false)
            .scores
            .get(&worker),
        Some(&3),
        "a stale forwarded removal must not evict blocks from a reincarnated suffix run"
    );
    assert_eq!(index.worker_block_count(worker), 4);
}

#[test]
fn medium_append_grows_run_without_hitting_chunk_cap() {
    let index = ChainIndex::new();
    let worker = index.intern_worker("w").unwrap();
    let mut map = ChainBlockMap::default();
    let blocks = blocks_of(&chain_contents(4, 1_900));

    index
        .apply_stored(worker, &blocks[..900], None, &mut map)
        .unwrap();
    index
        .apply_stored(worker, &blocks[900..], Some(blocks[899].seq_hash), &mut map)
        .unwrap();

    let query: Vec<_> = blocks.iter().map(|b| b.content_hash).collect();
    assert_eq!(
        index.find_matches(&query, false).scores.get(&worker),
        Some(&1_900)
    );
    assert_eq!(index.worker_block_count(worker), 1_900);
    assert_eq!(index.stats().runs_live, 1);
}

#[test]
fn split_at_exact_partial_cutoff_leaves_no_zombie_partials() {
    // One holder at the cutoff stands in the run's header, two in a table.
    for holders in [1, 2] {
        let index = ChainIndex::new();
        let w0 = index.intern_worker("w0").unwrap();
        let w1 = index.intern_worker("w1").unwrap();
        let w2 = index.intern_worker("w2").unwrap();
        let (mut map0, mut map1) = (ChainBlockMap::default(), ChainBlockMap::default());
        let mut map2 = ChainBlockMap::default();
        let blocks = blocks_of(&chain_contents(5, 8));

        index.apply_stored(w0, &blocks, None, &mut map0).unwrap();
        index
            .apply_stored(w1, &blocks[..4], None, &mut map1)
            .unwrap();
        if holders == 2 {
            index
                .apply_stored(w2, &blocks[..4], None, &mut map2)
                .unwrap();
        }
        assert_eq!(index.stats().partial_entries, holders);

        // Removing block 3 splits the run at offset 4, matching the holders' exact partial cutoff.
        index.apply_removed(w0, &[blocks[3].seq_hash], &mut map0);
        assert_eq!(index.stats().splits_by_hole, 1);
        let partials_after_split = index.stats().partial_entries;

        let query: Vec<_> = blocks.iter().map(|b| b.content_hash).collect();
        let scores = index.find_matches(&query, false).scores;
        assert_eq!(scores.get(&w0), Some(&3));
        assert_eq!(scores.get(&w1), Some(&4));
        assert_eq!(scores.get(&w2), (holders == 2).then_some(&4));

        let w0_rest: Vec<_> = blocks[..3]
            .iter()
            .chain(&blocks[4..])
            .map(|b| b.seq_hash)
            .collect();
        let w1_all: Vec<_> = blocks[..4].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w0, &w0_rest, &mut map0);
        index.apply_removed(w1, &w1_all, &mut map1);
        index.apply_removed(w2, &w1_all, &mut map2);

        let stats = index.stats();
        assert!(
            index.is_empty(),
            "removing every block after a cutoff-aligned split must leave the index empty (runs_live={}, partial_entries={})",
            stats.runs_live,
            stats.partial_entries
        );
        assert_eq!(stats.runs_live, 0);
        assert_eq!(stats.partial_entries, 0);
        assert_eq!(partials_after_split, 1);
        assert_eq!(index.entry_count(), 0);
    }
}

#[test]
fn ascending_prefix_staircase_splits_at_median_cutoff() {
    let index = ChainIndex::with_max_workers(128);
    let blocks = blocks_of(&chain_contents(6, 64));
    let workers: Vec<u32> = (0..64)
        .map(|i| index.intern_worker(&format!("w{i}")).unwrap())
        .collect();
    let mut maps: Vec<ChainBlockMap> = (0..64).map(|_| ChainBlockMap::default()).collect();

    index
        .apply_stored(workers[63], &blocks, None, &mut maps[63])
        .unwrap();
    for step in 0..63 {
        index
            .apply_stored(workers[step], &blocks[..=step], None, &mut maps[step])
            .unwrap();
        if step == 16 {
            let after_first_split = index.stats();
            assert_eq!(after_first_split.splits_by_prefix_holders, 1);
            assert_eq!(
                after_first_split.max_partials, 8,
                "first split at 17 partials must divide evenly 8/8 at the median cutoff"
            );
        }
    }

    let stats = index.stats();
    assert_eq!(
        (stats.splits_by_prefix_holders, stats.runs_live),
        (6, 7),
        "64-worker ascending staircase must produce exactly 6 median splits and 7 live runs"
    );

    let query: Vec<_> = blocks.iter().map(|b| b.content_hash).collect();
    let scores = index.find_matches(&query, false).scores;
    assert_eq!(scores.len(), 64);
    for (step, &worker) in workers.iter().enumerate() {
        assert_eq!(scores.get(&worker), Some(&((step + 1) as u32)));
    }
}

#[test]
fn contiguous_full_run_removal_coalesces_without_allocating_partials() {
    let index = ChainIndex::new();
    let worker = index.intern_worker("w").unwrap();
    let holder = index.intern_worker("p").unwrap();
    let mut map = ChainBlockMap::default();
    let mut holder_map = ChainBlockMap::default();
    let blocks = blocks_of(&chain_contents(7, 4));

    index.apply_stored(worker, &blocks, None, &mut map).unwrap();
    // Occupy the inline slot so an unmerged partial step would have to allocate a table.
    index
        .apply_stored(holder, &blocks[..2], None, &mut holder_map)
        .unwrap();
    let before = index.stats();
    assert_eq!(before.partial_entries, 1);

    let all: Vec<_> = blocks.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(worker, &all, &mut map);

    let mid = index.stats();
    assert_eq!(
        mid.arena_bytes, before.arena_bytes,
        "coalesced full-run removal must not allocate a partial table"
    );
    assert_eq!(mid.arena_free_bytes, before.arena_free_bytes);
    assert_eq!(mid.partial_entries, 1);

    index.apply_removed(holder, &all[..2], &mut holder_map);
    let stats = index.stats();
    assert!(index.is_empty());
    assert_eq!(stats.runs_live, 0);
    assert_eq!(stats.partial_entries, 0);
}
