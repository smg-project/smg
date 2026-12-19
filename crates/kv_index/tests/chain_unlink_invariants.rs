//! Unlink, cascade, and tombstone-compaction invariants of `ChainIndex`.

use std::collections::BTreeMap;

use kv_index::{ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock};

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

    // Four blocks take the smallest hash-array class (8 slots) right before the root child table;
    // appending four more blocks fills that array completely in place.
    let contents = chain_contents(1, 8);
    let blocks = blocks_of(&contents);
    index
        .apply_stored(w, &blocks[..4], None, &mut map)
        .expect("initial 4-block store");
    let before_append = index.stats().arena_bytes;
    index
        .apply_stored(w, &blocks[4..8], Some(blocks[3].seq_hash), &mut map)
        .expect("in-place 4-block append");
    assert_eq!(index.stats().arena_bytes, before_append);

    assert!(!index.is_empty());
    assert_eq!(scores_of(&index, &contents), BTreeMap::from([(w, 8)]));
    let live = index.stats();
    assert_eq!(live.runs_live, 1);
    assert_eq!(live.blocks_live, 8);

    index.apply_cleared(w, &mut map);
    let cleared = index.stats();
    assert!(index.is_empty());
    assert_eq!(cleared.runs_live, 0);
    assert_eq!(cleared.blocks_live, 0);
    assert_eq!(
        cleared.arena_bytes - cleared.arena_free_bytes,
        empty_arena_bytes
    );
    assert!(scores_of(&index, &contents).is_empty());

    let steady_arena_bytes = cleared.arena_bytes;
    for cycle in 2..=9u64 {
        let next_contents = chain_contents(cycle, 8);
        let next_blocks = blocks_of(&next_contents);
        index
            .apply_stored(w, &next_blocks[..4], None, &mut map)
            .expect("cycle store");
        let before_append = index.stats().arena_bytes;
        index
            .apply_stored(
                w,
                &next_blocks[4..8],
                Some(next_blocks[3].seq_hash),
                &mut map,
            )
            .expect("cycle append");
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
        empty_arena_bytes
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
