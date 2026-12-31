use std::collections::BTreeMap;

use kv_index::{
    compute_content_hash, request_prefix_hashes, ChainBlockMap, ChainIndex, ContentHash,
    ShardedChainIndex, StoredBlock,
};

mod common;
use common::{blocks_of, content};

fn chain(stream: u64, shared: &[ContentHash], len: usize) -> Vec<StoredBlock> {
    let mut contents: Vec<ContentHash> = shared.to_vec();
    for position in contents.len()..len {
        contents.push(compute_content_hash(&[stream as u32, position as u32]));
    }
    contents
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

#[test]
fn splits_are_counted_by_cause() {
    let index = ShardedChainIndex::new(2, 8);
    let a = index.intern_worker_in(0, "a").unwrap();
    let b = index.intern_worker_in(0, "b").unwrap();
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain_a = chain(1, &[], 100);
    index.apply_stored(a, &chain_a, None, &mut ma).unwrap();
    let before = index.stats();
    assert_eq!(
        (
            before.splits_by_branch,
            before.splits_by_hole,
            before.splits_by_mid_run_store
        ),
        (0, 0, 0)
    );

    let shared: Vec<ContentHash> = chain_a[..50]
        .iter()
        .map(|block| block.content_hash)
        .collect();
    let chain_b = chain(2, &shared, 100);
    index.apply_stored(b, &chain_b, None, &mut mb).unwrap();
    let stats = index.stats();
    assert_eq!(
        stats.splits_by_branch, 0,
        "a divergence inside a run splits nothing"
    );
    assert_eq!(stats.splits_by_hole, 0);
    assert_eq!(stats.runs_live, 2);

    let hole: Vec<_> = chain_a[20..30].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(a, &hole, &mut ma);
    let stats = index.stats();
    assert_eq!(stats.splits_by_hole, 1, "a removal that leaves a hole");
    assert_eq!(stats.splits_by_branch, 0);

    let died_before = index.stats().runs_died;
    let tail: Vec<_> = chain_b[50..].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(b, &tail, &mut mb);
    assert!(
        index.stats().runs_died > died_before,
        "b's private tail run died with its only holder"
    );
}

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

fn scores_of(index: &ChainIndex, contents: &[ContentHash]) -> BTreeMap<u32, u32> {
    index
        .find_matches(contents, false)
        .scores
        .into_iter()
        .collect()
}

fn leave_prefix_holder_with_twin_tail(
    index: &ChainIndex,
    worker: u32,
    map: &mut ChainBlockMap,
    base_blocks: &[StoredBlock],
    cutoff: usize,
    twin_stream: u64,
) -> Vec<StoredBlock> {
    // Re-storing the same content hashes with distinct engine sequence hashes keeps a map entry
    // past `cutoff` after the worker drops `cutoff..` and becomes a prefix holder at `cutoff`.
    let mut twin_contents = Vec::with_capacity(base_blocks.len() - cutoff + 1);
    twin_contents.push(content(twin_stream, 0));
    twin_contents.extend(base_blocks[cutoff..].iter().map(|block| block.content_hash));
    let twin_blocks = blocks_of(&twin_contents)[1..].to_vec();
    let stored = index.apply_stored(
        worker,
        &twin_blocks,
        Some(base_blocks[cutoff - 1].seq_hash),
        map,
    );
    assert!(stored.is_ok(), "worker twin tail store failed: {stored:?}");
    let original_tail: Vec<_> = base_blocks[cutoff..]
        .iter()
        .map(|block| block.seq_hash)
        .collect();
    index.apply_removed(worker, &original_tail, map);
    twin_blocks
}

#[test]
fn mid_run_diverging_store_past_held_prefix_splits_a_run_with_children() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let base_contents = chain_contents(20, 8);
    let base_blocks = blocks_of(&base_contents);
    let ext_contents = extended_contents(&base_contents, 21, 1);
    let ext_blocks = blocks_of(&ext_contents);
    let div_contents = extended_contents(&base_contents[..6], 22, 1);
    let div_blocks = blocks_of(&div_contents);

    // Sharing the base run across both workers prevents w0's extension from appending in place,
    // attaching a child table before the mid-run diverging store.
    index
        .apply_stored(w0, &base_blocks, None, &mut m0)
        .expect("w0 base store");
    index
        .apply_stored(w1, &base_blocks, None, &mut m1)
        .expect("w1 base store");
    index
        .apply_stored(w0, &ext_blocks[8..], Some(base_blocks[7].seq_hash), &mut m0)
        .expect("w0 child extension");

    let with_child = index.stats();
    assert_eq!(with_child.runs_live, 2);
    assert_eq!(with_child.child_entries, 1);
    assert_eq!(with_child.splits_by_mid_run_store, 0);

    let twin_blocks = leave_prefix_holder_with_twin_tail(&index, w1, &mut m1, &base_blocks, 4, 23);

    let before_split = index.stats();
    assert_eq!(before_split.runs_live, 2);
    assert_eq!(before_split.partial_entries, 1);
    assert_eq!(before_split.splits_by_mid_run_store, 0);

    index
        .apply_stored(
            w1,
            &div_blocks[6..7],
            Some(twin_blocks[1].seq_hash),
            &mut m1,
        )
        .expect("w1 mid-run diverging store");

    let after = index.stats();
    assert_eq!(after.splits_by_mid_run_store, 1);
    assert_eq!(after.splits_by_hole, 0);
    assert_eq!(after.splits_by_branch, 0);
    assert_eq!(after.runs_live, 4);
    assert_eq!(after.blocks_live, 10);
    assert_eq!(after.partial_entries, 1);
    assert_eq!(index.worker_block_count(w0), 9);
    assert_eq!(index.worker_block_count(w1), 5);
    assert_eq!(
        scores_of(&index, &ext_contents),
        BTreeMap::from([(w0, 9), (w1, 4)])
    );
    assert_eq!(
        scores_of(&index, &div_contents),
        BTreeMap::from([(w0, 6), (w1, 4)])
    );
}

#[test]
fn mid_run_matching_store_past_held_prefix_splits_and_restores_full_score() {
    let index = ChainIndex::new();
    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let base_contents = chain_contents(30, 8);
    let base_blocks = blocks_of(&base_contents);
    index
        .apply_stored(w0, &base_blocks, None, &mut m0)
        .expect("w0 base store");
    index
        .apply_stored(w1, &base_blocks, None, &mut m1)
        .expect("w1 base store");

    let twin_blocks = leave_prefix_holder_with_twin_tail(&index, w1, &mut m1, &base_blocks, 4, 31);
    assert_eq!(index.stats().splits_by_mid_run_store, 0);

    index
        .apply_stored(
            w1,
            &base_blocks[6..8],
            Some(twin_blocks[1].seq_hash),
            &mut m1,
        )
        .expect("w1 mid-run matching store");

    let after_split = index.stats();
    assert_eq!(after_split.splits_by_mid_run_store, 1);
    assert_eq!(after_split.runs_live, 2);
    assert_eq!(after_split.blocks_live, 8);
    assert_eq!(after_split.partial_entries, 1);
    assert_eq!(index.worker_block_count(w1), 6);
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 4)])
    );

    index
        .apply_stored(
            w1,
            &base_blocks[4..6],
            Some(base_blocks[3].seq_hash),
            &mut m1,
        )
        .expect("w1 heals prefix gap");

    let healed = index.stats();
    assert_eq!(healed.splits_by_mid_run_store, 1);
    assert_eq!(healed.partial_entries, 0);
    assert_eq!(index.worker_block_count(w1), 8);
    assert_eq!(
        scores_of(&index, &base_contents),
        BTreeMap::from([(w0, 8), (w1, 8)])
    );
}
