use std::collections::BTreeMap;

use kv_index::{
    compute_content_hash, request_prefix_hashes, ChainBlockMap, ChainIndex, ContentHash,
    SequenceHash, ShardedChainIndex, StoredBlock,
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

const ARENA_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const HALF_CHUNK_BLOCKS: usize = 1 << 18;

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

fn synthetic_run(base_id: u64, len: usize) -> Vec<StoredBlock> {
    (0..len)
        .map(|offset| {
            let id = base_id + offset as u64;
            StoredBlock {
                seq_hash: SequenceHash(id),
                content_hash: ContentHash(id),
            }
        })
        .collect()
}

#[test]
fn arena_chunk_bytes_starts_at_zero_and_steps_by_whole_chunks() {
    let index = ChainIndex::new();
    assert_eq!(index.stats().arena_chunk_bytes, 0);

    let worker = index.intern_worker("w0").expect("worker id");
    let mut map = ChainBlockMap::default();
    let single = blocks_of(&chain_contents(1, 1));
    index
        .apply_stored(worker, &single, None, &mut map)
        .expect("single block store");
    assert_eq!(index.stats().arena_chunk_bytes, ARENA_CHUNK_BYTES);

    index.apply_cleared(worker, &mut map);
    assert!(index.is_empty());
    assert_eq!(index.stats().arena_chunk_bytes, ARENA_CHUNK_BYTES);

    // Two runs of 2^18 blocks need at least 8 MiB combined for content and sequence hashes,
    // crossing into a second retained chunk while the first run still fits in chunk 0.
    let first_large = synthetic_run(1_000_000, HALF_CHUNK_BLOCKS);
    index
        .apply_stored(worker, &first_large, None, &mut map)
        .expect("first large run");
    assert_eq!(index.stats().arena_chunk_bytes, ARENA_CHUNK_BYTES);

    let second_large = synthetic_run(2_000_000, HALF_CHUNK_BLOCKS);
    index
        .apply_stored(worker, &second_large, None, &mut map)
        .expect("second large run");
    assert_eq!(index.stats().arena_chunk_bytes, 2 * ARENA_CHUNK_BYTES);

    index.apply_cleared(worker, &mut map);
    assert!(index.is_empty());
    assert_eq!(index.stats().arena_chunk_bytes, 2 * ARENA_CHUNK_BYTES);
}

#[test]
fn partial_entries_tracks_strict_prefix_holders_across_extension_and_removal() {
    let index = ChainIndex::new();
    let empty = index.stats();
    assert_eq!(empty.partial_entries, 0);
    assert_eq!(empty.max_partials, 0);

    let w0 = index.intern_worker("w0").expect("worker 0");
    let w1 = index.intern_worker("w1").expect("worker 1");
    let w2 = index.intern_worker("w2").expect("worker 2");
    let (mut m0, mut m1, mut m2) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    let run_a_contents = chain_contents(10, 4);
    let run_a = blocks_of(&run_a_contents);
    index
        .apply_stored(w0, &run_a, None, &mut m0)
        .expect("full run store");
    assert_eq!(index.stats().partial_entries, 0);
    assert_eq!(index.stats().max_partials, 0);

    index
        .apply_stored(w1, &run_a[..2], None, &mut m1)
        .expect("strict prefix store");
    let one_partial = index.stats();
    assert_eq!(one_partial.partial_entries, 1);
    assert_eq!(one_partial.max_partials, 1);
    assert_eq!(
        scores_of(&index, &run_a_contents),
        BTreeMap::from([(w0, 4), (w1, 2)])
    );

    index
        .apply_stored(w1, &run_a[2..], Some(run_a[1].seq_hash), &mut m1)
        .expect("prefix extended to full run");
    let after_extend = index.stats();
    assert_eq!(after_extend.partial_entries, 0);
    assert_eq!(after_extend.max_partials, 0);
    assert_eq!(
        scores_of(&index, &run_a_contents),
        BTreeMap::from([(w0, 4), (w1, 4)])
    );

    index
        .apply_stored(w2, &run_a[..2], None, &mut m2)
        .expect("second worker partial store");
    assert_eq!(index.stats().partial_entries, 1);
    assert_eq!(index.stats().max_partials, 1);

    index.apply_removed(w2, &seq_hashes(&run_a[..2]), &mut m2);
    let after_remove = index.stats();
    assert_eq!(after_remove.partial_entries, 0);
    assert_eq!(after_remove.max_partials, 0);
    assert_eq!(
        scores_of(&index, &run_a_contents),
        BTreeMap::from([(w0, 4), (w1, 4)])
    );

    let run_b_contents = chain_contents(11, 4);
    let run_b = blocks_of(&run_b_contents);
    index
        .apply_stored(w0, &run_b, None, &mut m0)
        .expect("second full run store");
    index
        .apply_stored(w2, &run_a[..2], None, &mut m2)
        .expect("partial on first run");
    index
        .apply_stored(w2, &run_b[..2], None, &mut m2)
        .expect("partial on second run");
    let across_runs = index.stats();
    assert_eq!(across_runs.partial_entries, 2);
    assert_eq!(across_runs.max_partials, 1);

    index.apply_cleared(w2, &mut m2);
    let after_clear = index.stats();
    assert_eq!(after_clear.partial_entries, 0);
    assert_eq!(after_clear.max_partials, 0);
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

    // Re-storing the same content hashes with distinct engine sequence hashes keeps a map entry at
    // offset 5 after w1 drops offsets 4..8 and becomes a prefix holder at cutoff 4.
    let mut twin_contents = vec![content(23, 0)];
    twin_contents.extend_from_slice(&base_contents[4..8]);
    let twin_blocks = blocks_of(&twin_contents)[1..].to_vec();
    index
        .apply_stored(w1, &twin_blocks, Some(base_blocks[3].seq_hash), &mut m1)
        .expect("w1 twin tail store");
    index.apply_removed(w1, &seq_hashes(&base_blocks[4..8]), &mut m1);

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

    let mut twin_contents = vec![content(31, 0)];
    twin_contents.extend_from_slice(&base_contents[4..8]);
    let twin_blocks = blocks_of(&twin_contents)[1..].to_vec();
    index
        .apply_stored(w1, &twin_blocks, Some(base_blocks[3].seq_hash), &mut m1)
        .expect("w1 twin tail store");
    index.apply_removed(w1, &seq_hashes(&base_blocks[4..8]), &mut m1);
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
