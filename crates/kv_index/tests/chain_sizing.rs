//! Slab, arena, and [`ChainBlockMap`] sizing invariants of [`ChainIndex`]: single-word coverage
//! chunks for up to 64 workers, forwarding-table slot reuse across splits, power-of-two and
//! double-headroom growth of partial-holder tables, exact 3/4-load batch capacity, hash-pair size
//! classes, in-place append bounds, fit-span recycling, exact `arena_free_bytes` and
//! `arena_chunk_bytes` accounting, `partial_entries` tracking, and suffix partial-table sizing.

use std::collections::BTreeMap;

use kv_index::{
    compute_content_hash, request_prefix_hashes, ApplyError, ChainBlockMap, ChainIndex,
    ContentHash, SequenceHash, StoredBlock,
};

const RUN_CHUNK: usize = 1024;
const PARTIAL_HEADER_WORDS: usize = 2;
const ARRAY_HEADER_WORDS: usize = 1;
const TABLE_HEADER_WORDS: usize = 2;
const WORD_BYTES: usize = size_of::<u64>();
const ARENA_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const HALF_CHUNK_BLOCKS: usize = 1 << 18;

fn chain_blocks(stream: u32, len: usize) -> Vec<StoredBlock> {
    let contents: Vec<ContentHash> = (0..len)
        .map(|position| compute_content_hash(&[stream, position as u32]))
        .collect();
    contents
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

fn store_singletons(
    index: &ChainIndex,
    worker: u32,
    map: &mut ChainBlockMap,
    next_id: &mut u64,
    count: usize,
) -> Result<(), ApplyError> {
    for _ in 0..count {
        let id = *next_id;
        *next_id += 1;
        let block = StoredBlock {
            seq_hash: SequenceHash(id),
            content_hash: ContentHash(id),
        };
        index.apply_stored(worker, &[block], None, map)?;
    }
    Ok(())
}

#[test]
fn slab_chunks_stay_single_word_up_to_64_workers_and_expand_at_65() {
    let index = ChainIndex::with_max_workers(1024);
    let initial_runs = index.stats().runs_allocated;
    let chunk0 = index.stats().slab_bytes;

    let w0 = index.intern_worker("w0").unwrap();
    let _w1 = index.intern_worker("w1").unwrap();
    let mut map = ChainBlockMap::default();
    let mut next_id = 1u64;

    store_singletons(
        &index,
        w0,
        &mut map,
        &mut next_id,
        RUN_CHUNK - initial_runs + 1,
    )
    .unwrap();
    assert_eq!(index.stats().runs_allocated, RUN_CHUNK + 1);
    assert_eq!(
        index.stats().slab_bytes,
        2 * chunk0,
        "two workers must keep chunk 1 at one coverage word per run"
    );

    for i in 2..64 {
        index.intern_worker(&format!("w{i}")).unwrap();
    }
    store_singletons(&index, w0, &mut map, &mut next_id, RUN_CHUNK).unwrap();
    assert_eq!(index.stats().runs_allocated, 2 * RUN_CHUNK + 1);
    assert_eq!(
        index.stats().slab_bytes,
        3 * chunk0,
        "64 workers must keep new chunks at one coverage word per run"
    );

    let w64 = index.intern_worker("w64").unwrap();
    assert_eq!(w64, 64);
    let before_expansion = index.stats().slab_bytes;
    store_singletons(&index, w0, &mut map, &mut next_id, RUN_CHUNK).unwrap();
    assert_eq!(index.stats().runs_allocated, 3 * RUN_CHUNK + 1);

    let expanded_chunk = index.stats().slab_bytes - before_expansion;
    let min_expanded = chunk0 + RUN_CHUNK * WORD_BYTES;
    let max_expanded = chunk0 + 15 * RUN_CHUNK * WORD_BYTES;
    assert!(
        (min_expanded..=max_expanded).contains(&expanded_chunk),
        "65th worker must expand new chunk coverage beyond one word per run (got {expanded_chunk} bytes, chunk0 {chunk0} bytes)"
    );
    assert!(
        (expanded_chunk - chunk0).is_multiple_of(RUN_CHUNK * WORD_BYTES),
        "expanded chunk coverage delta must be whole words per run"
    );

    let mut map64 = ChainBlockMap::default();
    let probe = StoredBlock {
        seq_hash: SequenceHash(next_id),
        content_hash: ContentHash(next_id),
    };
    index.apply_stored(w64, &[probe], None, &mut map64).unwrap();
    assert_eq!(
        index
            .find_matches(&[probe.content_hash], false)
            .scores
            .get(&w64),
        Some(&1)
    );
}

#[test]
fn consecutive_splits_reuse_free_slot_in_forwarding_table() {
    let index = ChainIndex::new();
    let w1 = index.intern_worker("w1").unwrap();
    let w2 = index.intern_worker("w2").unwrap();
    let (mut map1, mut map2) = (ChainBlockMap::default(), ChainBlockMap::default());
    let blocks = chain_blocks(1, 12);

    index.apply_stored(w1, &blocks, None, &mut map1).unwrap();
    index.apply_stored(w2, &blocks, None, &mut map2).unwrap();

    index.apply_removed(w1, &[blocks[9].seq_hash], &mut map1);
    assert_eq!(index.stats().splits_by_hole, 1);

    index.apply_cleared(w1, &mut map1);
    let tail: Vec<_> = blocks[10..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w2, &tail, &mut map2);
    assert_eq!(index.stats().runs_live, 1);

    let before = index.stats().arena_bytes;
    index.apply_removed(w2, &[blocks[5].seq_hash], &mut map2);
    assert_eq!(index.stats().splits_by_hole, 2);
    assert_eq!(
        index.stats().arena_bytes,
        before,
        "second split must reuse the free slot in the existing forwarding table"
    );

    let prefix: Vec<_> = blocks[..5].iter().map(|b| b.content_hash).collect();
    assert_eq!(index.find_matches(&prefix, false).scores.get(&w2), Some(&5));
    let second_tail: Vec<_> = blocks[6..10].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w2, &second_tail, &mut map2);
    assert_eq!(index.worker_block_count(w2), 5);
    assert_eq!(index.stats().runs_live, 1);
}

#[test]
fn partial_table_growth_at_power_of_two_needed_doubles_once() {
    let index = ChainIndex::new();
    let blocks = chain_blocks(2, 10);
    let prefix = &blocks[..4];

    let w0 = index.intern_worker("w0").unwrap();
    let mut map0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut map0).unwrap();

    let mut next_worker = 1usize;
    let mut live_partials: Vec<(u32, ChainBlockMap)> = Vec::new();

    let first = index.intern_worker("w1").unwrap();
    next_worker += 1;
    let mut first_map = ChainBlockMap::default();
    index
        .apply_stored(first, prefix, None, &mut first_map)
        .unwrap();
    live_partials.push((first, first_map));

    for (current_slots, next_slots) in [(2usize, 4usize), (4, 8), (8, 16)] {
        for _ in 0..current_slots / 2 {
            let id = index.intern_worker(&format!("w{next_worker}")).unwrap();
            next_worker += 1;
            let mut map = ChainBlockMap::default();
            index.apply_stored(id, prefix, None, &mut map).unwrap();
            live_partials.push((id, map));
        }

        // Tombstone one slot so the table is full with `current_slots - 1` live entries; the next
        // insertion triggers growth with an exact power-of-two `needed = current_slots`.
        let (evicted, mut evicted_map) = live_partials.pop().unwrap();
        index.apply_cleared(evicted, &mut evicted_map);

        let before = index.stats().arena_bytes;
        let id = index.intern_worker(&format!("w{next_worker}")).unwrap();
        next_worker += 1;
        let mut map = ChainBlockMap::default();
        index.apply_stored(id, prefix, None, &mut map).unwrap();
        live_partials.push((id, map));

        let expected_bytes = (PARTIAL_HEADER_WORDS + next_slots) * WORD_BYTES;
        assert_eq!(
            index.stats().arena_bytes - before,
            expected_bytes,
            "growing a partial table for needed={current_slots} must allocate {next_slots} slots ({expected_bytes} bytes)"
        );
    }

    let stats = index.stats();
    assert_eq!(stats.partial_entries, 8);
    assert_eq!(stats.splits_by_prefix_holders, 0);

    let query: Vec<_> = blocks.iter().map(|b| b.content_hash).collect();
    let scores = index.find_matches(&query, false).scores;
    assert_eq!(scores.len(), 9);
    assert_eq!(scores.get(&w0), Some(&10));
    for &(worker, _) in &live_partials {
        assert_eq!(scores.get(&worker), Some(&4));
    }
}

#[test]
fn chain_block_map_keeps_exact_three_quarter_load_capacity_on_batch_store() {
    let index = ChainIndex::new();
    let w1 = index.intern_worker("w1").expect("worker 1");
    let w2 = index.intern_worker("w2").expect("worker 2");

    let mut map1 = ChainBlockMap::new();
    assert_eq!(map1.len(), 0);
    assert_eq!(map1.capacity(), 0);

    let blocks12 = chain_blocks(1, 12);
    index
        .apply_stored(w1, &blocks12, None, &mut map1)
        .expect("12-block batch store");
    assert_eq!(map1.len(), 12);
    assert_eq!(
        map1.capacity(),
        16,
        "12 blocks fit at exact 3/4 load in 16 slots without doubling"
    );

    // Fresh root chain (`None` parent) skips parent re-insertion so `insert_run` reserves directly.
    let extra1 = chain_blocks(2, 1);
    index
        .apply_stored(w1, &extra1, None, &mut map1)
        .expect("13th block store");
    assert_eq!(map1.len(), 13);
    assert_eq!(
        map1.capacity(),
        32,
        "13th block exceeds 3/4 of 16 slots and grows capacity to 32"
    );
    assert_eq!(index.worker_block_count(w1), 13);

    let more12 = chain_blocks(3, 12);
    index
        .apply_stored(w1, &more12, None, &mut map1)
        .expect("12-block batch store on populated map");
    assert_eq!(map1.len(), 25);
    assert_eq!(
        map1.capacity(),
        64,
        "25th block in a populated batch exceeds 3/4 of 32 slots and grows capacity to 64"
    );
    assert_eq!(index.worker_block_count(w1), 25);

    let mut map2 = ChainBlockMap::new();
    let blocks24 = chain_blocks(4, 24);
    index
        .apply_stored(w2, &blocks24, None, &mut map2)
        .expect("24-block batch store");
    assert_eq!(map2.len(), 24);
    assert_eq!(
        map2.capacity(),
        32,
        "24 blocks fit at exact 3/4 load in 32 slots without doubling"
    );

    let extra2 = chain_blocks(5, 1);
    index
        .apply_stored(w2, &extra2, None, &mut map2)
        .expect("25th block store");
    assert_eq!(map2.len(), 25);
    assert_eq!(
        map2.capacity(),
        64,
        "25th block exceeds 3/4 of 32 slots and grows capacity to 64"
    );
    assert_eq!(index.worker_block_count(w2), 25);
}

const fn hash_pair_bytes(capacity_words: usize) -> usize {
    (ARRAY_HEADER_WORDS + 2 * capacity_words) * WORD_BYTES
}

const fn table_bytes(slots: usize) -> usize {
    (TABLE_HEADER_WORDS + 2 * slots) * WORD_BYTES
}

const fn partial_table_bytes(slots: usize) -> usize {
    (PARTIAL_HEADER_WORDS + slots) * WORD_BYTES
}

fn query_hashes(blocks: &[StoredBlock]) -> Vec<ContentHash> {
    blocks.iter().map(|block| block.content_hash).collect()
}

#[test]
fn fine_class_28_word_hash_arrays_recycle_and_bound_in_place_appends() {
    let index = ChainIndex::with_max_workers(8);
    let empty = index.stats().arena_bytes;
    let w = index.intern_worker("w0").unwrap();
    let mut map = ChainBlockMap::default();

    // 25 blocks take one shared-header pair of fine class 5 (28 words per side, 57 words total).
    let first = chain_blocks(1, 25);
    index.apply_stored(w, &first, None, &mut map).unwrap();
    let at_25 = index.stats().arena_bytes;
    assert_eq!(at_25 - empty, table_bytes(2) + hash_pair_bytes(28));

    index.apply_cleared(w, &mut map);
    assert!(index.is_empty());
    assert_eq!(index.stats().arena_free_bytes, at_25 - empty);

    let second = chain_blocks(2, 29);
    index
        .apply_stored(w, &second[..25], None, &mut map)
        .unwrap();
    assert_eq!(index.stats().arena_bytes, at_25);
    assert_eq!(index.stats().arena_free_bytes, 0);

    index
        .apply_stored(w, &second[25..28], Some(second[24].seq_hash), &mut map)
        .unwrap();
    assert_eq!(index.stats().arena_bytes, at_25);

    index
        .apply_stored(w, &second[28..29], Some(second[27].seq_hash), &mut map)
        .unwrap();
    assert_eq!(index.stats().arena_bytes, at_25 + hash_pair_bytes(32));
    assert_eq!(index.stats().arena_free_bytes, hash_pair_bytes(28));
    assert_eq!(
        index
            .find_matches(&query_hashes(&second), false)
            .scores
            .get(&w),
        Some(&29)
    );
}

#[test]
fn freeing_grown_partial_table_reports_exact_arena_free_bytes() {
    let index = ChainIndex::with_max_workers(16);
    let empty = index.stats().arena_bytes;
    let blocks = chain_blocks(10, 4);

    let w0 = index.intern_worker("w0").unwrap();
    let mut map0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut map0).unwrap();

    let mut partials: Vec<(u32, ChainBlockMap)> = Vec::new();
    for i in 1..=5 {
        let w = index.intern_worker(&format!("w{i}")).unwrap();
        let mut map = ChainBlockMap::default();
        index.apply_stored(w, &blocks[..2], None, &mut map).unwrap();
        partials.push((w, map));
    }

    let before_drop = index.stats();
    assert_eq!(before_drop.partial_entries, 5);
    assert_eq!(before_drop.arena_free_bytes, partial_table_bytes(2));

    for (w, mut map) in partials {
        index.apply_cleared(w, &mut map);
    }
    let after_drop = index.stats();
    assert_eq!(after_drop.partial_entries, 0);
    assert_eq!(
        after_drop.arena_free_bytes,
        partial_table_bytes(2) + partial_table_bytes(8)
    );

    index.apply_cleared(w0, &mut map0);
    let cleared = index.stats();
    assert!(index.is_empty());
    assert!(cleared.arena_free_bytes <= cleared.arena_bytes);
    assert_eq!(cleared.arena_bytes - cleared.arena_free_bytes, empty);
}

#[test]
fn hash_array_recycling_reuses_freed_arrays_at_fit_span_limit() {
    for (stream_base, large_len, small_len) in [(20u32, 25usize, 8usize), (25, 26, 12)] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w0").unwrap();
        let mut map = ChainBlockMap::default();

        let large = chain_blocks(stream_base, large_len);
        index.apply_stored(w, &large, None, &mut map).unwrap();
        index.apply_cleared(w, &mut map);
        let before = index.stats().arena_bytes;

        let small = chain_blocks(stream_base + 1, small_len);
        index.apply_stored(w, &small, None, &mut map).unwrap();
        assert_eq!(index.stats().arena_bytes, before);
        assert_eq!(index.stats().arena_free_bytes, 0);
        assert_eq!(
            index
                .find_matches(&query_hashes(&small), false)
                .scores
                .get(&w),
            Some(&(small_len as u32))
        );
    }
}

#[test]
fn hash_array_recycling_preserves_freed_arrays_past_fit_span() {
    for (stream_base, large_len, large_cap, small_len, small_cap) in [
        (30u32, 35usize, 40usize, 12usize, 16usize),
        (35, 100, 112, 2, 8),
    ] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w0").unwrap();
        let mut map = ChainBlockMap::default();

        let large = chain_blocks(stream_base, large_len);
        index.apply_stored(w, &large, None, &mut map).unwrap();
        index.apply_cleared(w, &mut map);
        let before = index.stats().arena_bytes;

        let small = chain_blocks(stream_base + 1, small_len);
        index.apply_stored(w, &small, None, &mut map).unwrap();
        let after_small = index.stats().arena_bytes;
        assert_eq!(after_small, before + hash_pair_bytes(small_cap));
        assert_eq!(index.stats().arena_free_bytes, hash_pair_bytes(large_cap));

        index.apply_cleared(w, &mut map);
        let large_again = chain_blocks(stream_base + 2, large_len);
        index.apply_stored(w, &large_again, None, &mut map).unwrap();
        assert_eq!(index.stats().arena_bytes, after_small);
        assert_eq!(index.stats().arena_free_bytes, hash_pair_bytes(small_cap));
        assert_eq!(
            index
                .find_matches(&query_hashes(&large_again), false)
                .scores
                .get(&w),
            Some(&(large_len as u32))
        );
    }
}

#[test]
fn class_zero_runs_preserve_freed_larger_hash_arrays() {
    for (stream_base, large_len, large_cap, small_len) in
        [(33u32, 10usize, 12usize, 1usize), (34, 21, 24, 6)]
    {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w0").unwrap();
        let mut map = ChainBlockMap::default();

        let large = chain_blocks(stream_base, large_len);
        index.apply_stored(w, &large, None, &mut map).unwrap();
        index.apply_cleared(w, &mut map);
        let before = index.stats().arena_bytes;

        let small = chain_blocks(stream_base + 1, small_len);
        index.apply_stored(w, &small, None, &mut map).unwrap();
        let after_small = index.stats().arena_bytes;
        assert_eq!(after_small, before + hash_pair_bytes(8));
        assert_eq!(index.stats().arena_free_bytes, hash_pair_bytes(large_cap));

        index.apply_cleared(w, &mut map);
        let large_again = chain_blocks(stream_base + 2, large_len);
        index.apply_stored(w, &large_again, None, &mut map).unwrap();
        assert_eq!(index.stats().arena_bytes, after_small);
        assert_eq!(index.stats().arena_free_bytes, hash_pair_bytes(8));
        assert_eq!(
            index
                .find_matches(&query_hashes(&large_again), false)
                .scores
                .get(&w),
            Some(&(large_len as u32))
        );
    }
}

#[test]
fn partial_table_growth_at_non_power_of_two_needed_keeps_double_headroom() {
    let index = ChainIndex::with_max_workers(16);
    let blocks = chain_blocks(40, 10);
    let prefix = &blocks[..4];

    let w0 = index.intern_worker("w0").unwrap();
    let mut map0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut map0).unwrap();

    let mut holders: Vec<(u32, ChainBlockMap)> = Vec::new();
    for i in 1..=8 {
        let w = index.intern_worker(&format!("w{i}")).unwrap();
        let mut map = ChainBlockMap::default();
        index.apply_stored(w, prefix, None, &mut map).unwrap();
        holders.push((w, map));
    }
    assert_eq!(index.stats().partial_entries, 8);

    let before = index.stats().arena_bytes;
    let w9 = index.intern_worker("w9").unwrap();
    let mut map9 = ChainBlockMap::default();
    index.apply_stored(w9, prefix, None, &mut map9).unwrap();

    let expected_growth = partial_table_bytes(32);
    assert_eq!(index.stats().arena_bytes - before, expected_growth);
    assert_eq!(index.stats().partial_entries, 9);
    assert_eq!(index.stats().splits_by_prefix_holders, 0);

    for _ in 0..8 {
        index.apply_cleared(w9, &mut map9);
        assert_eq!(index.stats().partial_entries, 8);
        index.apply_stored(w9, prefix, None, &mut map9).unwrap();
        assert_eq!(index.stats().partial_entries, 9);
        assert_eq!(index.stats().arena_bytes - before, expected_growth);
    }

    let scores = index.find_matches(&query_hashes(&blocks), false).scores;
    assert_eq!(scores.get(&w0), Some(&10));
    assert_eq!(scores.get(&w9), Some(&4));
    for &(w, _) in &holders {
        assert_eq!(scores.get(&w), Some(&4));
    }
}

#[test]
fn mid_run_split_sizes_suffix_partial_table_with_exact_double_headroom() {
    // Each split also takes the prefix's forwarding table (2 slots) and child table (4 slots).
    let split_fixed_bytes = table_bytes(2) + table_bytes(4);

    for (n, expected_slots, extra_partials) in [
        (1usize, 2usize, 0usize),
        (2, 4, 0),
        (4, 8, 0),
        (5, 16, 4),
        (6, 16, 3),
        (8, 16, 0),
    ] {
        let index = ChainIndex::with_max_workers(32);
        let blocks = chain_blocks(50 + n as u32, 10);
        let prefix = &blocks[..6];

        let w0 = index.intern_worker("w0").unwrap();
        let mut map0 = ChainBlockMap::default();
        index.apply_stored(w0, &blocks, None, &mut map0).unwrap();

        let mut partial_workers = Vec::new();
        for i in 1..=n {
            let w = index.intern_worker(&format!("w{i}")).unwrap();
            let mut map = ChainBlockMap::default();
            index.apply_stored(w, prefix, None, &mut map).unwrap();
            partial_workers.push((w, map));
        }

        let before_split = index.stats().arena_bytes;
        index.apply_removed(w0, &[blocks[0].seq_hash], &mut map0);

        let after = index.stats();
        assert_eq!(after.splits_by_hole, 1);
        assert_eq!(after.runs_live, 2);
        assert_eq!(after.partial_entries, n);
        assert_eq!(
            after.arena_bytes - before_split,
            split_fixed_bytes + partial_table_bytes(expected_slots),
            "split carrying {n} partial holders must size suffix table to {expected_slots} slots"
        );

        let after_split = after.arena_bytes;
        for j in 0..extra_partials {
            let w = index.intern_worker(&format!("extra{j}")).unwrap();
            let mut map = ChainBlockMap::default();
            index.apply_stored(w, prefix, None, &mut map).unwrap();
            partial_workers.push((w, map));
        }
        assert_eq!(
            index.stats().arena_bytes,
            after_split,
            "suffix partial table for {n} holders must absorb {extra_partials} more without growing"
        );
        assert_eq!(index.stats().partial_entries, n + extra_partials);

        let scores = index.find_matches(&query_hashes(&blocks), false).scores;
        assert_eq!(scores.get(&w0), None);
        for &(w, _) in &partial_workers {
            assert_eq!(scores.get(&w), Some(&6));
        }
    }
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
    let single = chain_blocks(1, 1);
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

    let run_a = chain_blocks(10, 4);
    let run_a_contents = query_hashes(&run_a);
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
        BTreeMap::from_iter(index.find_matches(&run_a_contents, false).scores),
        BTreeMap::from([(w0, 4), (w1, 2)])
    );

    index
        .apply_stored(w1, &run_a[2..], Some(run_a[1].seq_hash), &mut m1)
        .expect("prefix extended to full run");
    let after_extend = index.stats();
    assert_eq!(after_extend.partial_entries, 0);
    assert_eq!(after_extend.max_partials, 0);
    assert_eq!(
        BTreeMap::from_iter(index.find_matches(&run_a_contents, false).scores),
        BTreeMap::from([(w0, 4), (w1, 4)])
    );

    index
        .apply_stored(w2, &run_a[..2], None, &mut m2)
        .expect("second worker partial store");
    assert_eq!(index.stats().partial_entries, 1);
    assert_eq!(index.stats().max_partials, 1);

    let removed: Vec<_> = run_a[..2].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w2, &removed, &mut m2);
    let after_remove = index.stats();
    assert_eq!(after_remove.partial_entries, 0);
    assert_eq!(after_remove.max_partials, 0);
    assert_eq!(
        BTreeMap::from_iter(index.find_matches(&run_a_contents, false).scores),
        BTreeMap::from([(w0, 4), (w1, 4)])
    );

    let run_b = chain_blocks(11, 4);
    index
        .apply_stored(w0, &run_b, None, &mut m0)
        .expect("second full run store");
    index
        .apply_stored(w2, &run_a[..2], None, &mut m2)
        .expect("partial on first run");
    assert_eq!(index.stats().max_partials, 1);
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
