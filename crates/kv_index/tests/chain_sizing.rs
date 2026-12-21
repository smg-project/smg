//! Slab, arena, and [`ChainBlockMap`] sizing invariants of [`ChainIndex`]: single-word coverage
//! chunks for up to 64 workers, forwarding-table slot reuse across splits, power-of-two growth
//! of partial-holder tables, and exact 3/4-load batch capacity.

use kv_index::{
    compute_content_hash, request_prefix_hashes, ApplyError, ChainBlockMap, ChainIndex,
    ContentHash, SequenceHash, StoredBlock,
};

const RUN_CHUNK: usize = 1024;
const PARTIAL_HEADER_WORDS: usize = 2;
const WORD_BYTES: usize = size_of::<u64>();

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
