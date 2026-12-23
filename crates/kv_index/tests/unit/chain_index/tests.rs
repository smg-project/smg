use super::{arena::*, slab::*, *};
use crate::reference::{request_prefix_hashes, ReferenceIndexer};

pub(crate) fn content(stream: u64, position: usize) -> ContentHash {
    crate::compute_content_hash(&[stream as u32, (stream >> 32) as u32, position as u32])
}

pub(crate) fn blocks_of(contents: &[ContentHash]) -> Vec<StoredBlock> {
    contents
        .iter()
        .zip(request_prefix_hashes(contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

fn scores(index: &ChainIndex, query: &[ContentHash]) -> Vec<(u32, u32)> {
    let mut v: Vec<(u32, u32)> = index
        .find_matches(query, false)
        .scores
        .into_iter()
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn array_classes_round_up_and_back() {
    for capacity in [
        1usize, 4, 8, 9, 12, 13, 16, 28, 32, 33, 40, 41, 100, 128, 129, 256, 257, 1000, 4096, 5000,
    ] {
        let class = array_class(capacity);
        assert!(class_capacity(class) >= capacity, "capacity {capacity}");
        assert_eq!(array_class(class_capacity(class)), class);
    }
    assert_eq!(class_capacity(array_class(1)), 8, "the 8-word floor");
    assert_eq!(class_capacity(array_class(9)), 12, "a 4-word step to 32");
    assert_eq!(class_capacity(array_class(13)), 16);
    assert_eq!(class_capacity(array_class(33)), 40, "an 8-word step to 128");
    assert_eq!(
        class_capacity(array_class(129)),
        160,
        "a quarter octave above"
    );
    for class in 1..ARRAY_CLASSES {
        assert!(
            class_capacity(class) > class_capacity(class - 1),
            "classes grow: {class}"
        );
    }
    assert_eq!(table_class(2), 0);
    assert_eq!(table_class(4), 1);
    assert_eq!(table_class(1024), 9);
}

#[test]
fn the_arena_holds_whole_chunks_and_keeps_them() {
    const CHUNK_BYTES: usize = WORD_CHUNK * size_of::<AtomicU64>();
    // One header word and a 16-word class array: the 17 words of one small hash array.
    const ARRAY_WORDS: usize = 16 + 1;
    let contents = [7u64; 16];
    let arena = WordArena::new();
    let held_is_rounded_up = |arena: &WordArena| {
        assert_eq!(
            arena.chunk_bytes(),
            (arena.used() as usize).div_ceil(WORD_CHUNK) * CHUNK_BYTES,
            "held bytes are the handed-out words rounded up to whole chunks"
        );
    };
    assert_eq!(
        arena.chunk_bytes(),
        0,
        "nothing held before the first array"
    );
    arena.alloc_array(contents.iter().copied(), contents.len());
    assert_eq!(
        arena.chunk_bytes(),
        CHUNK_BYTES,
        "the first array takes a whole chunk"
    );
    held_is_rounded_up(&arena);
    while arena.used() as usize + ARRAY_WORDS <= WORD_CHUNK {
        arena.alloc_array(contents.iter().copied(), contents.len());
    }
    let before = arena.used();
    assert_eq!(
        arena.chunk_bytes(),
        CHUNK_BYTES,
        "one chunk holds every array that fits"
    );
    arena.alloc_array(contents.iter().copied(), contents.len());
    assert_eq!(
        arena.chunk_bytes(),
        2 * CHUNK_BYTES,
        "the first array past the boundary takes the next whole chunk"
    );
    assert!(
        (arena.used() - before) as usize <= 2 * ARRAY_WORDS,
        "the words handed out moved by one array and the chunk's tail, not by a chunk"
    );
    held_is_rounded_up(&arena);
    let last = arena.used() as u32 - ARRAY_WORDS as u32 + 1;
    arena.array_release(last);
    assert_eq!(arena.chunk_bytes(), 2 * CHUNK_BYTES);
    assert!(arena.free_words() >= ARRAY_WORDS);
}

#[test]
fn store_lookup_and_divergence() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..10).map(|p| content(1, p)).collect();
    index
        .apply_stored(w, &blocks_of(&held), None, &mut map)
        .expect("store");
    assert_eq!(scores(&index, &held), vec![(w, 10)]);
    assert_eq!(scores(&index, &held[..4]), vec![(w, 4)]);
    let mut diverged = held.clone();
    diverged[5] = content(2, 0);
    assert_eq!(scores(&index, &diverged), vec![(w, 5)]);
    let mut extended = held.clone();
    extended.push(content(3, 0));
    assert_eq!(scores(&index, &extended), vec![(w, 10)]);
    assert_eq!(scores(&index, &[content(9, 0)]), vec![]);
    assert_eq!(index.current_size(), 10);
    assert_eq!(index.entry_count(), 10);
}

#[test]
fn two_workers_share_a_prefix_and_split_at_the_fork() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let base: Vec<ContentHash> = (0..6).map(|p| content(1, p)).collect();
    let mut fork = base[..3].to_vec();
    fork.extend((0..4).map(|p| content(2, p)));
    index
        .apply_stored(a, &blocks_of(&base), None, &mut ma)
        .expect("store a");
    index
        .apply_stored(b, &blocks_of(&fork), None, &mut mb)
        .expect("store b");
    assert_eq!(scores(&index, &base), vec![(a, 6), (b, 3)]);
    assert_eq!(scores(&index, &fork), vec![(a, 3), (b, 7)]);
    let mut early: Vec<(u32, u32)> = index.find_matches(&base, true).scores.into_iter().collect();
    early.sort_unstable();
    assert_eq!(early, vec![(a, 1), (b, 1)]);
    let mut reference = ReferenceIndexer::new();
    reference
        .apply_stored(a, &blocks_of(&base), None)
        .expect("ref a");
    reference
        .apply_stored(b, &blocks_of(&fork), None)
        .expect("ref b");
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(index.entry_count(), 10);
}

#[test]
fn a_worker_holds_both_sides_of_its_own_divergence() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let base: Vec<ContentHash> = (0..6).map(|p| content(1, p)).collect();
    let mut fork = base[..3].to_vec();
    fork.extend((0..2).map(|p| content(2, p)));
    let blocks = blocks_of(&base);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("base");
    let fork_blocks = blocks_of(&fork);
    index
        .apply_stored(w, &fork_blocks[3..], Some(blocks[2].seq_hash), &mut map)
        .expect("fork");
    assert_eq!(scores(&index, &base), vec![(w, 6)]);
    assert_eq!(scores(&index, &fork), vec![(w, 5)]);
    assert_eq!(index.current_size(), 8);
}

#[test]
fn a_hole_stops_the_match_at_the_hole() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    index.apply_removed(w, &[blocks[3].seq_hash], &mut map);
    assert_eq!(scores(&index, &held), vec![(w, 3)]);
    assert_eq!(index.current_size(), 7);
    index
        .apply_stored(w, &blocks[3..4], Some(blocks[2].seq_hash), &mut map)
        .expect("heal");
    assert_eq!(scores(&index, &held), vec![(w, 8)]);
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(w, &blocks, None).expect("ref");
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn a_hole_in_a_shared_run_affects_only_the_evicting_worker() {
    let index = ChainIndex::with_max_workers(8);
    let v = index.intern_worker("v").expect("id");
    let w = index.intern_worker("w").expect("id");
    let (mut mv, mut mw) = (ChainBlockMap::default(), ChainBlockMap::default());
    let held: Vec<ContentHash> = (0..10).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index.apply_stored(v, &blocks, None, &mut mv).expect("v");
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    index.apply_removed(w, &[blocks[5].seq_hash], &mut mw);
    assert_eq!(scores(&index, &held), vec![(v, 10), (w, 5)]);
    index.apply_removed(v, &[blocks[7].seq_hash, blocks[8].seq_hash], &mut mv);
    assert_eq!(scores(&index, &held), vec![(v, 7), (w, 5)]);
    index
        .apply_stored(w, &blocks[5..6], Some(blocks[4].seq_hash), &mut mw)
        .expect("heal");
    assert_eq!(scores(&index, &held), vec![(v, 7), (w, 10)]);
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(v, &blocks, None).expect("ref v");
    reference.apply_stored(w, &blocks, None).expect("ref w");
    reference.apply_removed(v, &[blocks[7].seq_hash, blocks[8].seq_hash]);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn tail_removal_truncates_and_a_clear_empties() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    let tail: Vec<SequenceHash> = blocks[5..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &tail, &mut map);
    assert_eq!(scores(&index, &held), vec![(w, 5)]);
    assert_eq!(map.len(), 5);
    assert_eq!(index.entry_count(), 5);
    index.apply_cleared(w, &mut map);
    assert!(map.is_empty());
    assert_eq!(scores(&index, &held), vec![]);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert!(index.debug_blocks().is_empty());
    let stats = index.stats();
    assert_eq!(stats.runs_live, 0);
    assert_eq!(stats.runs_free, 1, "the dead run waits for reuse");
    assert_eq!(
        stats.arena_free_bytes,
        stats.arena_bytes - 8,
        "every array and table is back in a free list"
    );
}

#[test]
fn dead_runs_and_arrays_are_reused() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    for round in 0..200u64 {
        let held: Vec<ContentHash> = (0..12).map(|p| content(10 + round, p)).collect();
        let blocks = blocks_of(&held);
        index
            .apply_stored(w, &blocks, None, &mut map)
            .expect("store");
        assert_eq!(scores(&index, &held), vec![(w, 12)]);
        let hashes: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w, &hashes, &mut map);
        assert_eq!(scores(&index, &held), vec![]);
    }
    let stats = index.stats();
    assert!(
        stats.runs_allocated <= ROOT_SHARDS as usize + 2,
        "runs were not recycled: {stats:?}"
    );
    assert!(
        stats.arena_bytes < 4096,
        "arena words were not recycled: {stats:?}"
    );
    assert_eq!(index.current_size(), 0);
}

#[test]
fn a_short_chain_grown_block_by_block_sits_in_a_twelve_word_class() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..12).map(|p| content(3, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks[..4], None, &mut mw)
        .expect("prompt");
    let first = mw.get(blocks[0].seq_hash).expect("held").run;
    let prompt_array = index.slab.run(first).block.load(Ordering::Relaxed);
    assert_eq!(
        index.arena.array_capacity(prompt_array),
        8,
        "four blocks and their slack take the 8-word floor"
    );
    for b in 4..12 {
        index
            .apply_stored(w, &blocks[b..b + 1], Some(blocks[b - 1].seq_hash), &mut mw)
            .expect("decode block");
    }
    assert_eq!(scores(&index, &held), vec![(w, 12)]);
    let at = mw.get(blocks[11].seq_hash).expect("held");
    let (run, writer) = index.slab.run_and_writer(at.run);
    assert_eq!(run.len(), 12, "one run");
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        writer.engine.load(Ordering::Relaxed),
    );
    assert_eq!(
        index.arena.array_capacity(block),
        12,
        "the content array's class"
    );
    assert_eq!(
        engine,
        block + 12,
        "the engine twin behind the content array's twelve words"
    );
}

#[test]
fn the_arena_caps_a_table_and_an_array_at_one_chunk() {
    let arena = WordArena::new();
    assert_eq!(
        arena.largest_table_slots(),
        1 << 18,
        "2^18 slots are 524,290 words; 2^19 ask for two words more than a chunk"
    );
    assert_eq!(
        slots_for(196_608),
        1 << 18,
        "three-quarters of the largest table"
    );
    assert_eq!(slots_for(196_609), 1 << 19);
    assert!(
        arena.array_fits(917_504),
        "the largest class short of a chunk"
    );
    assert!(
        !arena.array_fits(917_505),
        "the next class is a whole chunk, with no room for the header"
    );
    assert!(arena.array_fits(capacity_for(815_559)));
    assert!(!arena.array_fits(capacity_for(815_560)));
}

#[test]
fn a_child_table_holds_its_children_at_three_quarters_load_from_eight_slots() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let w2 = index.intern_worker("w2").expect("id");
    let mut mw = ChainBlockMap::default();
    let mut mw2 = ChainBlockMap::default();
    let head = content(8, 0);
    let parent_blocks = blocks_of(&[head]);
    index
        .apply_stored(w, &parent_blocks, None, &mut mw)
        .expect("parent block");
    index
        .apply_stored(w2, &parent_blocks, None, &mut mw2)
        .expect("second holder keeps parent shared");
    let parent_seq = parent_blocks[0].seq_hash;
    let parent_run = index.head_entry(head.0).expect("parent run").0;
    let mut stored = 0;
    for children in [8, 64, 1024] {
        while stored < children {
            let child = StoredBlock {
                content_hash: content(8, stored + 1),
                seq_hash: SequenceHash(chain_prefix_hash(parent_seq, content(8, stored + 1)).0),
            };
            index
                .apply_stored(w, &[child], Some(parent_seq), &mut mw)
                .expect("a child block");
            stored += 1;
        }
        let table = index.slab.run(parent_run).children.load(Ordering::Acquire);
        let slots = index.arena.table_slots(table);
        assert_eq!(index.arena.table_live(table), children);
        assert!(
            children * 4 <= slots * 3,
            "{children} children in {slots} slots"
        );
    }
}

#[test]
fn a_child_table_is_rebuilt_before_its_tombstones_fill_it() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let w2 = index.intern_worker("w2").expect("id");
    let mut mw = ChainBlockMap::default();
    let mut mw2 = ChainBlockMap::default();
    let head = content(9, 0);
    let parent_blocks = blocks_of(&[head]);
    index
        .apply_stored(w, &parent_blocks, None, &mut mw)
        .expect("parent block");
    index
        .apply_stored(w2, &parent_blocks, None, &mut mw2)
        .expect("second holder keeps parent shared");
    let parent_seq = parent_blocks[0].seq_hash;
    let parent_run = index.head_entry(head.0).expect("parent run").0;
    let child = |i: usize| {
        let c = content(9, i + 1);
        StoredBlock {
            content_hash: c,
            seq_hash: SequenceHash(chain_prefix_hash(parent_seq, c).0),
        }
    };
    for i in 0..40 {
        index
            .apply_stored(w, &[child(i)], Some(parent_seq), &mut mw)
            .expect("a child block");
    }
    for i in 40..200 {
        index.apply_removed(w, &[child(i - 40).seq_hash], &mut mw);
        index
            .apply_stored(w, &[child(i)], Some(parent_seq), &mut mw)
            .expect("a child block");
        let table = index.slab.run(parent_run).children.load(Ordering::Acquire);
        let slots = index.arena.table_slots(table);
        let live = index.arena.table_live(table);
        let claimed = live + index.arena.table_dead(table);
        assert_eq!(live, 40);
        assert!(
            claimed * 8 <= slots * 7,
            "{claimed} of {slots} slots claimed after store {i}"
        );
    }
}

#[test]
fn root_shards_hold_beyond_a_single_child_table_cap() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(64);
    assert_eq!(index.arena.largest_table_slots(), 16);
    assert!(index.is_empty());

    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let mut stored = Vec::new();
    let mut per_shard = [0usize; ROOT_SHARDS as usize];
    let mut next_i = 0usize;
    while stored.len() < 200 {
        assert!(
            next_i < 10_000,
            "root sharding did not spread 200 distinct hashes across >= 25 shards"
        );
        let hash = content(77, next_i);
        next_i += 1;
        let shard = index.root_for(hash.0) as usize;
        if per_shard[shard] >= 8 {
            continue;
        }
        per_shard[shard] += 1;
        let b = blocks_of(&[hash]);
        index
            .apply_stored(w, &b, None, &mut mw)
            .expect("sharded root fits 200 distinct first blocks");
        stored.push(b[0]);
    }
    assert!(!index.is_empty());
    assert_eq!(index.stats().cap_refusals, 0);
    for b in &stored {
        assert_eq!(scores(&index, &[b.content_hash]), vec![(w, 1)]);
    }
    let hashes: Vec<SequenceHash> = stored.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &hashes, &mut mw);
    assert!(index.is_empty());
}

#[test]
fn a_store_past_the_fan_out_cap_is_declined_and_counted() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(64);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let parent = content(5, 0);
    let chains: Vec<[ContentHash; 2]> = (0..13).map(|i| [parent, content(6, i)]).collect();
    for chain in &chains {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut mw)
            .expect("a child within the cap");
    }
    assert_eq!(
        index.stats().child_entries,
        12,
        "three-quarters of 16 slots"
    );
    let past = [parent, content(6, 13)];
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&past), None, &mut mw),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(index.stats().cap_refusals, 1);
    for chain in &chains {
        assert_eq!(scores(&index, chain), vec![(w, 2)], "still held");
    }
    assert_eq!(scores(&index, &past), vec![(w, 1)], "the shared block only");
    let elsewhere = [content(7, 0), content(7, 1)];
    index
        .apply_stored(w, &blocks_of(&elsewhere), None, &mut mw)
        .expect("another run is not at its cap");
    assert_eq!(scores(&index, &elsewhere), vec![(w, 2)]);

    let gone: Vec<SequenceHash> = chains[3..5]
        .iter()
        .map(|chain| blocks_of(chain)[1].seq_hash)
        .collect();
    index.apply_removed(w, &gone, &mut mw);
    let stats = index.stats();
    assert_eq!(
        (stats.child_entries, stats.child_tombstones),
        (10, 2),
        "two children gone, their slots tombstoned"
    );
    for i in 13..15 {
        index
            .apply_stored(w, &blocks_of(&[parent, content(6, i)]), None, &mut mw)
            .expect("room again below the cap");
    }
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&[parent, content(6, 15)]), None, &mut mw),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (12, 0, 2),
        "declined, and the table rebuilt at its size without its tombstones"
    );
}

#[test]
fn a_store_declined_at_the_cap_keeps_its_placed_prefix() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(64);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let parent = content(5, 0);
    for i in 0..13 {
        index
            .apply_stored(a, &blocks_of(&[parent, content(6, i)]), None, &mut ma)
            .expect("a child within the cap");
    }
    let late = blocks_of(&[parent, content(6, 13)]);
    assert!(matches!(
        index.apply_stored(b, &late, None, &mut mb),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    assert_eq!(index.stats().cap_refusals, 1);
    let sorted = |mut scores: Vec<(u32, u32)>| {
        scores.sort_unstable();
        scores
    };
    assert_eq!(
        sorted(scores(&index, &[parent])),
        vec![(a, 1), (b, 1)],
        "b holds the shared block"
    );
    assert_eq!(
        sorted(scores(&index, &[parent, content(6, 13)])),
        vec![(a, 1), (b, 1)],
        "the declined block is held by neither"
    );
    assert!(
        index.is_held(&mb, late[0].seq_hash),
        "b's map has the placed block"
    );
    assert!(!index.is_held(&mb, late[1].seq_hash));
    index.apply_removed(b, &[late[0].seq_hash], &mut mb);
    assert_eq!(
        scores(&index, &[parent]),
        vec![(a, 1)],
        "b's removal of it works"
    );
}

#[test]
fn a_store_past_the_run_length_cap_is_declined_and_counted() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(64);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let long: Vec<ContentHash> = (0..57).map(|p| content(8, p)).collect();
    let blocks = blocks_of(&long);
    assert!(matches!(
        index.apply_stored(w, &blocks, None, &mut mw),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(
        scores(&index, &long),
        Vec::new(),
        "nothing of a declined chain"
    );
    index
        .apply_stored(w, &blocks[..50], None, &mut mw)
        .expect("fifty blocks fit a 56-word array");
    index
        .apply_stored(w, &blocks[50..56], Some(blocks[49].seq_hash), &mut mw)
        .expect("six more fill the array in place");
    assert!(matches!(
        index.apply_stored(w, &blocks[56..], Some(blocks[55].seq_hash), &mut mw),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(
        scores(&index, &long),
        vec![(w, 56)],
        "the chain keeps its fifty-six"
    );
    assert_eq!(index.stats().cap_refusals, 2);
}

#[test]
fn appends_reuse_the_array_until_another_worker_joins() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let v = index.intern_worker("v").expect("id");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let held: Vec<ContentHash> = (0..40).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks[..4], None, &mut mw)
        .expect("first");
    for step in 1..10 {
        let from = step * 4;
        index
            .apply_stored(
                w,
                &blocks[from..from + 4],
                Some(blocks[from - 1].seq_hash),
                &mut mw,
            )
            .expect("extend");
    }
    assert_eq!(
        index.stats().runs_live,
        1,
        "decode extensions stay in one run"
    );
    assert_eq!(scores(&index, &held), vec![(w, 40)]);
    index
        .apply_stored(v, &blocks[..20], None, &mut mv)
        .expect("join");
    assert_eq!(scores(&index, &held), vec![(w, 40), (v, 20)]);
    assert_eq!(
        index.stats().runs_live,
        1,
        "a prefix holder joins as a partial holder, no split"
    );
    let more: Vec<ContentHash> = (0..3).map(|p| content(2, p)).collect();
    let mut long = held.clone();
    long.extend(more);
    let long_blocks = blocks_of(&long);
    index
        .apply_stored(w, &long_blocks[40..], Some(blocks[39].seq_hash), &mut mw)
        .expect("extend after join");
    assert_eq!(scores(&index, &long), vec![(w, 43), (v, 20)]);
    assert_eq!(index.stats().runs_live, 1, "the run is still w's own leaf");
}

#[test]
fn many_children_grow_the_table_and_stay_findable() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let prompt: Vec<ContentHash> = (0..3).map(|p| content(1, p)).collect();
    index
        .apply_stored(w, &blocks_of(&prompt), None, &mut map)
        .expect("prompt");
    let anchor = blocks_of(&prompt)[2].seq_hash;
    let mut chains = Vec::new();
    for branch in 0..300u64 {
        let mut chain = prompt.clone();
        chain.extend((0..2).map(|p| content(100 + branch, p)));
        index
            .apply_stored(w, &blocks_of(&chain)[3..], Some(anchor), &mut map)
            .expect("branch");
        chains.push(chain);
    }
    for chain in &chains {
        assert_eq!(scores(&index, chain), vec![(w, 5)]);
    }
    let mut unknown = prompt.clone();
    unknown.push(content(999, 0));
    assert_eq!(scores(&index, &unknown), vec![(w, 3)]);
    for chain in chains.iter().step_by(2) {
        let hashes: Vec<SequenceHash> = blocks_of(chain)[3..].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w, &hashes, &mut map);
    }
    for (branch, chain) in chains.iter().enumerate() {
        let expected = if branch % 2 == 0 { 3 } else { 5 };
        assert_eq!(
            scores(&index, chain),
            vec![(w, expected)],
            "branch {branch}"
        );
    }
    let mut reference = ReferenceIndexer::new();
    reference
        .apply_stored(w, &blocks_of(&prompt), None)
        .expect("ref prompt");
    for chain in chains.iter().skip(1).step_by(2) {
        reference
            .apply_stored(w, &blocks_of(chain)[3..], Some(anchor))
            .expect("ref branch");
    }
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn a_child_home_slot_does_not_follow_from_its_hash_alone() {
    let firsts: Vec<ContentHash> = (1..=512u64)
        .map(|i| ContentHash(0x5EED_0000_1234_5678 ^ (i << 32)))
        .collect();
    let mut state = 0x5EED_u64;
    for _ in 0..16 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut word = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut index = ChainIndex::with_max_workers(8);
        index.child_key_xor = word ^ (word >> 31);
        a_keyed_index_spreads_its_children(&index, &firsts);
    }
}

fn a_keyed_index_spreads_its_children(index: &ChainIndex, firsts: &[ContentHash]) {
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let parent = content(99, 0);
    for &first in firsts {
        index
            .apply_stored(w, &blocks_of(&[parent, first]), None, &mut map)
            .expect("a child block");
    }
    let (parent_run, _) = index.head_entry(parent.0).expect("parent run");
    let table = index.slab.run(parent_run).children.load(Ordering::Acquire);
    assert_ne!(table, NONE);
    let mask = index.arena.table_slots(table) as u64 - 1;
    let homes: FxHashSet<u64> = index
        .arena
        .table_entries(table)
        .into_iter()
        .map(|(key, _, _)| key & mask)
        .collect();
    assert!(
        homes.len() * 2 > firsts.len(),
        "{} homes for {} children",
        homes.len(),
        firsts.len()
    );
    for &first in firsts {
        assert_eq!(scores(index, &[parent, first]), vec![(w, 2)]);
    }
}

#[test]
fn two_new_indexes_hold_different_key_words() {
    let first = ChainIndex::with_max_workers(8);
    let second = ChainIndex::with_max_workers(8);
    assert_ne!(first.child_key_xor, second.child_key_xor);
}

#[test]
fn a_child_unlink_probes_its_slot_instead_of_scanning_the_table() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let parent = content(5, 0);
    let chains: Vec<[ContentHash; 2]> = (0..3_000).map(|i| [parent, content(6, i)]).collect();
    for chain in &chains {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("a child");
    }
    assert_eq!(
        index.stats().child_entries,
        2_999,
        "the first chain's second block is the run's own, the rest hang off it"
    );
    let (probes, scans) = (
        index.arena.take_probes.load(Ordering::Relaxed),
        index.arena.take_scans.load(Ordering::Relaxed),
    );
    for chain in &chains[1..] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    let probes = index.arena.take_probes.load(Ordering::Relaxed) - probes;
    let scans = index.arena.take_scans.load(Ordering::Relaxed) - scans;
    assert_eq!(scans, 0, "no unlink fell back to the scan");
    assert!(
        probes <= 4 * 2_999,
        "{probes} probes for 2,999 unlinks from a 4,096-slot table"
    );
    let stats = index.stats();
    assert_eq!((stats.child_entries, stats.child_tombstones), (0, 0));
    assert_eq!(scores(&index, &chains[0]), vec![(w, 2)]);
    for chain in &chains[1..] {
        assert_eq!(scores(&index, chain), vec![(w, 1)], "the shared block only");
    }
}

#[test]
fn a_child_moved_to_a_suffix_by_a_split_is_unlinked_by_probe_too() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let prompt: Vec<ContentHash> = (0..4).map(|p| content(7, p)).collect();
    index
        .apply_stored(w, &blocks_of(&prompt), None, &mut map)
        .expect("prompt");
    let mut chains = Vec::new();
    for branch in 0..200u64 {
        let mut chain = prompt[..3].to_vec();
        chain.push(content(700 + branch, 0));
        index
            .apply_stored(w, &blocks_of(&chain), None, &mut map)
            .expect("branch");
        chains.push(chain);
    }
    assert_eq!(index.stats().child_entries, 200);
    index.apply_removed(w, &[blocks_of(&prompt)[1].seq_hash], &mut map);
    let stats = index.stats();
    assert_eq!(
        (stats.splits_by_hole, stats.child_entries),
        (1, 201),
        "one split; the children moved to the suffix, the suffix under the prefix"
    );
    let (probes, scans) = (
        index.arena.take_probes.load(Ordering::Relaxed),
        index.arena.take_scans.load(Ordering::Relaxed),
    );
    for chain in &chains {
        index.apply_removed(w, &[blocks_of(chain)[3].seq_hash], &mut map);
    }
    let probes = index.arena.take_probes.load(Ordering::Relaxed) - probes;
    let scans = index.arena.take_scans.load(Ordering::Relaxed) - scans;
    assert_eq!(scans, 0, "no unlink from the suffix fell back to the scan");
    assert!(probes <= 4 * 200, "{probes} probes for 200 unlinks");
    let stats = index.stats();
    assert_eq!(
        (stats.child_entries, stats.child_tombstones),
        (1, 0),
        "the suffix stays under the prefix; the children's table is gone"
    );
    assert_eq!(
        scores(&index, &prompt),
        vec![(w, 1)],
        "the hole stops the match"
    );
}

#[test]
fn tail_evictions_and_regrowth_do_not_split() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let v = index.intern_worker("v").expect("id");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let held: Vec<ContentHash> = (0..40).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    index.apply_stored(v, &blocks, None, &mut mv).expect("v");
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(w, &blocks, None).expect("ref w");
    reference.apply_stored(v, &blocks, None).expect("ref v");
    for keep in [30usize, 12] {
        let gone: Vec<SequenceHash> = blocks[keep..].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(v, &gone, &mut mv);
        reference.apply_removed(v, &gone);
        assert_eq!(scores(&index, &held), vec![(w, 40), (v, keep as u32)]);
        assert_eq!(index.stats().runs_live, 1, "tail eviction to {keep}");
        assert_eq!(index.worker_block_count(v), keep);
        assert_eq!(index.entry_count(), 40);
    }
    index
        .apply_stored(v, &blocks[12..], Some(blocks[11].seq_hash), &mut mv)
        .expect("regrow");
    reference
        .apply_stored(v, &blocks[12..], Some(blocks[11].seq_hash))
        .expect("ref regrow");
    assert_eq!(scores(&index, &held), vec![(w, 40), (v, 40)]);
    assert_eq!(index.stats().runs_live, 1);
    assert_eq!(index.debug_blocks(), reference.blocks());
    let all: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &all, &mut mw);
    reference.apply_removed(w, &all);
    index.apply_removed(v, &all[25..], &mut mv);
    reference.apply_removed(v, &all[25..]);
    assert_eq!(scores(&index, &held), vec![(v, 25)]);
    assert_eq!(index.entry_count(), 25);
    assert_eq!(index.debug_blocks(), reference.blocks());
    let walked = index.score_into(&held, |c| c.0, false, |_, _| {});
    assert_eq!(walked, 1);
}

#[test]
fn a_staircase_of_prefix_holders_is_a_few_runs() {
    let index = ChainIndex::with_max_workers(128);
    let held: Vec<ContentHash> = (0..64).map(|p| content(3, p)).collect();
    let blocks = blocks_of(&held);
    let mut maps: Vec<ChainBlockMap> = (0..64).map(|_| ChainBlockMap::default()).collect();
    let mut reference = ReferenceIndexer::new();
    for step in 0..64usize {
        assert_eq!(index.intern_worker(&format!("w{step}")), Ok(step as u32));
    }
    for step in (0..64usize).rev() {
        index
            .apply_stored(step as u32, &blocks[..=step], None, &mut maps[step])
            .expect("store");
        reference
            .apply_stored(step as u32, &blocks[..=step], None)
            .expect("ref");
    }
    let runs = index.stats().runs_live;
    assert!(
        (2..=2 * 64 / PARTIAL_CAP).contains(&runs),
        "64 prefixes of one chain under the prefix-holder cap of {PARTIAL_CAP}: {runs} runs"
    );
    assert!(index.stats().splits_by_prefix_holders >= 1);
    let expected: Vec<(u32, u32)> = (0..64u32).map(|w| (w, w + 1)).collect();
    assert_eq!(scores(&index, &held), expected);
    assert_eq!(index.debug_blocks(), reference.blocks());
    let walked = index.score_into(&held, |c| c.0, false, |_, _| {});
    assert_eq!(walked, runs, "the walk visits each run of the chain once");
    let mut early: Vec<(u32, u32)> = index.find_matches(&held, true).scores.into_iter().collect();
    early.sort_unstable();
    assert_eq!(early, (0..64u32).map(|w| (w, 1)).collect::<Vec<_>>());
    index.apply_removed(63, &[blocks[40].seq_hash], &mut maps[63]);
    reference.apply_removed(63, &[blocks[40].seq_hash]);
    assert_eq!(scores(&index, &held)[63], (63, 40));
    assert!(index.stats().runs_live >= runs);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

/// A lock-free reader may hold a table id whose words were recycled; the version check discards the
/// read, so the read must only return garbage, never panic.
#[test]
fn stale_table_headers_are_read_without_panicking() {
    let arena = WordArena::new();
    let child_table = arena.alloc_table(MIN_TABLE_SLOTS).expect("room");
    arena.table_put(child_table, 0xabcd, 7, 1);
    let partial_table = arena.alloc_partials(MIN_TABLE_SLOTS).expect("room");
    arena.partial_put(partial_table, 3, 5);
    let forwards_table = arena.alloc_forwards(MIN_TABLE_SLOTS).expect("room");
    arena.forwards_push(forwards_table, 4, 9, 2);
    for garbage in [
        0u64,
        3,
        u64::MAX,
        (u64::MAX << 32) | 5,
        (7u64 << 32) | (1 << 31),
    ] {
        for table in [child_table, partial_table, forwards_table] {
            arena.word(table).store(garbage, Ordering::Relaxed);
            let _ = arena.table_find(table, 0xabcd);
            let _ = arena.forwards_find(table, 4);
            let _ = arena.partial_find(table, 3);
            let _ = arena.partial_max(table);
            let (_, used) = arena.partials_shape(table);
            let _ = arena.words(table + 2, used).len();
        }
    }
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..12).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    assert_eq!(scores(&index, &held), vec![(w, 12)]);
}

#[test]
fn a_hash_stored_again_at_another_position_releases_its_old_place() {
    let index = ChainIndex::with_max_workers(8);
    let mut reference = ReferenceIndexer::new();
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..6).map(|p| content(23, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks[..4], None, &mut map)
        .expect("b0..b3");
    reference.apply_stored(w, &blocks[..4], None).expect("ref");
    let evicted = [blocks[2].seq_hash, blocks[3].seq_hash];
    index.apply_removed(w, &evicted, &mut map);
    reference.apply_removed(w, &evicted);
    index
        .apply_stored(w, &blocks[4..], None, &mut map)
        .expect("fallback");
    reference
        .apply_stored(w, &blocks[4..], None)
        .expect("ref fallback");
    assert_eq!(scores(&index, &chain[4..]), vec![(w, 2)]);
    assert_eq!(index.worker_block_count(w), 4);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("whole");
    reference.apply_stored(w, &blocks, None).expect("ref whole");
    assert_eq!(index.worker_block_count(w), 6);
    assert_eq!(index.current_size(), 6);
    assert_eq!(index.entry_count(), 6);
    assert_eq!(index.stats().moved_hashes, 2);
    assert_eq!(scores(&index, &chain), vec![(w, 6)]);
    assert_eq!(scores(&index, &chain[4..]), vec![]);
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(reference.find_matches(&chain[4..]).len(), 0);
    index.remove_worker(w, map);
    assert!(index.is_empty());
    let v = index.intern_worker("v").expect("id");
    assert_eq!(v, w);
    assert_eq!(scores(&index, &chain), vec![]);
    assert_eq!(index.worker_block_count(v), 0);
}

#[test]
fn a_re_store_beside_a_fork_moves_nothing() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..30).map(|p| content(24, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(a, &blocks, None, &mut ma).expect("a");
    let mut fork = chain[..12].to_vec();
    fork.extend((12..20).map(|p| content(25, p)));
    index
        .apply_stored(b, &blocks_of(&fork), None, &mut mb)
        .expect("b");
    index
        .apply_stored(a, &blocks, None, &mut ma)
        .expect("a again");
    index
        .apply_stored(a, &blocks[20..], Some(blocks[19].seq_hash), &mut ma)
        .expect("a tail");
    assert_eq!(index.stats().moved_hashes, 0);
    assert_eq!(index.worker_block_count(a), 30);
    assert_eq!(scores(&index, &chain), vec![(a, 30), (b, 12)]);
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(a, &blocks, None).expect("ref a");
    reference
        .apply_stored(b, &blocks_of(&fork), None)
        .expect("ref b");
    assert_eq!(index.debug_blocks(), reference.blocks());
}

/// A split by another lane can land between a store's placement and its lane-map write; the write
/// then meets a place that forwards to the suffix, which is not a move.
#[test]
fn a_placement_recorded_before_a_split_is_not_a_move() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..8).map(|p| content(26, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(a, &blocks, None, &mut ma).expect("a");
    index.apply_stored(b, &blocks, None, &mut mb).expect("b");
    let first = ma.get(blocks[0].seq_hash).expect("mapped");
    index.apply_removed(b, &[blocks[1].seq_hash], &mut mb);
    let (suffix, _) = index
        .resolve(BlockRef {
            run: first.run,
            offset: 2,
        })
        .expect("forwarded");
    assert_ne!(suffix.run, first.run);
    assert_eq!(suffix.offset, 0);
    let pending = vec![
        Placed {
            run: first.run,
            offset: 0,
            start: 0,
            count: 2,
            conflicts: 0,
        },
        Placed {
            run: suffix.run,
            offset: 0,
            start: 2,
            count: 6,
            conflicts: 0,
        },
    ];
    index.apply_removed(b, &[blocks[4].seq_hash], &mut mb);
    assert_ne!(
        index
            .resolve(BlockRef {
                run: suffix.run,
                offset: 3,
            })
            .expect("forwarded again")
            .0
            .run,
        suffix.run
    );
    index.write_placements(a, &blocks, &pending, &mut ma);
    assert_eq!(index.stats().moved_hashes, 0);
    assert_eq!(index.worker_block_count(a), 8);
    assert_eq!(ma.len(), 8);
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 1)]);
    index
        .apply_stored(a, &blocks[7..], Some(blocks[6].seq_hash), &mut ma)
        .expect("a tail");
    assert_eq!(index.worker_block_count(a), 8);
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(a, &blocks, None).expect("ref a");
    reference.apply_stored(b, &blocks, None).expect("ref b");
    reference.apply_removed(b, &[blocks[1].seq_hash]);
    reference.apply_removed(b, &[blocks[4].seq_hash]);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

/// A store under a twin whose first name was removed points past what the worker holds, which cuts
/// the run at the parent; with nothing beyond to join, the run ends at the cut.
#[test]
fn a_store_under_a_twin_whose_first_name_was_removed_does_not_panic() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(29, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("chain");
    // Twins of positions 4..8: the same content under the same parent, other engine hashes.
    let twins = twins_of(&blocks[4..]);
    index
        .apply_stored(w, &twins, Some(blocks[3].seq_hash), &mut map)
        .expect("twins");
    assert_eq!(index.stats().engine_conflicts, 4);
    assert_eq!(index.worker_block_count(w), 8);
    assert_eq!(map.len(), 12);
    let first_names: Vec<SequenceHash> = blocks[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &first_names, &mut map);
    assert_eq!(index.worker_block_count(w), 4);
    assert_eq!(scores(&index, &chain), vec![(w, 4)]);
    let tail = blocks_of(&[
        chain[0],
        chain[1],
        chain[2],
        chain[3],
        chain[4],
        chain[5],
        content(30, 6),
    ]);
    let stored = index.apply_stored(w, &tail[6..], Some(twins[1].seq_hash), &mut map);
    assert!(stored.is_ok(), "{stored:?}");
    assert_eq!(index.worker_block_count(w), 5);
    // Positions 4 and 5 are not held: the documented twin gap of one engine hash per held position.
    assert_eq!(scores(&index, &chain[..4]), vec![(w, 4)]);
    let query: Vec<ContentHash> = tail.iter().map(|b| b.content_hash).collect();
    assert_eq!(scores(&index, &query), vec![(w, 4)]);
    assert!(index
        .debug_blocks()
        .iter()
        .any(|b| b.0 == w && b.1 == 6 && b.2 == content(30, 6)));
    // Everything the worker holds is still reachable and consistent.
    assert_eq!(index.debug_blocks().len(), 5);
}

fn twins_of(blocks: &[StoredBlock]) -> Vec<StoredBlock> {
    blocks
        .iter()
        .map(|block| StoredBlock {
            seq_hash: SequenceHash(block.seq_hash.0 ^ 0x5151_0000),
            content_hash: block.content_hash,
        })
        .collect()
}

fn positions_held(index: &ChainIndex, worker: u32) -> Vec<usize> {
    index
        .debug_blocks()
        .iter()
        .filter(|block| block.0 == worker)
        .map(|block| block.1)
        .collect()
}

#[test]
fn a_position_named_by_both_its_engine_hashes_is_released_once() {
    let index = ChainIndex::with_max_workers(8);
    let v = index.intern_worker("v").expect("id");
    let w = index.intern_worker("w").expect("id");
    let (mut mv, mut mw) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..8).map(|p| content(31, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(v, &blocks, None, &mut mv).expect("v");
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    let twins = twins_of(&blocks[4..]);
    index
        .apply_stored(w, &twins, Some(blocks[3].seq_hash), &mut mw)
        .expect("twins");
    assert_eq!(index.stats().engine_conflicts, 4);
    assert_eq!(index.worker_block_count(w), 8);
    // Position 5 by both of its names in one removal.
    index.apply_removed(w, &[blocks[5].seq_hash, twins[1].seq_hash], &mut mw);
    assert_eq!(index.worker_block_count(w), 7);
    assert_eq!(positions_held(&index, w), [0, 1, 2, 3, 4, 6, 7]);
    assert_eq!(index.stats().splits_by_hole, 1);
    assert_eq!(index.entry_count(), 8);
    assert_eq!(scores(&index, &chain), vec![(v, 8), (w, 5)]);
}

/// Stale twin names past `held` release nothing, alone or beside a held block.
#[test]
fn a_twins_name_for_a_released_position_releases_nothing_more() {
    let index = ChainIndex::with_max_workers(8);
    let v = index.intern_worker("v").expect("id");
    let w = index.intern_worker("w").expect("id");
    let (mut mv, mut mw) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..8).map(|p| content(32, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(v, &blocks, None, &mut mv).expect("v");
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    let twins = twins_of(&blocks[4..]);
    index
        .apply_stored(w, &twins, Some(blocks[3].seq_hash), &mut mw)
        .expect("twins");
    index.apply_removed(w, &[blocks[4].seq_hash, blocks[5].seq_hash], &mut mw);
    assert_eq!(index.worker_block_count(w), 6);
    assert_eq!(positions_held(&index, w), [0, 1, 2, 3, 6, 7]);
    assert_eq!(index.stats().splits_by_hole, 1);
    assert_eq!(mw.len(), 10, "six blocks' names and four twins'");
    // Position 5 by its twin's name alone.
    index.apply_removed(w, &[twins[1].seq_hash], &mut mw);
    assert_eq!(index.worker_block_count(w), 6);
    assert_eq!(positions_held(&index, w), [0, 1, 2, 3, 6, 7]);
    assert_eq!(index.stats().splits_by_hole, 1);
    assert_eq!(index.entry_count(), 8);
    // Position 4 by its twin's name, beside position 1 by the block's own.
    index.apply_removed(w, &[twins[0].seq_hash, blocks[1].seq_hash], &mut mw);
    assert_eq!(index.worker_block_count(w), 5);
    assert_eq!(positions_held(&index, w), [0, 2, 3, 6, 7]);
    assert_eq!(index.stats().splits_by_hole, 2);
    assert_eq!(index.entry_count(), 8);
    assert_eq!(scores(&index, &chain), vec![(v, 8), (w, 1)]);
}

/// Coalescing all offsets clears the coverage bit instead of allocating a partial-holder table.
#[test]
fn removing_every_block_of_a_shared_run_allocates_no_partial_table() {
    let index = ChainIndex::with_max_workers(8);
    let v = index.intern_worker("v").expect("id");
    let w = index.intern_worker("w").expect("id");
    let (mut mv, mut mw) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..4).map(|p| content(33, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(v, &blocks, None, &mut mv).expect("v");
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    let before = index.stats();
    assert_eq!(before.arena_free_bytes, 0);
    let hashes: Vec<SequenceHash> = blocks.iter().map(|block| block.seq_hash).collect();
    index.apply_removed(w, &hashes, &mut mw);
    let after = index.stats();
    assert_eq!(after.arena_bytes, before.arena_bytes);
    assert_eq!(after.arena_free_bytes, 0);
    assert_eq!(after.splits_by_hole, 0);
    assert_eq!(index.worker_block_count(w), 0);
    assert_eq!(scores(&index, &chain), vec![(v, 4)]);
}

/// `is_empty` follows the blocks: false from the first store, true again once every block
/// is removed, cleared or taken with its worker.
#[test]
fn emptiness_follows_the_blocks() {
    let index = ChainIndex::with_max_workers(8);
    assert!(index.is_empty());
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..12).map(|p| content(21, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(a, &blocks, None, &mut ma).expect("a");
    assert!(!index.is_empty());
    index
        .apply_stored(b, &blocks[..6], None, &mut mb)
        .expect("b");
    let hashes: Vec<SequenceHash> = blocks.iter().map(|block| block.seq_hash).collect();
    index.apply_removed(a, &hashes, &mut ma);
    assert!(!index.is_empty(), "b still holds a prefix");
    index.apply_cleared(b, &mut mb);
    assert!(index.is_empty());
    index
        .apply_stored(a, &blocks[..3], None, &mut ma)
        .expect("a again");
    assert!(!index.is_empty());
    index.remove_worker(a, ma);
    assert!(index.is_empty());
}

/// A content array recycled from a larger class gets an engine-hash twin of that capacity,
/// the pair being recycled whole, so an in-place append (which claims room from the content
/// header and writes both arrays) never runs past the twin into the words behind it.
#[test]
fn the_engine_twin_is_as_large_as_a_recycled_content_array() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    // One freed pair two classes above what 140 blocks ask for, left by a chain of 199 blocks
    // that came and went: the content array takes it, the twin must not come out smaller.
    let gone: Vec<ContentHash> = (0..199).map(|p| content(8, p)).collect();
    let gone = blocks_of(&gone);
    index
        .apply_stored(w, &gone, None, &mut mw)
        .expect("a chain of the larger class");
    let big = index
        .slab
        .run(mw.get(gone[0].seq_hash).expect("mapped").run)
        .block
        .load(Ordering::Relaxed);
    assert_eq!(index.arena.array_capacity(big), 224);
    let hashes: Vec<SequenceHash> = gone.iter().map(|block| block.seq_hash).collect();
    index.apply_removed(w, &hashes, &mut mw);
    let chain: Vec<ContentHash> = (0..200).map(|p| content(9, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks[..140], None, &mut mw)
        .expect("first store");
    let run_id = mw.get(blocks[0].seq_hash).expect("mapped").run;
    let (run, writer) = index.slab.run_and_writer(run_id);
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        writer.engine.load(Ordering::Relaxed),
    );
    assert_eq!(block, big, "the recycled array was taken");
    assert_eq!(
        index.arena.array_capacity(block),
        224,
        "at the class it was freed at"
    );
    assert_eq!(
        engine,
        block + 224,
        "the twin has the content array's words, to the end of the pair"
    );
    // Guard words bumped after the store: appending to 200 leaves them untouched.
    let guard = index
        .arena
        .alloc_array([7; 8].into_iter(), 8)
        .expect("room");
    index
        .apply_stored(w, &blocks[140..], Some(blocks[139].seq_hash), &mut mw)
        .expect("append");
    assert_eq!(run.len(), 200, "appended in place");
    assert_eq!(
        run.block.load(Ordering::Relaxed),
        block,
        "same content array"
    );
    for (slot, word) in index.arena.words(guard, 8).iter().enumerate() {
        assert_eq!(
            word.load(Ordering::Relaxed),
            7,
            "guard word {slot} overwritten"
        );
    }
    for block in &blocks {
        assert!(index.is_held(&mw, block.seq_hash), "{:?}", block.seq_hash);
    }
}

/// Two-array fallback: a recycled content array's twin is at least as large.
#[test]
fn a_two_array_pairs_engine_twin_is_as_large_as_a_recycled_content_array() {
    let mut index = ChainIndex::with_max_workers(8);
    // 256-word cap forces two-array fallback (160-word pair = 321 > 256, 224-word array = 225).
    index.lower_arena_cap(256);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let big = index
        .arena
        .alloc_array([0; 200].into_iter(), 200)
        .expect("room");
    assert_eq!(index.arena.array_capacity(big), 224);
    index.arena.array_release(big);
    let chain: Vec<ContentHash> = (0..200).map(|p| content(9, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks[..140], None, &mut mw)
        .expect("first store");
    let run_id = mw.get(blocks[0].seq_hash).expect("mapped").run;
    let (run, writer) = index.slab.run_and_writer(run_id);
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        writer.engine.load(Ordering::Relaxed),
    );
    assert_eq!(block, big, "the recycled content array was taken");
    assert_eq!(
        index.arena.array_capacity(block),
        224,
        "at the class it was freed at"
    );
    assert_eq!(
        engine,
        block + 224 + 1,
        "laid as two arrays, a header word of its own ahead of the twin"
    );
    assert!(
        index.arena.array_capacity(engine) >= index.arena.array_capacity(block),
        "twin {} words, content {}",
        index.arena.array_capacity(engine),
        index.arena.array_capacity(block)
    );
    // Guard words bumped behind the twin: an overflowing append lands here.
    let guard = index
        .arena
        .alloc_array([7; 8].into_iter(), 8)
        .expect("room");
    index
        .apply_stored(w, &blocks[140..], Some(blocks[139].seq_hash), &mut mw)
        .expect("append");
    assert_eq!(run.len(), 200, "appended in place");
    assert_eq!(
        run.block.load(Ordering::Relaxed),
        block,
        "same content array"
    );
    for (slot, word) in index.arena.words(guard, 8).iter().enumerate() {
        assert_eq!(
            word.load(Ordering::Relaxed),
            7,
            "guard word {slot} overwritten"
        );
    }
    for block in &blocks {
        assert!(index.is_held(&mw, block.seq_hash), "{:?}", block.seq_hash);
    }
}

#[test]
fn stores_match_a_run_by_its_engine_chain() {
    let index = ChainIndex::with_max_workers(8);
    let mut reference = ReferenceIndexer::new();
    let chain: Vec<ContentHash> = (0..100).map(|p| content(5, p)).collect();
    let mut forked = chain[..57].to_vec();
    forked.extend((57..100).map(|p| content(6, p)));
    let short = chain[..30].to_vec();
    let longer: Vec<ContentHash> = (0..140).map(|p| content(5, p)).collect();
    let mut early_fork = chain[..1].to_vec();
    early_fork.extend((1..40).map(|p| content(7, p)));
    let mut maps = Vec::new();
    for (name, contents) in [
        ("whole", &chain),
        ("forked", &forked),
        ("short", &short),
        ("longer", &longer),
        ("early", &early_fork),
    ] {
        let worker = index.intern_worker(name).expect("id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks_of(contents), None, &mut map)
            .expect("store");
        reference
            .apply_stored(worker, &blocks_of(contents), None)
            .expect("reference store");
        maps.push((worker, map));
    }
    for query in [&chain, &forked, &short, &longer, &early_fork] {
        let expected: Vec<(u32, u32)> = reference.find_matches(query).into_iter().collect();
        assert_eq!(scores(&index, query), expected);
    }
    assert_eq!(index.debug_blocks(), reference.blocks());
    let (fork_worker, fork_map) = &mut maps[1];
    let more: Vec<ContentHash> = (100..110).map(|p| content(6, p)).collect();
    let mut extended = forked.clone();
    extended.extend(more.iter().copied());
    let blocks = blocks_of(&extended);
    index
        .apply_stored(
            *fork_worker,
            &blocks[100..],
            Some(blocks[99].seq_hash),
            fork_map,
        )
        .expect("extend");
    reference
        .apply_stored(*fork_worker, &blocks[100..], Some(blocks[99].seq_hash))
        .expect("reference extend");
    let expected: Vec<(u32, u32)> = reference.find_matches(&extended).into_iter().collect();
    assert_eq!(scores(&index, &extended), expected);
    let stats = index.stats();
    assert_eq!(stats.engine_conflicts, 0);
    assert_eq!(stats.landing_mismatches, 0);
}

#[test]
fn a_worker_with_other_engine_hashes_matches_by_content() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..50).map(|p| content(8, p)).collect();
    let blocks = blocks_of(&chain);
    let other: Vec<StoredBlock> = blocks
        .iter()
        .map(|block| StoredBlock {
            seq_hash: SequenceHash(block.seq_hash.0 ^ 0x5bd1_e995),
            content_hash: block.content_hash,
        })
        .collect();
    index
        .apply_stored(a, &blocks[..40], None, &mut ma)
        .expect("a");
    index
        .apply_stored(b, &other[..40], None, &mut mb)
        .expect("b");
    assert_eq!(scores(&index, &chain), vec![(a, 40), (b, 40)]);
    assert_eq!(index.stats().engine_conflicts, 40);
    index
        .apply_stored(b, &other[40..], Some(other[39].seq_hash), &mut mb)
        .expect("b extends");
    assert_eq!(scores(&index, &chain), vec![(a, 40), (b, 50)]);
    let tail: Vec<SequenceHash> = other[20..].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(b, &tail, &mut mb);
    assert_eq!(scores(&index, &chain), vec![(a, 40), (b, 20)]);
    for block in &other[20..] {
        assert!(!index.is_held(&mb, block.seq_hash));
    }
    for block in &other[..20] {
        assert!(index.is_held(&mb, block.seq_hash));
    }
    assert_eq!(index.stats().landing_mismatches, 0);
}

#[test]
fn other_content_under_known_engine_hashes_is_counted_and_placed_by_content() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..20).map(|p| content(9, p)).collect();
    let blocks = blocks_of(&chain);
    let mut other = chain[..10].to_vec();
    other.extend((10..20).map(|p| content(10, p)));
    let impostor: Vec<StoredBlock> = blocks_of(&other)
        .into_iter()
        .zip(&blocks)
        .map(|(block, known)| StoredBlock {
            seq_hash: known.seq_hash,
            content_hash: block.content_hash,
        })
        .collect();
    index.apply_stored(a, &blocks, None, &mut ma).expect("a");
    index.apply_stored(b, &impostor, None, &mut mb).expect("b");
    assert_eq!(index.stats().landing_mismatches, 1);
    assert_eq!(scores(&index, &chain), vec![(a, 20), (b, 10)]);
    assert_eq!(scores(&index, &other), vec![(a, 10), (b, 20)]);
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(a, &blocks, None).expect("ref a");
    reference.apply_stored(b, &impostor, None).expect("ref b");
    assert_eq!(index.debug_blocks(), reference.blocks());
    let hashes: Vec<SequenceHash> = impostor.iter().map(|block| block.seq_hash).collect();
    index.apply_removed(b, &hashes, &mut mb);
    assert_eq!(scores(&index, &other), vec![(a, 10)]);
    assert!(mb.is_empty());
}

/// Runs whose pair fits one chunk share one header word (17 words for two 8-word arrays).
#[test]
fn a_run_lays_its_two_hash_arrays_behind_one_header() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(w, &blocks_of(&first), None, &mut map)
        .expect("store");
    let mut fewest = u64::MAX;
    for stream in 10..16 {
        let child = child_of_the_first_run(stream);
        let before = index.arena.used();
        index
            .apply_stored(w, &child, None, &mut map)
            .expect("store");
        fewest = fewest.min(index.arena.used() - before);
        let (run, writer) = index
            .slab
            .run_and_writer(map.get(child[3].seq_hash).expect("mapped").run);
        let (block, engine) = (
            run.block.load(Ordering::Relaxed),
            writer.engine.load(Ordering::Relaxed),
        );
        assert_eq!(
            index.arena.array_capacity(block),
            8,
            "two blocks and their slack take the 8-word floor"
        );
        assert_eq!(engine, block + 8, "no header between the two arrays");
    }
    assert_eq!(fewest, 2 * 8 + 1, "one header word for the two arrays");
}

/// Pairs exceeding `cap_words` fall back to two single-header arrays sharing `block`'s refs.
#[test]
fn a_pair_past_one_allocation_is_laid_as_two_arrays() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(64);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..40).map(|p| content(4, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    let (run, writer) = index
        .slab
        .run_and_writer(map.get(blocks[0].seq_hash).expect("mapped").run);
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        writer.engine.load(Ordering::Relaxed),
    );
    assert_eq!(index.arena.array_capacity(block), 48);
    assert_eq!(index.arena.array_capacity(engine), 48);
    assert_eq!(
        engine,
        block + 48 + 1,
        "a header word of its own ahead of it"
    );
    index.apply_removed(w, &[blocks[20].seq_hash], &mut map);
    assert_eq!(scores(&index, &held), vec![(w, 20)]);
    assert_eq!(index.stats().splits_by_hole, 1);
    assert_eq!(
        index.arena.word(block - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
        2,
        "two runs share the content array"
    );
    assert_eq!(
        index.arena.word(engine - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
        1,
        "and the engine array with it, under the one count"
    );
    index.apply_cleared(w, &mut map);
    let stats = index.stats();
    assert_eq!(stats.runs_live, 0);
    assert_eq!(
        stats.arena_free_bytes,
        stats.arena_bytes - 8,
        "every array and table is back in a free list"
    );
}

/// Two-array release distinguishes layouts even when `block + capacity == 2^32`.
#[test]
fn a_two_array_pair_whose_content_array_ends_the_arena_is_released() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(64);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..50).map(|p| content(4, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks[..40], None, &mut map)
        .expect("store");
    // FIFO free list hands out `last` (ending the arena) for the content array first.
    let low = index
        .arena
        .alloc_array([0; 56].into_iter(), 56)
        .expect("room");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 57) as u64, Ordering::Relaxed);
    let last = index
        .arena
        .alloc_array([0; 56].into_iter(), 56)
        .expect("the arena's last 57 words");
    assert_eq!(
        last as usize + 56,
        WORD_DIR * WORD_CHUNK,
        "it ends the arena"
    );
    index.arena.array_release(last);
    index.arena.array_release(low);
    index
        .apply_stored(w, &blocks[40..], Some(blocks[39].seq_hash), &mut map)
        .expect("ten more blocks move the run to the two freed arrays");
    let (run, writer) = index
        .slab
        .run_and_writer(map.get(blocks[0].seq_hash).expect("mapped").run);
    assert_eq!(
        (
            run.block.load(Ordering::Relaxed),
            writer.engine.load(Ordering::Relaxed),
        ),
        (last, low),
        "two arrays, the content array the arena's last words"
    );
    index.apply_cleared(w, &mut map);
    assert_eq!(index.stats().runs_live, 0);
    assert_eq!(
        index.arena.free_arrays[array_class(56)].len(),
        2,
        "both are back on the list of single arrays"
    );
}

#[test]
fn alloc_pair_respects_the_exact_cap_words_boundary() {
    let mut arena = WordArena::new();
    arena.cap_words = 2 * 16 + 1;
    let sentinel = arena
        .alloc_array([0xDEAD_BEEF_u64; 8].into_iter(), 8)
        .expect("sentinel");
    let (block, engine) = arena
        .alloc_pair(
            (0..16usize).map(|i| i as u64 + 1),
            (0..16usize).map(|i| i as u64 + 101),
            16,
        )
        .expect("exact-fit pair");
    assert_eq!(arena.array_capacity(block), 16);
    assert_eq!(engine, block + 16, "exact fit uses one header");
    assert_eq!(
        arena.word(block - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
        1
    );
    assert_eq!(
        arena.word(sentinel + 7).load(Ordering::Relaxed),
        0xDEAD_BEEF_u64,
        "preceding allocation untouched"
    );
    arena.pair_release(block, engine);
    assert_eq!(arena.free_words(), 2 * 16 + 1);

    let mut tight = WordArena::new();
    tight.cap_words = 2 * 16;
    let (fb_block, fb_engine) = tight
        .alloc_pair(
            (0..16usize).map(|i| i as u64 + 1),
            (0..16usize).map(|i| i as u64 + 101),
            16,
        )
        .expect("one-word-short fallback");
    assert_eq!(tight.array_capacity(fb_block), 16);
    assert_eq!(tight.array_capacity(fb_engine), 16);
    assert_eq!(
        fb_engine,
        fb_block + 16 + 1,
        "one word past cap falls back to two arrays"
    );
}

#[test]
fn alloc_pair_recycles_within_array_fit_span_and_not_beyond() {
    let arena = WordArena::new();
    let span_cap = class_capacity(ARRAY_FIT_SPAN);
    let (freed_block, freed_engine) = arena
        .alloc_pair(
            (0..span_cap).map(|i| i as u64 + 1),
            (0..span_cap).map(|i| i as u64 + 101),
            span_cap,
        )
        .expect("span pair");
    arena.pair_release(freed_block, freed_engine);
    assert_eq!(arena.free_words(), 2 * span_cap + 1);
    let (recycled_block, recycled_engine) = arena
        .alloc_pair(
            (0..4usize).map(|i| i as u64 + 201),
            (0..4usize).map(|i| i as u64 + 301),
            8,
        )
        .expect("recycled from wanted + ARRAY_FIT_SPAN");
    assert_eq!(
        (recycled_block, recycled_engine),
        (freed_block, freed_engine)
    );
    assert_eq!(arena.array_capacity(recycled_block), span_cap);
    assert_eq!(arena.free_words(), 0);

    let too_big_cap = class_capacity(2 + ARRAY_FIT_SPAN + 1);
    let (big_block, big_engine) = arena
        .alloc_pair(
            (0..too_big_cap).map(|i| i as u64 + 1),
            (0..too_big_cap).map(|i| i as u64 + 101),
            too_big_cap,
        )
        .expect("oversized pair");
    arena.pair_release(big_block, big_engine);
    let wanted_cap = class_capacity(2);
    let (fresh_block, fresh_engine) = arena
        .alloc_pair(
            (0..wanted_cap).map(|i| i as u64 + 1),
            (0..wanted_cap).map(|i| i as u64 + 101),
            wanted_cap,
        )
        .expect("fresh pair");
    assert_ne!(
        fresh_block, big_block,
        "pair past ARRAY_FIT_SPAN not reused"
    );
    assert_eq!(arena.array_capacity(fresh_block), wanted_cap);
    assert_eq!(fresh_engine, fresh_block + wanted_cap as u32);
    assert_eq!(arena.free_words(), 2 * too_big_cap + 1);
}

#[test]
fn pair_release_returns_two_array_fallback_blocks_at_their_headers() {
    let mut arena = WordArena::new();
    arena.cap_words = 64;
    let sentinel = arena
        .alloc_array([0xA5A5_u64; 8].into_iter(), 8)
        .expect("sentinel");
    let (block, engine) = arena
        .alloc_pair(
            (0..40usize).map(|i| i as u64 + 1),
            (0..40usize).map(|i| i as u64 + 101),
            48,
        )
        .expect("fallback pair");
    assert!(
        block > 4,
        "block index distinguishes block - 1 from block / 1"
    );
    assert_eq!(engine, block + 48 + 1);
    arena.pair_release(block, engine);
    assert_eq!(arena.free_arrays[array_class(48)].len(), 2);
    let (reused_block, reused_engine) = arena
        .alloc_pair(
            (0..40usize).map(|i| i as u64 + 501),
            (0..40usize).map(|i| i as u64 + 601),
            48,
        )
        .expect("reused fallback pair");
    assert_eq!(
        reused_block, block,
        "content array popped at its own header"
    );
    assert_eq!(
        reused_engine, engine,
        "engine array popped at its own header"
    );
    assert_eq!(arena.array_capacity(reused_block), 48);
    assert_eq!(arena.array_capacity(reused_engine), 48);
    assert_eq!(arena.word(sentinel + 7).load(Ordering::Relaxed), 0xA5A5_u64);
}

/// Every fitting class packs `[used:20 | class:8 | refs:36]` into one header word without
/// field overflow, frees `cap + 1` words, and grows cleanly past exact capacity or mid-array.
#[test]
fn a_packed_array_header_holds_every_class_without_field_overflow() {
    let mut arena = WordArena::new();
    let mut largest = 0usize;
    for class in 0..ARRAY_CLASSES {
        let cap = class_capacity(class);
        if cap < WORD_CHUNK {
            largest = cap;
            assert!(arena.array_fits(cap), "class {class} ({cap}) fits");
            let data = arena
                .alloc_array(std::iter::empty(), cap)
                .expect("fitting class allocates");
            assert_eq!(arena.array_capacity(data), cap, "class {class} capacity");
            assert_eq!(
                arena.word(data - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
                1,
                "class {class} starts at one reference"
            );
            let free_before = arena.free_words();
            arena.array_retain(data);
            assert_eq!(arena.array_capacity(data), cap);
            assert_eq!(
                arena.word(data - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
                2
            );
            arena.array_release(data);
            assert_eq!(arena.free_words(), free_before);
            arena.array_release(data);
            assert_eq!(arena.free_words() - free_before, cap + 1);
            let reused = arena
                .alloc_array(std::iter::empty(), cap)
                .expect("reused class allocates");
            assert_eq!(reused, data, "class {class} pops at its own header");
            arena.array_release(reused);
        } else {
            assert!(!arena.array_fits(cap), "class {class} ({cap}) has no room");
        }
    }
    assert_eq!(largest, 917_504, "largest fitting array stands");
    assert!(!arena.array_fits(largest + 1));
    assert_eq!(class_capacity(ARRAY_CLASSES), WORD_CHUNK);
    arena.cap_words = 17;
    assert!(arena.array_fits(16));
    arena.cap_words = 16;
    assert!(!arena.array_fits(16));
    arena.cap_words = WORD_CHUNK;

    for full_cap in [class_capacity(ARRAY_CLASSES - 3), largest] {
        let full = arena
            .alloc_array((0..full_cap).map(|i| i as u64), full_cap)
            .expect("large array allocates");
        assert_eq!(arena.array_capacity(full), full_cap);
        assert_eq!(
            arena.word(full - 1).load(Ordering::Relaxed) & ARRAY_USED_MASK,
            full_cap as u64
        );
        assert_eq!(
            arena.word(full - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
            1
        );
        arena.array_retain(full);
        assert_eq!(arena.array_capacity(full), full_cap);
        assert_eq!(
            arena.word(full - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
            2
        );
        let free_before = arena.free_words();
        arena.array_release(full);
        assert_eq!(arena.free_words(), free_before);
        assert_eq!(arena.array_capacity(full), full_cap);
        arena.array_release(full);
        assert_eq!(arena.free_words() - free_before, full_cap + 1);
    }

    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..10).map(|p| content(51, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks[..4], None, &mut map)
        .expect("prompt");
    let run_id = map.get(blocks[0].seq_hash).expect("mapped").run;
    let initial_block = index.slab.run(run_id).block.load(Ordering::Relaxed);
    assert_eq!(index.arena.array_capacity(initial_block), 8);
    for b in 4..8 {
        index
            .apply_stored(w, &blocks[b..b + 1], Some(blocks[b - 1].seq_hash), &mut map)
            .expect("in-place append");
        assert_eq!(
            index.slab.run(run_id).block.load(Ordering::Relaxed),
            initial_block,
            "append {b} stays in place"
        );
        assert_eq!(index.arena.array_capacity(initial_block), 8);
    }
    assert_eq!(
        index.arena.word(initial_block - 1).load(Ordering::Relaxed) & ARRAY_USED_MASK,
        8
    );
    index
        .apply_stored(w, &blocks[8..9], Some(blocks[7].seq_hash), &mut map)
        .expect("growth past capacity");
    let grown_block = index.slab.run(run_id).block.load(Ordering::Relaxed);
    assert_ne!(grown_block, initial_block);
    assert_eq!(index.arena.array_capacity(grown_block), 12);
    assert_eq!(scores(&index, &held), vec![(w, 9)]);

    // An interior leaf (`base + len < used`) must grow instead of appending at `end < used`.
    let w2 = index.intern_worker("w2").expect("id");
    let mut map2 = ChainBlockMap::default();
    let shared: Vec<ContentHash> = (0..8).map(|p| content(52, p)).collect();
    let shared_blocks = blocks_of(&shared);
    index
        .apply_stored(w, &shared_blocks, None, &mut map)
        .expect("w chain");
    index.apply_removed(w, &[shared_blocks[4].seq_hash], &mut map);
    index.apply_removed(
        w,
        &[
            shared_blocks[5].seq_hash,
            shared_blocks[6].seq_hash,
            shared_blocks[7].seq_hash,
        ],
        &mut map,
    );
    index
        .apply_stored(w2, &shared_blocks[..5], None, &mut map2)
        .expect("w2 prefix");
    index.apply_removed(
        w,
        &[
            shared_blocks[0].seq_hash,
            shared_blocks[1].seq_hash,
            shared_blocks[2].seq_hash,
            shared_blocks[3].seq_hash,
        ],
        &mut map,
    );
    index.apply_removed(w2, &[shared_blocks[1].seq_hash], &mut map2);
    let prefix_run = map2.get(shared_blocks[4].seq_hash).expect("prefix").run;
    let shared_block = index.slab.run(prefix_run).block.load(Ordering::Relaxed);
    assert_eq!(
        index.arena.word(shared_block - 1).load(Ordering::Relaxed) & ARRAY_USED_MASK,
        8
    );
    let ext = StoredBlock {
        seq_hash: SequenceHash(530_005),
        content_hash: content(53, 5),
    };
    index
        .apply_stored(w2, &[ext], Some(shared_blocks[4].seq_hash), &mut map2)
        .expect("interior leaf append");
    let ext_run = map2.get(ext.seq_hash).expect("ext").run;
    assert_eq!(
        index.slab.run(ext_run).len(),
        4,
        "interior leaf entered append rather than adding a child"
    );
    assert_ne!(
        index.slab.run(ext_run).block.load(Ordering::Relaxed),
        shared_block,
        "interior leaf moves to a fresh pair rather than overwriting past end"
    );
    assert_eq!(scores(&index, &shared[..5]), vec![(w2, 1)]);
}

/// Concurrent hole splits raise `refs` in the packed header while the trailing suffix appends in
/// place via `fetch_add`, keeping the array in place, answers exact, and all words reclaimed.
#[test]
fn concurrent_splits_do_not_drop_an_in_place_append() {
    for round in 0..8u64 {
        let index = ChainIndex::with_max_workers(8);
        let a = index.intern_worker("a").expect("id");
        let b = index.intern_worker("b").expect("id");
        let mut map_a = ChainBlockMap::default();
        let mut map_b = ChainBlockMap::default();
        let mut reference = ReferenceIndexer::new();

        let main_chain: Vec<ContentHash> =
            (0..160).map(|p| content(1000 + round * 100, p)).collect();
        let main_blocks = blocks_of(&main_chain);
        index
            .apply_stored(a, &main_blocks[..128], None, &mut map_a)
            .expect("store");
        reference
            .apply_stored(a, &main_blocks[..128], None)
            .expect("ref store");
        index.apply_removed(a, &[main_blocks[63].seq_hash], &mut map_a);
        reference.apply_removed(a, &[main_blocks[63].seq_hash]);
        let prefix_hashes: Vec<SequenceHash> =
            main_blocks[..63].iter().map(|blk| blk.seq_hash).collect();
        index
            .apply_stored(b, &main_blocks[..63], None, &mut map_b)
            .expect("b prefix store");
        index.apply_removed(a, &prefix_hashes, &mut map_a);
        reference.apply_removed(a, &prefix_hashes);

        let suffix_run = map_a.get(main_blocks[127].seq_hash).expect("suffix").run;
        let shared_block = index.slab.run(suffix_run).block.load(Ordering::Relaxed);
        assert_eq!(index.arena.array_capacity(shared_block), 160);
        assert_eq!(
            index.arena.word(shared_block - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
            2
        );

        let odds: Vec<SequenceHash> = (1..63)
            .step_by(2)
            .map(|i| main_blocks[i].seq_hash)
            .collect();
        let evens: Vec<SequenceHash> = (0..63)
            .step_by(2)
            .map(|i| main_blocks[i].seq_hash)
            .collect();

        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let index_ref = &index;
            let barrier_ref = &barrier;
            let odds_ref = &odds;
            let evens_ref = &evens;
            let map_b_ref = &mut map_b;
            let t_b = scope.spawn(move || {
                barrier_ref.wait();
                for &hash in odds_ref {
                    index_ref.apply_removed(b, &[hash], map_b_ref);
                }
                for &hash in evens_ref {
                    index_ref.apply_removed(b, &[hash], map_b_ref);
                }
            });

            barrier.wait();
            for pos in 128..160 {
                index
                    .apply_stored(
                        a,
                        &main_blocks[pos..pos + 1],
                        Some(main_blocks[pos - 1].seq_hash),
                        &mut map_a,
                    )
                    .expect("in-place append");
                assert_eq!(
                    index.slab.run(suffix_run).block.load(Ordering::Relaxed),
                    shared_block,
                    "round {round} pos {pos}: concurrent refs updates must not move the array"
                );
            }
            t_b.join().expect("worker b");
        });

        for pos in 128..160 {
            reference
                .apply_stored(
                    a,
                    &main_blocks[pos..pos + 1],
                    Some(main_blocks[pos - 1].seq_hash),
                )
                .expect("ref append");
        }
        assert!(map_b.is_empty());
        assert_eq!(index.stats().splits_by_hole, 1 + odds.len());
        assert_eq!(
            index.arena.word(shared_block - 1).load(Ordering::Relaxed) >> ARRAY_REF_SHIFT,
            2 + odds.len() as u64
        );
        assert_eq!(index.debug_blocks(), reference.blocks());
        assert_eq!(
            scores(&index, &main_chain[64..]),
            reference
                .find_matches(&main_chain[64..])
                .into_iter()
                .collect::<Vec<_>>()
        );
        index.apply_cleared(a, &mut map_a);
        let stats = index.stats();
        assert_eq!(stats.runs_live, 0);
        assert_eq!(stats.arena_free_bytes, stats.arena_bytes - 8);
    }
}

/// The race the release harness caught: a split of the parent between a store walk's plan
/// and its lock-free claim must make the insert give up, not link the child after the new
/// end. Replayed deterministically: plan (take the version), split, then try the insert.
#[test]
fn a_child_insert_planned_before_a_split_gives_up() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..10).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    let parent = mw.get(blocks[9].seq_hash).expect("mapped").run;
    let (_, planned) = index.slab.run(parent).snapshot();
    let hole: Vec<SequenceHash> = blocks[3..5].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(w, &hole, &mut mw);
    assert_eq!(index.slab.run(parent).len(), 5);
    let contents = [content(3, 0).0, content(3, 1).0];
    let block = index
        .arena
        .alloc_array(contents.iter().copied(), capacity_for(2))
        .expect("room");
    let engine = index
        .arena
        .alloc_array([30, 31].into_iter(), index.arena.array_capacity(block))
        .expect("room");
    let child = index
        .slab
        .alloc(
            0,
            parent,
            Window {
                block,
                base: 0,
                engine,
                len: 2,
                children: NONE,
                partials: NONE,
                forwards: NONE,
            },
        )
        .expect("room");
    set(index.slab.coverage(child), w);
    assert!(matches!(
        index.insert_child(parent, child, 10, contents[0], planned),
        Claim::Changed
    ));
    index.discard_run(child, w);
    let mut longer = held.clone();
    longer.extend([content(3, 0), content(3, 1)]);
    let longer_blocks = blocks_of(&longer);
    index
        .apply_stored(w, &longer_blocks[10..], Some(blocks[9].seq_hash), &mut mw)
        .expect("extend");
    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(w, &blocks, None).expect("ref w");
    reference.apply_removed(w, &hole);
    reference
        .apply_stored(w, &longer_blocks[10..], Some(blocks[9].seq_hash))
        .expect("ref extend");
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(scores(&index, &longer), vec![(w, 3)]);
}

#[test]
fn a_lookup_follows_a_prefix_holder_past_the_cut_of_a_split_in_progress() {
    let index = ChainIndex::with_max_workers(8);
    let first = index.intern_worker("first").expect("id");
    let leaver = index.intern_worker("leaver").expect("id");
    let (mut first_map, mut leaver_map) = (ChainBlockMap::default(), ChainBlockMap::default());
    let run: Vec<ContentHash> = (0..10).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&run);
    index
        .apply_stored(first, &blocks, None, &mut first_map)
        .expect("first");
    let mut left = run[..4].to_vec();
    left.extend((0..6).map(|p| content(2, p)));
    index
        .apply_stored(leaver, &blocks_of(&left), None, &mut leaver_map)
        .expect("leaver");
    let told = vec![(first, 4), (leaver, 10)];
    assert_eq!(scores(&index, &left), told);
    let cut = first_map.get(blocks[0].seq_hash).expect("mapped").run;
    let cut = index.slab.run(cut);
    cut.begin_update();
    cut.len.store(4, Ordering::Relaxed);
    cut.end_update();
    assert_eq!(scores(&index, &left), told, "beside the cut");
    assert_eq!(deepest(&index, &left, &EVERY, 1, 1).0, vec![(leaver, 10)]);
}

/// An intern holds a name-map shard and then the registry; a release must not hold the registry
/// while it takes a shard, or the two deadlock.
#[test]
fn worker_slots_churn_from_many_threads_without_deadlock() {
    let index = ChainIndex::with_max_workers(64);
    std::thread::scope(|scope| {
        for thread in 0..8u32 {
            let index = &index;
            scope.spawn(move || {
                for round in 0..2_000u32 {
                    let name = format!("t{thread}-r{}", round % 5);
                    let id = index.intern_worker(&name).expect("slot");
                    let mut map = ChainBlockMap::default();
                    let held: Vec<ContentHash> =
                        (0..3).map(|p| content(u64::from(id) + 1, p)).collect();
                    index
                        .apply_stored(id, &blocks_of(&held), None, &mut map)
                        .expect("store");
                    index.remove_worker(id, map);
                }
            });
        }
    });
    assert_eq!(index.current_size(), 0);
    assert_eq!(
        index.intern_worker("after"),
        Ok(index.intern_worker("after").expect("slot"))
    );
}

#[test]
fn parent_errors_match_the_positional_indexer() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..3).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    assert!(matches!(
        index.apply_stored(w, &blocks[1..], Some(blocks[0].seq_hash), &mut map),
        Err(ApplyError::WorkerNotTracked)
    ));
    index
        .apply_stored(w, &blocks[..1], None, &mut map)
        .expect("store");
    assert!(matches!(
        index.apply_stored(w, &blocks[2..], Some(blocks[1].seq_hash), &mut map),
        Err(ApplyError::ParentBlockNotFound)
    ));
}

#[test]
fn worker_slots_are_bounded_and_reused_after_removal() {
    let index = ChainIndex::with_max_workers(2);
    assert_eq!(index.intern_worker("a"), Ok(0));
    assert_eq!(index.intern_worker("b"), Ok(1));
    assert_eq!(index.intern_worker("a"), Ok(0));
    assert_eq!(index.intern_worker("c"), Err(WorkerIdExhausted));
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(0, &blocks_of(&held), None, &mut map)
        .expect("store");
    index.remove_worker(0, map);
    assert_eq!(index.worker_id("a"), None);
    assert_eq!(
        index.intern_worker("c"),
        Ok(0),
        "the freed slot is handed out again"
    );
    assert_eq!(
        scores(&index, &held),
        vec![],
        "nothing of the old holder survives"
    );
    assert_eq!(index.intern_worker("a"), Err(WorkerIdExhausted));
}

#[test]
fn the_reuse_count_moves_where_a_freed_id_is_interned() {
    let index = ChainIndex::new();
    let a = index.intern_worker("a").expect("id");
    index.intern_worker("b").expect("id");
    assert_eq!(index.ids_reused(), 0, "fresh ids");
    index.remove_worker(a, ChainBlockMap::default());
    assert_eq!(index.ids_reused(), 0, "a removal alone");
    assert_eq!(index.intern_worker("c"), Ok(a), "the freed id");
    assert_eq!(index.ids_reused(), 1);
}

const EVERY: [u64; MAX_WORDS] = [u64::MAX; MAX_WORDS];

fn deepest(
    index: &ChainIndex,
    query: &[ContentHash],
    within: &[u64],
    cap: usize,
    seed: u64,
) -> (Vec<(u32, u32)>, u32) {
    let (mut state, mut asked) = (seed, 0u32);
    let mut kept = vec![(u32::MAX, u32::MAX)];
    index.deepest_into(
        query,
        |content| content.0,
        within,
        cap,
        |under| {
            assert!(under >= 2, "asked to pick one of {under}");
            asked += 1;
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % u64::from(under)) as u32
        },
        &mut kept,
    );
    kept.sort_unstable();
    (kept, asked)
}

fn fleet(count: u32, len: usize, held: impl Fn(u32) -> usize) -> (ChainIndex, Vec<ContentHash>) {
    let index = ChainIndex::with_max_workers(1024);
    let chain: Vec<ContentHash> = (0..len).map(|p| content(9, p)).collect();
    let blocks = blocks_of(&chain);
    for worker in 0..count {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    for worker in (0..count).rev() {
        index
            .apply_stored(
                worker,
                &blocks[..held(worker)],
                None,
                &mut ChainBlockMap::default(),
            )
            .expect("store");
    }
    (index, chain)
}

#[test]
fn the_deepest_read_is_the_lookup_cut_at_the_cap_from_the_deepest_score() {
    let (index, chain) = fleet(64, 64, |worker| worker as usize + 1);
    let all = scores(&index, &chain);
    assert_eq!(all.len(), 64);
    for cap in [1usize, 2, 5, 16, 63, 64, 100, 1024] {
        let (kept, asked) = deepest(&index, &chain, &EVERY, cap, 7);
        assert_eq!(kept, all[64usize.saturating_sub(cap)..], "cap {cap}");
        assert_eq!(asked, 0, "cap {cap}: nothing ties");
    }
    let mut forked = chain[..10].to_vec();
    forked.push(content(8, 0));
    assert_eq!(
        deepest(&index, &forked, &EVERY, 1024, 7).0,
        scores(&index, &forked)
    );
    assert_eq!(deepest(&index, &[content(8, 1)], &EVERY, 16, 7).0, vec![]);
    assert_eq!(deepest(&index, &[], &EVERY, 16, 7).0, vec![]);
    assert_eq!(deepest(&index, &chain, &EVERY, 0, 7).0, vec![]);
}

#[test]
fn a_score_the_cap_cuts_is_drawn_by_position_each_worker_as_likely() {
    let (index, chain) = fleet(600, 8, |_| 8);
    let mut picked = vec![0u32; 600];
    for seed in 0..2_000u64 {
        let (kept, asked) = deepest(&index, &chain, &EVERY, 16, seed);
        assert_eq!((kept.len(), asked), (16, 16), "seed {seed}");
        assert!(
            kept.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "{kept:?}"
        );
        for (worker, score) in kept {
            assert_eq!(score, 8);
            picked[worker as usize] += 1;
        }
    }
    let (least, most) = (picked.iter().min(), picked.iter().max());
    assert!(
        least >= Some(&25) && most <= Some(&90),
        "{least:?} to {most:?}"
    );
}

#[test]
fn a_single_word_cut_score_is_drawn_by_position_each_worker_as_likely() {
    let (index, chain) = fleet(64, 8, |_| 8);
    for cap in [3usize, 16] {
        let mut kept = Vec::new();
        index.deepest_into(&chain, |h| h.0, &EVERY, cap, |_| 0, &mut kept);
        let ids: Vec<u32> = kept.iter().map(|&(w, _)| w).collect();
        assert_eq!(ids, (0..cap as u32).collect::<Vec<_>>());
    }
    for cap in [3usize, 16] {
        let mut picked = [0u32; 64];
        for seed in 0..2_000u64 {
            let (kept, asked) = deepest(&index, &chain, &EVERY, cap, seed);
            assert_eq!(
                (kept.len(), asked),
                (cap, cap as u32),
                "cap {cap} seed {seed}"
            );
            assert!(
                kept.windows(2).all(|pair| pair[0].0 < pair[1].0),
                "{kept:?}"
            );
            for (worker, score) in kept {
                assert_eq!(score, 8);
                picked[worker as usize] += 1;
            }
        }
        let expected = 2_000 * cap / 64;
        let low = (expected / 2) as u32;
        let high = (expected * 3 / 2 + 20) as u32;
        let (least, most) = (picked.iter().min(), picked.iter().max());
        assert!(
            least >= Some(&low) && most <= Some(&high),
            "cap {cap}: {least:?} to {most:?} (expected ~{expected})"
        );
    }
}

#[test]
fn select_matches_linear_scan() {
    fn reference(mut word: u64, nth: u32) -> u32 {
        for _ in 0..nth {
            word &= word - 1;
        }
        word.trailing_zeros()
    }
    let mut words = vec![
        1u64,
        1u64 << 63,
        u64::MAX,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0101_0101_0101_0101,
        0x8080_8080_8080_8080,
        0xFFFF_0000_0000_FFFF,
        0x0000_FFFF_FFFF_0000,
    ];
    for bit in 0..64u32 {
        words.push(1u64 << bit);
        words.push(u64::MAX ^ (1u64 << bit));
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..512 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        if state != 0 {
            words.push(state);
        }
    }
    for word in words {
        for nth in 0..word.count_ones() {
            assert_eq!(
                walk::select(word, nth),
                reference(word, nth),
                "word={word:#018x} nth={nth}"
            );
        }
    }
}

#[test]
fn the_deeper_scores_are_kept_whole_above_the_score_the_cap_cuts() {
    let deep = [7u32, 40, 93];
    let (index, chain) = fleet(
        100,
        16,
        |worker| if deep.contains(&worker) { 16 } else { 8 },
    );
    for seed in 0..50u64 {
        let (kept, asked) = deepest(&index, &chain, &EVERY, 8, seed);
        let deeper: Vec<u32> = kept
            .iter()
            .filter(|kept| kept.1 == 16)
            .map(|kept| kept.0)
            .collect();
        assert_eq!(
            (deeper.as_slice(), kept.len(), asked),
            (&deep[..], 8, 5),
            "seed {seed}"
        );
        assert!(kept.iter().all(|kept| kept.1 == 16 || kept.1 == 8));
        let (kept, asked) = deepest(&index, &chain, &EVERY, 3, seed);
        assert_eq!(
            (kept, asked),
            (deep.map(|worker| (worker, 16)).to_vec(), 0),
            "seed {seed}"
        );
        let (kept, asked) = deepest(&index, &chain, &EVERY, 2, seed);
        assert_eq!((kept.len(), asked), (2, 2), "seed {seed}");
        assert!(kept
            .iter()
            .all(|kept| deep.contains(&kept.0) && kept.1 == 16));
    }
}

#[test]
fn single_workers_of_one_score_are_drawn_each_as_likely() {
    let (index, chain) = fleet(13, 24, |worker| if worker == 12 { 24 } else { 10 });
    assert_eq!(
        index.stats().runs_live,
        1,
        "the twelve end inside the one run"
    );
    let mut picked = [0u32; 12];
    for seed in 0..2_400u64 {
        let (kept, _) = deepest(&index, &chain, &EVERY, 4, seed);
        assert_eq!(kept.len(), 4, "seed {seed}");
        assert_eq!(kept.last(), Some(&(12, 24)), "seed {seed}");
        for &(worker, score) in &kept[..3] {
            assert_eq!(score, 10);
            picked[worker as usize] += 1;
        }
    }
    assert!(
        picked.iter().all(|count| (480..=720).contains(count)),
        "{picked:?}"
    );
    let (kept, _) = deepest(&index, &chain, &[0x0fff], 4, 1);
    assert_eq!(kept.len(), 4);
    assert!(kept.iter().all(|kept| kept.0 < 12 && kept.1 == 10));
}

#[test]
fn the_deepest_read_keeps_only_the_workers_its_caller_names() {
    let (index, chain) = fleet(64, 64, |worker| worker as usize + 1);
    let (kept, asked) = deepest(&index, &chain, &[(1u64 << 54) - 1], 16, 3);
    let under: Vec<(u32, u32)> = (38u32..54).map(|worker| (worker, worker + 1)).collect();
    assert_eq!((kept, asked), (under, 0));
    let (index, chain) = fleet(200, 8, |_| 8);
    let evens = [0x5555_5555_5555_5555u64; 2];
    for seed in 0..20u64 {
        let (kept, _) = deepest(&index, &chain, &evens, 16, seed);
        assert_eq!(kept.len(), 16);
        assert!(
            kept.iter().all(|kept| kept.0 % 2 == 0 && kept.0 < 128),
            "seed {seed}: {kept:?}"
        );
    }
    assert_eq!(deepest(&index, &chain, &[], 16, 1).0, vec![]);
}

fn slab_chunk_bytes(words: usize) -> usize {
    RUN_CHUNK * (size_of::<Run>() + size_of::<RunWriter>() + words * size_of::<AtomicU64>())
        + size_of::<OnceLock<Box<[AtomicU64]>>>()
}

#[test]
fn a_run_header_is_48_bytes() {
    assert_eq!(size_of::<Run>(), 32);
    assert_eq!(size_of::<RunWriter>(), 16);
    assert_eq!(size_of::<Run>() + size_of::<RunWriter>(), 48);
    let index = ChainIndex::new();
    let worker = index.intern_worker("w0").expect("id");
    let mut map = ChainBlockMap::default();
    index
        .apply_stored(worker, &blocks_of(&[content(43, 0)]), None, &mut map)
        .expect("stored");
    assert_eq!(index.stats().slab_bytes, 1024 * 56 + 24);
}

#[test]
fn split_run_and_writer_arrays_index_across_chunks_and_dir_blocks() {
    assert!(align_of::<RunArrays>() >= 64);
    assert_eq!(size_of::<RunArrays>(), RUN_CHUNK * 48);
    assert_eq!(size_of::<RunChunk>(), 4 * size_of::<usize>());

    let slab = RunSlab::new(4);
    let dir_block = slab.first.len();
    let ids = [
        0u32,
        1,
        (RUN_CHUNK - 1) as u32,
        (RUN_CHUNK + 5) as u32,
        ((dir_block + 2) * RUN_CHUNK + 7) as u32,
        ((2 * dir_block + 3) * RUN_CHUNK + 11) as u32,
    ];
    for (idx, &id) in ids.iter().enumerate() {
        let (run, writer) = slab.run_and_writer(id);
        let (run_cov, writer_cov, cov) = slab.run_writer_and_coverage(id);
        let (run_only_cov, _) = slab.run_and_coverage(id);
        assert!(std::ptr::eq(&*run, &*slab.run(id)));
        assert!(std::ptr::eq(writer, slab.writer(id)));
        assert!(std::ptr::eq(&*run, &*run_cov));
        assert!(std::ptr::eq(writer, writer_cov));
        assert!(std::ptr::eq(&*run, &*run_only_cov));
        let arrays_addr =
            std::ptr::from_ref(&*slab.chunk((id as usize) >> RUN_CHUNK_BITS).arrays) as usize;
        assert_eq!(arrays_addr % 64, 0);
        let run_addr = std::ptr::from_ref(&*run) as usize;
        let writer_addr = std::ptr::from_ref(writer) as usize;
        assert_eq!(run_addr % size_of::<Run>(), 0);
        assert!(run_addr % 64 + size_of::<Run>() <= 64);
        assert!(run_addr.abs_diff(writer_addr) >= RUN_CHUNK * size_of::<RunWriter>());

        let marker = (idx as u32) + 10;
        let window = Window {
            block: marker,
            base: marker + 1,
            engine: marker + 2,
            len: marker + 3,
            children: marker + 4,
            partials: marker + 5,
            forwards: marker + 6,
        };
        run.reincarnate(writer, idx + 1, marker + 7, window, || {});
        set(cov, (idx as u32) * 3);
    }

    assert_eq!(slab.chunk_bytes(), 4 * slab_chunk_bytes(1));
    for (idx, &id) in ids.iter().enumerate() {
        let marker = (idx as u32) + 10;
        let (run, writer, cov) = slab.run_writer_and_coverage(id);
        assert_eq!(run.generation(), 1);
        assert_eq!(run.start(), idx + 1);
        assert_eq!(writer.parent.load(Ordering::Relaxed), marker + 7);
        let (read_w, v1) = run.snapshot();
        let (full_w, v2) = run.snapshot_full(writer);
        assert_eq!(v1.0, v2.0);
        assert_eq!(
            (
                read_w.block,
                read_w.base,
                read_w.len,
                read_w.children,
                read_w.partials
            ),
            (marker, marker + 1, marker + 3, marker + 4, marker + 5)
        );
        assert_eq!(
            (full_w.block, full_w.engine, full_w.forwards),
            (marker, marker + 2, marker + 6)
        );
        assert!(has(cov, (idx as u32) * 3));
    }

    slab.live_words.store(2, Ordering::Release);
    let _ = slab.chunk(dir_block + 5);
    assert_eq!(
        slab.chunk_bytes(),
        4 * slab_chunk_bytes(1) + slab_chunk_bytes(2)
    );
    slab.live_words.store(8, Ordering::Release);
    let _ = slab.chunk(dir_block + 6);
    assert_eq!(
        slab.chunk_bytes(),
        4 * slab_chunk_bytes(1) + slab_chunk_bytes(2) + slab_chunk_bytes(4)
    );
}

#[test]
fn run_writer_wait_inflight_blocks_until_drained() {
    use std::sync::atomic::AtomicBool;
    let writer = RunWriter::blank();
    writer.inflight.store(1, Ordering::SeqCst);
    let entered = AtomicBool::new(false);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            entered.store(true, Ordering::Release);
            writer.wait_inflight();
            done.store(true, Ordering::Release);
        });
        while !entered.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        for _ in 0..64 {
            assert!(!done.load(Ordering::Acquire));
            std::thread::yield_now();
        }
        writer.inflight.store(0, Ordering::SeqCst);
    });
    assert!(done.load(Ordering::Acquire));
}

#[test]
fn a_fleet_within_one_word_holds_one_coverage_word_a_run() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let held: Vec<ContentHash> = (0..4).map(|p| content(41, p)).collect();
    let blocks = blocks_of(&held);
    for name in 0..8 {
        let worker = index.intern_worker(&format!("w{name}")).expect("id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks, None, &mut map)
            .expect("stored");
    }
    let stats = index.stats();
    assert_eq!(stats.slab_bytes, slab_chunk_bytes(1));
    assert_eq!(stats.arena_chunk_bytes, index.arena.chunk_bytes());
    assert!(stats.arena_chunk_bytes > 0);
    assert_eq!(
        stats.header_bytes,
        stats.runs_allocated * (size_of::<Run>() + size_of::<RunWriter>() + size_of::<AtomicU64>())
    );
    let mut holders = scores(&index, &held);
    holders.sort_unstable();
    assert_eq!(holders, (0..8u32).map(|w| (w, 4)).collect::<Vec<_>>());
}

#[test]
fn the_sixty_fifth_worker_reads_and_writes_right() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let held: Vec<ContentHash> = (0..4).map(|p| content(42, p)).collect();
    let blocks = blocks_of(&held);
    let mut maps = Vec::new();
    for name in 0..65 {
        let worker = index.intern_worker(&format!("w{name}")).expect("id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks, None, &mut map)
            .expect("stored");
        if name == 63 {
            assert_eq!(index.stats().slab_bytes, slab_chunk_bytes(1));
        }
        maps.push((worker, map));
    }
    assert_eq!(index.stats().slab_bytes, slab_chunk_bytes(MAX_WORDS));
    let mut holders = scores(&index, &held);
    holders.sort_unstable();
    assert_eq!(holders, (0..65u32).map(|w| (w, 4)).collect::<Vec<_>>());
    let (last, map) = maps.pop().expect("the 65th");
    assert_eq!(last, 64);
    index.remove_worker(last, map);
    let mut holders = scores(&index, &held);
    holders.sort_unstable();
    assert_eq!(holders, (0..64u32).map(|w| (w, 4)).collect::<Vec<_>>());
}

#[test]
fn a_split_and_a_store_read_a_holder_of_a_further_word() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let near = index.intern_worker("w0").expect("id");
    for name in 1..64 {
        index.intern_worker(&format!("w{name}")).expect("id");
    }
    let far = index.intern_worker("w64").expect("id");
    assert_eq!((near, far), (0, 64));
    let (mut near_map, mut far_map) = (ChainBlockMap::default(), ChainBlockMap::default());
    let held: Vec<ContentHash> = (0..10).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(far, &blocks[..6], None, &mut far_map)
        .expect("store far");
    index
        .apply_stored(far, &blocks[6..8], Some(blocks[5].seq_hash), &mut far_map)
        .expect("grow far");
    assert_eq!(
        index.stats().runs_live,
        1,
        "the far worker grows its own leaf"
    );
    index.apply_removed(far, &[blocks[2].seq_hash], &mut far_map);
    assert_eq!(scores(&index, &held), vec![(far, 2)]);
    assert_eq!(index.entry_count(), 7, "the hole takes one block");
    index
        .apply_stored(far, &blocks[2..3], Some(blocks[1].seq_hash), &mut far_map)
        .expect("heal");
    assert_eq!(scores(&index, &held), vec![(far, 8)]);
    assert_eq!(index.entry_count(), 8, "the heal gives it back");
    index
        .apply_stored(near, &blocks[..8], None, &mut near_map)
        .expect("store near");
    index
        .apply_stored(near, &blocks[8..], Some(blocks[7].seq_hash), &mut near_map)
        .expect("grow near");
    assert_eq!(scores(&index, &held), vec![(near, 10), (far, 8)]);
    let mut reference = ReferenceIndexer::new();
    reference
        .apply_stored(far, &blocks[..8], None)
        .expect("ref far");
    reference
        .apply_stored(near, &blocks, None)
        .expect("ref near");
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(
        index.entry_count(),
        10,
        "the distinct blocks: positions 0 to 9"
    );
}

#[test]
fn a_removal_leaves_a_run_a_holder_of_a_further_word_still_holds() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let near = index.intern_worker("w0").expect("id");
    for name in 1..64 {
        index.intern_worker(&format!("w{name}")).expect("id");
    }
    let far = index.intern_worker("w64").expect("id");
    assert_eq!((near, far), (0, 64));
    let (mut near_map, mut far_map) = (ChainBlockMap::default(), ChainBlockMap::default());
    let evicted: Vec<ContentHash> = (0..6).map(|p| content(1, p)).collect();
    let left: Vec<ContentHash> = (0..6).map(|p| content(2, p)).collect();
    let mut reference = ReferenceIndexer::new();
    for held in [&evicted, &left] {
        let blocks = blocks_of(held);
        index
            .apply_stored(near, &blocks, None, &mut near_map)
            .expect("store near");
        index
            .apply_stored(far, &blocks, None, &mut far_map)
            .expect("store far");
        reference.apply_stored(far, &blocks, None).expect("ref far");
    }
    let hashes: Vec<_> = blocks_of(&evicted)
        .iter()
        .map(|block| block.seq_hash)
        .collect();
    index.apply_removed(near, &hashes, &mut near_map);
    assert_eq!(scores(&index, &evicted), vec![(far, 6)]);
    index.remove_worker(near, near_map);
    assert_eq!(scores(&index, &evicted), vec![(far, 6)]);
    assert_eq!(scores(&index, &left), vec![(far, 6)]);
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(
        index.entry_count(),
        12,
        "the far worker still holds both chains"
    );
}

#[test]
fn a_missing_coverage_word_reads_as_zero() {
    let slab = RunSlab::new(MAX_WORDS);
    let coverage = slab.coverage(7);
    set(coverage, 3);
    assert!(has(coverage, 3));
    assert!(!has(coverage, 64) && !has(coverage, 1023));
    clear(coverage, 200);
    assert_eq!(workers(coverage), vec![3]);
    let words = coverage.words();
    assert!(covered_only_by(coverage, 3, words) && !covered_only_by(coverage, 64, words));
    assert!(!coverage_is_empty(coverage, words) && coverage_is_empty(slab.coverage(8), words));
    assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(1));
    set(coverage, 200);
    assert_eq!(workers(coverage), vec![3, 200]);
    assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(MAX_WORDS));
}

#[test]
fn a_chunk_made_at_a_wider_pool_lays_its_words_side_by_side() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let ids: Vec<u32> = (0..65)
        .map(|name| index.intern_worker(&format!("w{name}")).expect("id"))
        .collect();
    let (first, last) = (ids[0], ids[64]);
    let mut map = ChainBlockMap::default();
    let chains = RUN_CHUNK as u64 + 8;
    for chain in 0..chains {
        let blocks = blocks_of(&[content(7_000 + chain, 0)]);
        index
            .apply_stored(first, &blocks, None, &mut map)
            .expect("stored");
    }
    let stats = index.stats();
    assert!(stats.runs_allocated > RUN_CHUNK && stats.runs_allocated <= 2 * RUN_CHUNK);
    let laid = slab_chunk_bytes(1) + slab_chunk_bytes(2);
    assert_eq!(stats.slab_bytes, laid);
    let newest = [content(7_000 + chains - 1, 0)];
    let mut far = ChainBlockMap::default();
    index
        .apply_stored(last, &blocks_of(&newest), None, &mut far)
        .expect("stored");
    assert_eq!(index.stats().slab_bytes, laid);
    let mut holders = scores(&index, &newest);
    holders.sort_unstable();
    assert_eq!(holders, vec![(first, 1), (last, 1)]);
    assert_eq!(scores(&index, &[content(7_000, 0)]), vec![(first, 1)]);
}

#[test]
fn a_worker_of_a_later_word_joins_a_run_laid_short() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let ids: Vec<u32> = (0..128)
        .map(|name| index.intern_worker(&format!("w{name}")).expect("id"))
        .collect();
    let (first, last) = (ids[0], ids[127]);
    let mut map = ChainBlockMap::default();
    let chains = RUN_CHUNK as u64 + 8;
    for chain in 0..chains {
        let blocks = blocks_of(&[content(7_000 + chain, 0)]);
        index
            .apply_stored(first, &blocks, None, &mut map)
            .expect("stored");
    }
    let laid = slab_chunk_bytes(1) + slab_chunk_bytes(2);
    assert_eq!(index.stats().slab_bytes, laid);
    let newest = [content(7_000 + chains - 1, 0)];
    let beside = [content(7_000 + chains - 2, 0)];
    let before = [content(7_000 + chains - 3, 0)];
    let mut last_map = ChainBlockMap::default();
    index
        .apply_stored(last, &blocks_of(&newest), None, &mut last_map)
        .expect("stored");
    assert_eq!(index.stats().slab_bytes, laid);
    let high = index.intern_worker("w128").expect("id");
    assert_eq!(high, 128);
    let mut high_map = ChainBlockMap::default();
    index
        .apply_stored(high, &blocks_of(&newest), None, &mut high_map)
        .expect("stored");
    let joined = slab_chunk_bytes(1) + slab_chunk_bytes(MAX_WORDS);
    assert_eq!(index.stats().slab_bytes, joined);
    index
        .apply_stored(high, &blocks_of(&before), None, &mut high_map)
        .expect("stored");
    assert_eq!(
        index.stats().slab_bytes,
        joined,
        "one further block a chunk"
    );
    let held = |blocks: &[ContentHash]| scores(&index, blocks);
    assert_eq!(held(&newest), vec![(first, 1), (last, 1), (high, 1)]);
    assert_eq!(held(&beside), vec![(first, 1)]);
    assert_eq!(held(&before), vec![(first, 1), (high, 1)]);
    index.remove_worker(high, high_map);
    assert_eq!(held(&newest), vec![(first, 1), (last, 1)]);
    assert_eq!(held(&beside), vec![(first, 1)]);
    assert_eq!(held(&before), vec![(first, 1)]);
    assert_eq!(index.stats().slab_bytes, joined);
}

struct Twin {
    index: ChainIndex,
    reference: ReferenceIndexer,
    maps: std::collections::BTreeMap<u32, ChainBlockMap>,
    names: usize,
}

impl Twin {
    const NEWEST: u64 = (RUN_CHUNK - ROOT_SHARDS as usize + 7) as u64;

    fn with_a_second_chunk_made_at(workers: usize) -> Self {
        let mut twin = Self {
            index: ChainIndex::with_max_workers(MAX_WORDS * 64),
            reference: ReferenceIndexer::new(),
            maps: std::collections::BTreeMap::new(),
            names: 0,
        };
        for id in 0..workers as u32 {
            assert_eq!(twin.intern(), id, "dense ids");
        }
        for chain in 0..=Self::NEWEST {
            twin.store(0, &Self::one_block(chain));
        }
        assert_eq!(twin.index.stats().runs_allocated, RUN_CHUNK + 8);
        twin
    }

    fn one_block(chain: u64) -> [ContentHash; 1] {
        [content(7_000 + chain, 0)]
    }

    fn intern(&mut self) -> u32 {
        self.names += 1;
        let name = format!("w{}", self.names);
        let id = self.index.intern_worker(&name).expect("id");
        assert!(self.maps.insert(id, ChainBlockMap::default()).is_none());
        id
    }

    fn store(&mut self, worker: u32, held: &[ContentHash]) {
        self.grow(worker, held, 0);
    }

    fn grow(&mut self, worker: u32, held: &[ContentHash], from: usize) {
        let blocks = blocks_of(held);
        let parent = from.checked_sub(1).map(|before| blocks[before].seq_hash);
        let map = self.maps.get_mut(&worker).expect("lane map");
        self.index
            .apply_stored(worker, &blocks[from..], parent, map)
            .expect("stored");
        self.reference
            .apply_stored(worker, &blocks[from..], parent)
            .expect("reference stored");
    }

    fn remove_range(&mut self, worker: u32, held: &[ContentHash], range: std::ops::Range<usize>) {
        let hashes: Vec<SequenceHash> = blocks_of(held)[range]
            .iter()
            .map(|block| block.seq_hash)
            .collect();
        let map = self.maps.get_mut(&worker).expect("lane map");
        self.index.apply_removed(worker, &hashes, map);
        self.reference.apply_removed(worker, &hashes);
    }

    fn remove(&mut self, worker: u32, held: &[ContentHash], from: usize) {
        self.remove_range(worker, held, from..held.len());
    }

    fn clear(&mut self, worker: u32) {
        let map = self.maps.get_mut(&worker).expect("lane map");
        self.index.apply_cleared(worker, map);
        self.reference.apply_cleared(worker);
    }

    fn leave(&mut self, worker: u32) {
        let map = self.maps.remove(&worker).expect("lane map");
        self.index.remove_worker(worker, map);
        self.reference.remove_worker(worker);
    }

    fn holders(&self, query: &[ContentHash]) -> Vec<(u32, u32)> {
        for cut in 1..=query.len() {
            let expected: Vec<(u32, u32)> = self
                .reference
                .find_matches(&query[..cut])
                .into_iter()
                .collect();
            assert_eq!(scores(&self.index, &query[..cut]), expected, "cut {cut}");
        }
        scores(&self.index, query)
    }

    fn words_laid(&self) -> usize {
        let stats = self.index.stats();
        let chunks = stats.runs_allocated.div_ceil(RUN_CHUNK);
        (stats.slab_bytes - chunks * slab_chunk_bytes(0)) / (RUN_CHUNK * size_of::<AtomicU64>())
    }

    fn assert_blocks(&self) {
        assert_eq!(self.index.debug_blocks(), self.reference.blocks());
    }

    fn chunk_of(&self, head: ContentHash) -> usize {
        let (run_id, _) = self.index.head_entry(head.0).expect("head run");
        run_id as usize >> RUN_CHUNK_BITS
    }

    fn suffix_chunk_of(&self, chain: &[ContentHash], at: usize) -> usize {
        let (prefix_id, _) = self.index.head_entry(chain[0].0).expect("prefix run");
        let children = self
            .index
            .slab
            .run(prefix_id)
            .children
            .load(Ordering::Relaxed);
        let key = self.index.child_key(at, chain[at].0);
        let (suffix_id, _) = self
            .index
            .arena
            .table_find(children, key)
            .expect("suffix child");
        suffix_id as usize >> RUN_CHUNK_BITS
    }
}

fn chain_of(stream: u64, len: usize) -> Vec<ContentHash> {
    (0..len).map(|position| content(stream, position)).collect()
}

#[test]
fn a_holder_of_a_later_word_leaves_a_run_laid_short_and_returns() {
    let mut twin = Twin::with_a_second_chunk_made_at(128);
    assert_eq!(twin.words_laid(), 1 + 2, "the second chunk lays two words");
    let short = Twin::one_block(Twin::NEWEST);
    let long = chain_of(81, 5);
    twin.store(9, &long);
    let mut high = twin.intern();
    assert_eq!(high, 128);
    for way in 0..3 {
        twin.store(high, &short);
        twin.store(high, &long);
        assert_eq!(twin.words_laid(), 1 + MAX_WORDS, "one further block");
        assert_eq!(twin.holders(&short), vec![(0, 1), (high, 1)], "way {way}");
        assert_eq!(twin.holders(&long), vec![(9, 5), (high, 5)], "way {way}");
        match way {
            0 => {
                twin.remove(high, &long, 2);
                assert_eq!(twin.holders(&long), vec![(9, 5), (high, 2)]);
                twin.remove(high, &long, 0);
                twin.remove(high, &short, 0);
            }
            1 => twin.clear(high),
            _ => {
                twin.leave(high);
                assert_eq!(twin.holders(&long), vec![(9, 5)]);
                high = twin.intern();
                assert_eq!(high, 128, "the freed id is taken first");
            }
        }
        assert_eq!(twin.holders(&short), vec![(0, 1)], "way {way}");
        assert_eq!(twin.holders(&long), vec![(9, 5)], "way {way}");
    }
    twin.store(high, &long[..2]);
    twin.store(high, &short);
    assert_eq!(twin.holders(&short), vec![(0, 1), (high, 1)]);
    assert_eq!(twin.holders(&long), vec![(9, 5), (high, 2)]);
    assert_eq!(twin.words_laid(), 1 + MAX_WORDS);
    twin.assert_blocks();
}

#[test]
fn a_run_laid_short_is_held_from_a_later_word_alone() {
    let mut twin = Twin::with_a_second_chunk_made_at(128);
    assert_eq!(twin.words_laid(), 1 + 2, "the second chunk lays two words");
    let high = twin.intern();
    let higher = (0..80).map(|_| twin.intern()).last().expect("id");
    assert_eq!((high, higher), (128, 208));
    let own = chain_of(91, 7);
    twin.store(high, &own[..4]);
    assert_eq!(twin.words_laid(), 1 + MAX_WORDS, "its first holder");
    assert_eq!(twin.holders(&own), vec![(high, 4)]);
    let live = twin.index.stats().runs_live;
    twin.grow(high, &own, 4);
    assert_eq!(twin.index.stats().runs_live, live, "grown in place");
    assert_eq!(twin.holders(&own), vec![(high, 7)]);
    twin.store(higher, &own[..5]);
    assert_eq!(twin.holders(&own), vec![(high, 7), (higher, 5)]);
    twin.store(higher, &own);
    assert_eq!(twin.holders(&own), vec![(high, 7), (higher, 7)]);
    twin.remove(high, &own, 0);
    assert_eq!(twin.holders(&own), vec![(higher, 7)]);
    twin.remove(higher, &own, 0);
    assert_eq!(twin.holders(&own), vec![]);
    let stats = twin.index.stats();
    assert_eq!((stats.runs_live, stats.runs_free), (live - 1, 1));
    let fresh = chain_of(93, 2);
    twin.store(3, &fresh);
    assert_eq!(
        twin.index.stats().runs_free,
        0,
        "the dead run's id is taken"
    );
    assert_eq!(twin.holders(&fresh), vec![(3, 2)]);
    twin.store(higher, &fresh);
    assert_eq!(twin.holders(&fresh), vec![(3, 2), (higher, 2)]);
    assert_eq!(twin.words_laid(), 1 + MAX_WORDS);
    twin.assert_blocks();
}

#[test]
fn chunks_laid_for_a_narrower_and_a_wider_pool_serve_one_index() {
    let mut twin = Twin::with_a_second_chunk_made_at(70);
    assert_eq!(twin.words_laid(), 1 + 2, "chunk 1 lays two words");
    let (narrow, narrow_b, dies_narrow) = (chain_of(101, 6), chain_of(102, 6), chain_of(103, 2));
    twin.store(1, &narrow);
    twin.store(1, &narrow_b);
    twin.store(2, &dies_narrow);
    assert_eq!(twin.chunk_of(narrow[0]), 1);
    assert_eq!(twin.chunk_of(narrow_b[0]), 1);
    assert_eq!(twin.chunk_of(dies_narrow[0]), 1);

    while twin.names < 200 {
        twin.intern();
    }
    let made = twin.index.stats().runs_allocated;
    for chain in 0..(2 * RUN_CHUNK + 4 - made) as u64 {
        twin.store(0, &[content(10_000 + chain, 0)]);
    }
    assert_eq!(twin.words_laid(), 1 + 2 + 4, "chunk 2 lays four words");
    let (mid, dies_mid_a, dies_mid_b) = (chain_of(104, 6), chain_of(105, 2), chain_of(106, 2));
    twin.store(3, &mid);
    twin.store(4, &dies_mid_a);
    twin.store(4, &dies_mid_b);
    assert_eq!(twin.chunk_of(mid[0]), 2);
    assert_eq!(twin.chunk_of(dies_mid_a[0]), 2);
    assert_eq!(twin.chunk_of(dies_mid_b[0]), 2);

    while twin.names < MAX_WORDS * 64 {
        twin.intern();
    }
    let made = twin.index.stats().runs_allocated;
    for chain in 0..(3 * RUN_CHUNK + 4 - made) as u64 {
        twin.store(0, &[content(20_000 + chain, 0)]);
    }
    assert_eq!(
        twin.words_laid(),
        1 + 2 + 4 + MAX_WORDS,
        "chunk 3 lays the ceiling"
    );
    let (wide, dies_wide) = (chain_of(107, 6), chain_of(108, 2));
    twin.store(6, &wide);
    twin.store(7, &dies_wide);
    assert_eq!(twin.chunk_of(wide[0]), 3);
    assert_eq!(twin.chunk_of(dies_wide[0]), 3);

    // Words 0, 1, 3, 10, and 15 span base and side blocks across chunks of widths 2, 4, and 16.
    let shared = [5, 64, 199, 640, 1023];
    let alloc_before = twin.index.stats().runs_allocated;

    // Wider to narrower (ceiling -> 4 words): copy_into makes chunk 2's further block.
    for worker in shared {
        twin.store(worker, &wide);
    }
    assert_eq!(twin.words_laid(), 1 + 2 + 4 + MAX_WORDS);
    twin.remove(4, &dies_mid_a, 0);
    assert_eq!(twin.index.stats().runs_free, 1);
    twin.remove_range(6, &wide, 2..3);
    let stats = twin.index.stats();
    assert_eq!(
        (stats.splits_by_hole, stats.runs_free, stats.runs_allocated),
        (1, 0, alloc_before),
        "hole split took chunk 2's freed id"
    );
    assert_eq!(twin.suffix_chunk_of(&wide, 3), 2);
    assert_eq!(
        twin.words_laid(),
        1 + 2 + 2 * MAX_WORDS,
        "copy_into made chunk 2's further block"
    );
    assert_eq!(
        twin.holders(&wide),
        vec![(5, 6), (6, 2), (64, 6), (199, 6), (640, 6), (1023, 6)]
    );
    twin.assert_blocks();

    // Wider to narrower (4 words -> 2 words): copy_into makes chunk 1's further block.
    for worker in shared {
        twin.store(worker, &mid);
    }
    assert_eq!(twin.words_laid(), 1 + 2 + 2 * MAX_WORDS);
    twin.remove(2, &dies_narrow, 0);
    assert_eq!(twin.index.stats().runs_free, 1);
    twin.remove_range(3, &mid, 2..3);
    let stats = twin.index.stats();
    assert_eq!(
        (stats.splits_by_hole, stats.runs_free, stats.runs_allocated),
        (2, 0, alloc_before),
        "hole split took chunk 1's freed id"
    );
    assert_eq!(twin.suffix_chunk_of(&mid, 3), 1);
    assert_eq!(
        twin.words_laid(),
        1 + 3 * MAX_WORDS,
        "copy_into made chunk 1's further block"
    );
    assert_eq!(
        twin.holders(&mid),
        vec![(3, 2), (5, 6), (64, 6), (199, 6), (640, 6), (1023, 6)]
    );
    twin.assert_blocks();

    // Narrower to wider (2 words -> ceiling): copies base and side into chunk 3's base.
    for worker in shared {
        twin.store(worker, &narrow);
    }
    twin.remove(7, &dies_wide, 0);
    assert_eq!(twin.index.stats().runs_free, 1);
    twin.remove_range(1, &narrow, 2..3);
    let stats = twin.index.stats();
    assert_eq!(
        (stats.splits_by_hole, stats.runs_free, stats.runs_allocated),
        (3, 0, alloc_before),
        "hole split took chunk 3's freed id"
    );
    assert_eq!(twin.suffix_chunk_of(&narrow, 3), 3);
    assert_eq!(
        twin.holders(&narrow),
        vec![(1, 2), (5, 6), (64, 6), (199, 6), (640, 6), (1023, 6)]
    );
    twin.assert_blocks();

    // Narrower to wider (2 words -> 4 words): copies across mismatched base and side widths.
    for worker in shared {
        twin.store(worker, &narrow_b);
    }
    twin.remove(4, &dies_mid_b, 0);
    assert_eq!(twin.index.stats().runs_free, 1);
    twin.remove_range(1, &narrow_b, 2..3);
    let stats = twin.index.stats();
    assert_eq!(
        (stats.splits_by_hole, stats.runs_free, stats.runs_allocated),
        (4, 0, alloc_before),
        "hole split took chunk 2's freed id"
    );
    assert_eq!(twin.suffix_chunk_of(&narrow_b, 3), 2);
    assert_eq!(
        twin.holders(&narrow_b),
        vec![(1, 2), (5, 6), (64, 6), (199, 6), (640, 6), (1023, 6)]
    );
    twin.assert_blocks();

    twin.remove(1023, &wide, 4);
    assert_eq!(
        twin.holders(&wide),
        vec![(5, 6), (6, 2), (64, 6), (199, 6), (640, 6), (1023, 4)]
    );
    twin.assert_blocks();

    for worker in 64..(MAX_WORDS * 64) as u32 {
        twin.leave(worker);
    }
    assert_eq!(twin.holders(&wide), vec![(5, 6), (6, 2)]);
    assert_eq!(twin.holders(&mid), vec![(3, 2), (5, 6)]);
    assert_eq!(twin.holders(&narrow), vec![(1, 2), (5, 6)]);
    assert_eq!(twin.holders(&narrow_b), vec![(1, 2), (5, 6)]);

    let back = twin.intern();
    assert!(back >= 256, "a freed id past the first four words: {back}");
    for chain in [&wide, &mid, &narrow, &narrow_b] {
        twin.store(back, chain);
    }
    assert_eq!(twin.holders(&wide), vec![(5, 6), (6, 2), (back, 6)]);
    assert_eq!(twin.holders(&mid), vec![(3, 2), (5, 6), (back, 6)]);
    assert_eq!(twin.holders(&narrow), vec![(1, 2), (5, 6), (back, 6)]);
    assert_eq!(twin.holders(&narrow_b), vec![(1, 2), (5, 6), (back, 6)]);
    twin.assert_blocks();
}

#[test]
fn a_chunk_made_at_the_ceiling_never_makes_a_further_block() {
    let slab = RunSlab::new(MAX_WORDS);
    slab.live_words.store(MAX_WORDS, Ordering::Release);
    let last = slab.coverage(RUN_CHUNK as u32 - 1);
    for worker in [0, 63, 64, 1023] {
        set(last, worker);
    }
    assert_eq!(workers(last), vec![0, 63, 64, 1023]);
    assert!(coverage_is_empty(
        slab.coverage(RUN_CHUNK as u32 - 2),
        MAX_WORDS
    ));
    clear(last, 1023);
    assert_eq!(workers(last), vec![0, 63, 64]);
    assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(MAX_WORDS));
}

#[test]
fn a_worker_past_the_first_block_of_a_chunk_reads_and_writes_right() {
    let slab = RunSlab::new(MAX_WORDS);
    slab.live_words.store(1, Ordering::Release);
    let (before, run, after) = (slab.coverage(6), slab.coverage(7), slab.coverage(8));
    assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(1));
    set(before, 63);
    set(after, 0);
    for worker in [3, 63] {
        set(run, worker);
    }
    assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(1));
    assert!(!has(run, 64) && !has(run, 1023));
    for worker in [64, 1023] {
        set(run, worker);
    }
    set(before, 1023);
    set(after, 64);
    assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(MAX_WORDS));
    assert_eq!(workers(run), vec![3, 63, 64, 1023]);
    assert_eq!(workers(before), vec![63, 1023]);
    assert_eq!(workers(after), vec![0, 64]);
    clear(run, 64);
    clear(run, 3);
    assert_eq!(workers(run), vec![63, 1023]);
    assert_eq!(workers(before), vec![63, 1023]);
    assert_eq!(workers(after), vec![0, 64]);
    let copy = slab.coverage(9);
    run.copy_into(copy, MAX_WORDS);
    assert_eq!(workers(copy), vec![63, 1023]);
}

#[test]
fn two_stores_that_meet_at_the_first_bit_of_a_word_both_land() {
    for round in 0..200u32 {
        let slab = RunSlab::new(MAX_WORDS);
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for worker in [64u32, 65] {
                let (slab, gate) = (&slab, &gate);
                scope.spawn(move || {
                    gate.wait();
                    set(slab.coverage(round), worker);
                });
            }
        });
        assert_eq!(workers(slab.coverage(round)), vec![64, 65], "round {round}");
        assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(MAX_WORDS));
    }
}

#[test]
fn a_directory_entry_is_no_larger_for_the_further_words() {
    assert_eq!(size_of::<OnceLock<RunChunk>>(), 5 * size_of::<usize>());
}

#[test]
fn a_store_at_the_end_of_the_arena_is_declined_and_counted() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(w, &blocks_of(&first), None, &mut map)
        .expect("store");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 4) as u64, Ordering::Relaxed);
    let second: Vec<ContentHash> = (0..4).map(|p| content(2, p)).collect();
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&second), None, &mut map),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(index.stats().cap_refusals, 1);
    assert_eq!(scores(&index, &first), vec![(w, 4)], "what stood stays");
    assert_eq!(scores(&index, &second), vec![], "nothing claimed");
}

#[test]
fn a_hole_with_no_run_id_left_forgets_the_worker() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let held: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&held);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    index.apply_removed(w, &[blocks[3].seq_hash], &mut map);
    assert_eq!(scores(&index, &held), vec![]);
    assert_eq!(index.current_size(), 0);
    assert!(map.is_empty());
}

#[test]
fn a_forgotten_parent_is_not_found_in_a_run_id_handed_out_again() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..9).map(|p| content(1, p)).collect();
    let first_blocks = blocks_of(&first);
    index
        .apply_stored(w, &first_blocks[..8], None, &mut map)
        .expect("store");
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    index.apply_removed(w, &[first_blocks[3].seq_hash], &mut map);
    let front: Vec<SequenceHash> = first_blocks[..3].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &front, &mut map);
    let second: Vec<ContentHash> = (0..8).map(|p| content(2, p)).collect();
    index
        .apply_stored(w, &blocks_of(&second), None, &mut map)
        .expect("store in the id handed out again");
    assert!(matches!(
        index.apply_stored(
            w,
            &first_blocks[8..],
            Some(first_blocks[7].seq_hash),
            &mut map
        ),
        Err(ApplyError::ParentBlockNotFound)
    ));
    let mut crossed = second.clone();
    crossed.push(first[8]);
    assert_eq!(scores(&index, &crossed), vec![(w, 8)]);
}

#[test]
fn a_prefix_store_with_no_room_for_its_entry_is_declined_and_counted() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut maps = [ChainBlockMap::default(), ChainBlockMap::default()];
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut maps[0])
        .expect("store");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    assert!(matches!(
        index.apply_stored(b, &blocks[..4], None, &mut maps[1]),
        Err(ApplyError::ArenaCapReached { placed: 0 })
    ));
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 1);
    assert_eq!(index.worker_block_count(b), 0);
    assert_eq!(scores(&index, &chain[..4]), vec![(a, 4)]);
}

#[test]
fn a_tail_eviction_with_no_room_for_its_entry_forgets_the_worker() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    let tail: Vec<SequenceHash> = blocks[5..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &tail, &mut map);
    assert_eq!(index.worker_block_count(w), 0);
    assert_eq!(scores(&index, &chain), vec![]);
    assert!(map.is_empty());
}

#[test]
fn a_store_whose_moves_forget_the_worker_is_declined_with_nothing_placed() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("store");
    index
        .apply_stored(b, &blocks[3..5], None, &mut map_b)
        .expect("store");
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    assert!(matches!(
        index.apply_stored(a, &blocks[3..5], None, &mut map_a),
        Err(ApplyError::ArenaCapReached { placed: 0 })
    ));
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 1);
    assert_eq!(index.worker_block_count(a), 0);
    assert!(map_a.is_empty());
    assert_eq!(index.worker_block_count(b), 2);
}

/// Puts the arena at its end with no table on a free list: a table can come from no word, while
/// the pairs the free lists keep still give a new run its two arrays.
fn end_the_arena_keeping_free_arrays(index: &ChainIndex) {
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    for list in &index.arena.free_tables {
        while list.pop().is_some() {}
    }
}

fn child_of_the_first_run(stream: u64) -> Vec<StoredBlock> {
    let chain: Vec<ContentHash> = (0..4)
        .map(|p| content(if p < 2 { 1 } else { stream }, p))
        .collect();
    blocks_of(&chain)
}

fn tail_of(blocks: &[StoredBlock]) -> Vec<SequenceHash> {
    blocks[2..].iter().map(|block| block.seq_hash).collect()
}

#[test]
fn a_first_child_at_the_end_of_the_arena_is_declined_without_a_table() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(a, &blocks_of(&first), None, &mut map_a)
        .expect("store");
    // A run of two blocks comes and goes: the free lists keep the pair of arrays a child of
    // two blocks takes.
    let spare: Vec<ContentHash> = (0..2).map(|p| content(9, p)).collect();
    let spare = blocks_of(&spare);
    index
        .apply_stored(b, &spare, None, &mut map_b)
        .expect("store");
    let gone: Vec<SequenceHash> = spare.iter().map(|block| block.seq_hash).collect();
    index.apply_removed(b, &gone, &mut map_b);
    end_the_arena_keeping_free_arrays(&index);
    let before = index.debug_blocks();
    assert!(matches!(
        index.apply_stored(a, &child_of_the_first_run(2), None, &mut map_a),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(index.debug_blocks(), before);
}

#[test]
fn a_full_table_with_tombstones_at_the_end_of_the_arena_declines_the_store() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(a, &blocks_of(&first), None, &mut map)
        .expect("store");
    for stream in 10..22 {
        index
            .apply_stored(a, &child_of_the_first_run(stream), None, &mut map)
            .expect("store");
    }
    for stream in 10..14 {
        index.apply_removed(a, &tail_of(&child_of_the_first_run(stream)), &mut map);
    }
    for stream in 22..24 {
        index
            .apply_stored(a, &child_of_the_first_run(stream), None, &mut map)
            .expect("store");
    }
    end_the_arena_keeping_free_arrays(&index);
    let before = index.debug_blocks();
    assert!(matches!(
        index.apply_stored(a, &child_of_the_first_run(24), None, &mut map),
        Err(ApplyError::ArenaCapReached { .. })
    ));
    assert_eq!(index.debug_blocks(), before);
}

#[test]
fn a_half_dead_table_at_the_end_of_the_arena_stands_at_an_unlink() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(a, &blocks_of(&first), None, &mut map)
        .expect("store");
    for stream in 10..16 {
        index
            .apply_stored(a, &child_of_the_first_run(stream), None, &mut map)
            .expect("store");
    }
    for stream in 10..14 {
        index.apply_removed(a, &tail_of(&child_of_the_first_run(stream)), &mut map);
    }
    end_the_arena_keeping_free_arrays(&index);
    index.apply_removed(a, &tail_of(&child_of_the_first_run(14)), &mut map);
    assert_eq!(index.worker_block_count(a), 6);
    let last = child_of_the_first_run(15);
    assert!(index
        .debug_blocks()
        .iter()
        .any(|block| block.0 == a && block.3 == last[3].seq_hash));
}

#[test]
fn at_the_end_of_the_arena_and_the_slab_the_index_never_claims_more_than_the_model() {
    let index = ChainIndex::with_max_workers(8);
    let workers: Vec<u32> = ["a", "b", "c"]
        .iter()
        .map(|name| index.intern_worker(name).expect("id"))
        .collect();
    let mut maps: Vec<ChainBlockMap> = workers.iter().map(|_| ChainBlockMap::default()).collect();
    let mut reference = ReferenceIndexer::new();
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 4096) as u64, Ordering::Relaxed);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK - 48) as u32, Ordering::Relaxed);
    let mut state = 0x5eed_u64;
    let mut draw = |under: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % under
    };
    for step in 0..600 {
        let who = draw(3) as usize;
        let stream = draw(8);
        let chain: Vec<ContentHash> = (0..2 + draw(15) as usize)
            .map(|p| content(stream, p))
            .collect();
        let blocks = blocks_of(&chain);
        if draw(3) == 0 {
            let gone: Vec<SequenceHash> = blocks
                .iter()
                .filter(|_| draw(4) == 0)
                .map(|block| block.seq_hash)
                .collect();
            index.apply_removed(workers[who], &gone, &mut maps[who]);
            reference.apply_removed(workers[who], &gone);
        } else {
            let _ = index.apply_stored(workers[who], &blocks, None, &mut maps[who]);
            reference
                .apply_stored(workers[who], &blocks, None)
                .expect("model store");
        }
        let held = index.debug_blocks();
        assert!(held.is_subset(&reference.blocks()), "step {step}");
        for &worker in &workers {
            assert_eq!(
                index.worker_block_count(worker),
                held.iter().filter(|block| block.0 == worker).count(),
                "step {step}"
            );
        }
    }
    assert!(
        index.cap_refusals.load(Ordering::Relaxed) > 0,
        "the arena or the slab ran out"
    );
}

fn words_in_use(index: &ChainIndex) -> usize {
    index.arena.used() as usize - index.arena.free_words()
}

#[test]
fn a_store_declined_at_the_end_of_the_slab_keeps_no_id_and_no_words() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(w, &blocks_of(&first), None, &mut map)
        .expect("store");
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let words = words_in_use(&index);
    let second: Vec<ContentHash> = (0..4).map(|p| content(2, p)).collect();
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&second), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 0 })
    ));
    assert_eq!(index.slab.allocated(), RUN_DIR * RUN_CHUNK, "no id taken");
    assert_eq!(words_in_use(&index), words, "the arrays went back");
}

#[test]
fn a_split_declined_at_the_end_of_the_slab_gives_back_its_tables() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("store");
    index
        .apply_stored(b, &blocks, None, &mut map_b)
        .expect("store");
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let words = words_in_use(&index);
    index.apply_removed(a, &[blocks[3].seq_hash], &mut map_a);
    assert_eq!(index.worker_block_count(a), 0);
    assert_eq!(scores(&index, &chain), vec![(b, 8)]);
    assert_eq!(words_in_use(&index), words, "the tables went back");
}

#[test]
fn a_removal_over_two_runs_forgets_the_worker_whichever_run_it_reads_first() {
    for (hole, tail) in [(0, 1), (1, 0)] {
        for hole_listed_first in [true, false] {
            let index = ChainIndex::with_max_workers(8);
            let w = index.intern_worker("w").expect("id");
            let mut map = ChainBlockMap::default();
            let chains: Vec<_> = (1..=2)
                .map(|stream| {
                    let chain: Vec<ContentHash> = (0..8).map(|p| content(stream, p)).collect();
                    blocks_of(&chain)
                })
                .collect();
            for chain in &chains {
                index.apply_stored(w, chain, None, &mut map).expect("store");
            }
            index
                .slab
                .next
                .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
            let mut gone = vec![chains[hole][3].seq_hash, chains[tail][7].seq_hash];
            if !hole_listed_first {
                gone.reverse();
            }
            index.apply_removed(w, &gone, &mut map);
            let case = format!("hole in run {hole}, listed first: {hole_listed_first}");
            assert_eq!(index.worker_block_count(w), 0, "{case}");
            assert!(map.is_empty(), "{case}");
        }
    }
}

#[test]
fn inline_two_handles_empty_inline_spill_and_repeated_drains() {
    let mut list: InlineTwo<u32> = InlineTwo::Empty;
    assert_eq!(list.as_slice(), &[] as &[u32]);
    let mut out = Vec::new();
    list.drain_into(|x| out.push(x));
    assert!(out.is_empty());

    list.push(10);
    assert_eq!(list.as_slice(), &[10]);
    list.drain_into(|x| out.push(x));
    assert_eq!(out, vec![10]);
    assert_eq!(list.as_slice(), &[] as &[u32]);
    out.clear();
    list.drain_into(|x| out.push(x));
    assert!(out.is_empty());

    list.push(20);
    list.push(30);
    assert_eq!(list.as_slice(), &[20, 30]);
    list.drain_into(|x| out.push(x));
    assert_eq!(out, vec![20, 30]);
    assert_eq!(list.as_slice(), &[] as &[u32]);
    out.clear();
    list.drain_into(|x| out.push(x));
    assert!(out.is_empty());

    for x in [1, 2, 3, 4, 5] {
        list.push(x);
    }
    assert_eq!(list.as_slice(), &[1, 2, 3, 4, 5]);
    list.drain_into(|x| out.push(x));
    assert_eq!(out, vec![1, 2, 3, 4, 5]);
    assert_eq!(list.as_slice(), &[] as &[u32]);
    out.clear();
    list.drain_into(|x| out.push(x));
    assert!(out.is_empty());

    list.push(99);
    assert_eq!(list.as_slice(), &[99]);
    list.drain_into(|x| out.push(x));
    assert_eq!(out, vec![99]);
}

#[test]
fn discard_run_kills_releases_arena_and_recycles_id() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let words_before = words_in_use(&index);
    let stats_before = index.stats();
    let block = index
        .arena
        .alloc_array([1u64, 2].into_iter(), 2)
        .expect("b");
    let engine = index
        .arena
        .alloc_array([3u64, 4].into_iter(), index.arena.array_capacity(block))
        .expect("e");
    let run_id = index
        .slab
        .alloc(
            0,
            ROOT,
            Window {
                block,
                base: 0,
                engine,
                len: 2,
                children: NONE,
                partials: NONE,
                forwards: NONE,
            },
        )
        .expect("run");
    set(index.slab.coverage(run_id), w);
    index.discard_run(run_id, w);
    assert!(index.slab.writer(run_id).meta.lock().dead);
    assert!(!has(index.slab.coverage(run_id), w));
    assert_eq!(words_in_use(&index), words_before);
    let stats_after = index.stats();
    assert_eq!(stats_after.runs_died, stats_before.runs_died + 1);
    assert_eq!(stats_after.runs_free, stats_before.runs_free + 1);
}

fn build_segmented_chain(
    index: &ChainIndex,
    helper: u32,
    helper_map: &mut ChainBlockMap,
    stream: u64,
    lengths: &[usize],
) -> (Vec<ContentHash>, Vec<StoredBlock>) {
    let total: usize = lengths.iter().sum();
    let contents: Vec<ContentHash> = (0..total).map(|p| content(stream, p)).collect();
    let blocks = blocks_of(&contents);
    let anchor = index
        .intern_worker(&format!("anchor-{stream}"))
        .expect("id");
    let mut anchor_map = ChainBlockMap::default();
    let mut offset = 0;
    for (segment, &len) in lengths.iter().enumerate() {
        let parent = (offset > 0).then(|| blocks[offset - 1].seq_hash);
        let slice = &blocks[offset..offset + len];
        index
            .apply_stored(helper, slice, parent, helper_map)
            .expect("helper store");
        if segment + 1 < lengths.len() {
            index
                .apply_stored(anchor, slice, parent, &mut anchor_map)
                .expect("anchor store");
        }
        offset += len;
    }
    index.remove_worker(anchor, anchor_map);
    (contents, blocks)
}

#[test]
fn store_and_remove_cover_inline_and_spill_run_counts() {
    for run_count in 1..=5usize {
        let lengths: Vec<usize> = (0..run_count).map(|i| i + 2).collect();
        let index = ChainIndex::with_max_workers(16);
        let helper = index.intern_worker("helper").expect("helper");
        let w = index.intern_worker("w").expect("w");
        let mut helper_map = ChainBlockMap::default();
        let mut map = ChainBlockMap::default();
        let (contents, blocks) =
            build_segmented_chain(&index, helper, &mut helper_map, run_count as u64, &lengths);
        let mut reference = ReferenceIndexer::new();
        reference
            .apply_stored(helper, &blocks, None)
            .expect("ref helper");

        index
            .apply_stored(w, &blocks, None, &mut map)
            .expect("store across runs");
        reference.apply_stored(w, &blocks, None).expect("ref w");
        assert_eq!(index.debug_blocks(), reference.blocks());
        assert_eq!(
            scores(&index, &contents),
            vec![(helper, contents.len() as u32), (w, contents.len() as u32)]
        );

        let mut interleaved: Vec<SequenceHash> = Vec::with_capacity(blocks.len());
        let max_len = *lengths.iter().max().expect("non-empty");
        for pos in 0..max_len {
            let mut base = 0;
            for &len in &lengths {
                if pos < len {
                    interleaved.push(blocks[base + len - 1 - pos].seq_hash);
                }
                base += len;
            }
        }
        index.apply_removed(w, &interleaved, &mut map);
        reference.apply_removed(w, &interleaved);
        assert!(map.is_empty());
        assert_eq!(index.debug_blocks(), reference.blocks());
    }

    let index = ChainIndex::with_max_workers(16);
    let helper = index.intern_worker("helper").expect("helper");
    let w = index.intern_worker("w").expect("w");
    let mut helper_map = ChainBlockMap::default();
    let mut map = ChainBlockMap::default();
    let (mut contents, _) = build_segmented_chain(&index, helper, &mut helper_map, 99, &[3, 4, 5]);
    contents.extend([content(100, 0), content(100, 1)]);
    let extended = blocks_of(&contents);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let err = index
        .apply_stored(w, &extended, None, &mut map)
        .expect_err("slab cap on 4th run");
    assert!(matches!(err, ApplyError::ArenaCapReached { placed: 12 }));
    assert_eq!(index.worker_block_count(w), 12);
}

#[test]
fn cascade_unlink_covers_freed_runs_inline_and_spill() {
    for depth in 1..=4usize {
        let lengths = vec![3usize; depth];
        let index = ChainIndex::with_max_workers(16);
        let w = index.intern_worker("w").expect("w");
        let words_before = words_in_use(&index);
        let mut map = ChainBlockMap::default();
        let (_, blocks) = build_segmented_chain(&index, w, &mut map, depth as u64, &lengths);
        let stats_before = index.stats();
        assert_eq!(stats_before.runs_live, depth);

        let prefix_len = 3 * (depth - 1);
        let prefix_hashes: Vec<SequenceHash> =
            blocks[..prefix_len].iter().map(|b| b.seq_hash).collect();
        let leaf_hashes: Vec<SequenceHash> =
            blocks[prefix_len..].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w, &prefix_hashes, &mut map);
        assert_eq!(index.stats().runs_live, depth);
        index.apply_removed(w, &leaf_hashes, &mut map);

        let stats_after = index.stats();
        assert_eq!(stats_after.runs_live, 0);
        assert_eq!(stats_after.runs_died, stats_before.runs_died + depth);
        assert_eq!(stats_after.runs_free, stats_before.runs_free + depth);
        assert_eq!(words_in_use(&index), words_before);
        assert!(index.debug_blocks().is_empty());

        let (_, blocks2) =
            build_segmented_chain(&index, w, &mut map, (depth + 10) as u64, &lengths);
        let prefix2: Vec<SequenceHash> = blocks2[..prefix_len].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w, &prefix2, &mut map);
        let free_before_clear = index.stats().runs_free;
        index.apply_cleared(w, &mut map);
        let stats_cleared = index.stats();
        assert_eq!(stats_cleared.runs_live, 0);
        assert_eq!(stats_cleared.runs_free, free_before_clear + depth);
        assert_eq!(words_in_use(&index), words_before);
    }
}

#[test]
fn apply_removals_edge_cases_absent_gone_and_forwarded_forgot() {
    let index = ChainIndex::with_max_workers(16);
    let a = index.intern_worker("a").expect("a");
    let b = index.intern_worker("b").expect("b");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..12).map(|p| content(50, p)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(a, &blocks, None, &mut map_a).expect("a");
    index.apply_stored(b, &blocks, None, &mut map_b).expect("b");

    index.apply_removed(a, &[SequenceHash(0xdead_beef)], &mut map_a);
    assert_eq!(index.worker_block_count(a), 12);
    assert!(!index.apply_removals(
        a,
        vec![BlockRef {
            run: GONE,
            offset: 0
        }]
    ));
    assert_eq!(index.worker_block_count(a), 12);

    index.apply_removed(b, &[blocks[3].seq_hash], &mut map_b);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    index.apply_removed(a, &[blocks[7].seq_hash], &mut map_a);
    assert_eq!(index.worker_block_count(a), 0);
    assert!(map_a.is_empty());
    assert_eq!(scores(&index, &chain), vec![(b, 3)]);
}

#[test]
fn remove_from_run_skips_dead_wrong_generation_and_non_holder() {
    let index = ChainIndex::with_max_workers(8);
    let holder = index.intern_worker("holder").expect("holder");
    let bystander = index.intern_worker("bystander").expect("bystander");
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..6).map(|p| content(60, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(holder, &blocks, None, &mut map)
        .expect("store");
    let run_id = map.get(blocks[0].seq_hash).expect("mapped").run;
    let live_gen = index.slab.run(run_id).generation();

    let mut work = Vec::new();
    let mut freed = FreedRuns::Empty;
    let mut wrong_gen_offsets = vec![0];
    assert!(!index.remove_from_run(
        holder,
        run_id,
        Some(live_gen.wrapping_add(1)),
        &mut wrong_gen_offsets,
        &mut work,
        &mut freed,
    ));
    assert_eq!(index.worker_block_count(holder), 6);

    let mut bystander_offsets = vec![3, 1];
    assert!(!index.remove_from_run(
        bystander,
        run_id,
        None,
        &mut bystander_offsets,
        &mut work,
        &mut freed,
    ));
    assert_eq!(bystander_offsets, vec![3, 1]);
    assert_eq!(index.worker_block_count(holder), 6);

    let all: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(holder, &all, &mut map);
    assert!(index.slab.writer(run_id).meta.lock().dead);
    let mut dead_offsets = vec![3, 1];
    assert!(!index.remove_from_run(
        holder,
        run_id,
        None,
        &mut dead_offsets,
        &mut work,
        &mut freed,
    ));
    assert_eq!(dead_offsets, vec![3, 1]);
}

#[test]
fn removing_deep_segmented_chain_in_one_batch_avoids_deep_recursion() {
    let depth = 2_000usize;
    let lengths = vec![1usize; depth];
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let words_before = words_in_use(&index);
    let mut map = ChainBlockMap::default();
    let (_, blocks) = build_segmented_chain(&index, w, &mut map, 70, &lengths);
    let stats_before = index.stats();
    assert_eq!(stats_before.runs_live, depth);
    let all: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();

    let (index, map) = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            index.apply_removed(w, &all, &mut map);
            (index, map)
        })
        .expect("spawn")
        .join()
        .expect("join");

    assert!(map.is_empty());
    let stats_after = index.stats();
    assert_eq!(stats_after.runs_live, 0);
    assert_eq!(stats_after.runs_died, stats_before.runs_died + depth);
    assert_eq!(stats_after.runs_free, stats_before.runs_free + depth);
    assert_eq!(words_in_use(&index), words_before);
    assert!(index.debug_blocks().is_empty());
}

#[test]
fn forwarded_suffix_removal_frees_slab_slot_before_earlier_run_split() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let chain_a: Vec<ContentHash> = (0..4).map(|p| content(71, p)).collect();
    let chain_b: Vec<ContentHash> = (0..4).map(|p| content(72, p)).collect();
    let blocks_a = blocks_of(&chain_a);
    let blocks_b = blocks_of(&chain_b);
    let mut reference = ReferenceIndexer::new();

    index
        .apply_stored(w, &blocks_a, None, &mut map)
        .expect("store a");
    reference
        .apply_stored(w, &blocks_a, None)
        .expect("ref store a");
    index
        .apply_stored(w, &blocks_b, None, &mut map)
        .expect("store b");
    reference
        .apply_stored(w, &blocks_b, None)
        .expect("ref store b");

    index.apply_removed(w, &[blocks_b[1].seq_hash], &mut map);
    reference.apply_removed(w, &[blocks_b[1].seq_hash]);
    assert_eq!(index.stats().runs_free, 0);

    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let batch = [
        blocks_a[1].seq_hash,
        blocks_b[2].seq_hash,
        blocks_b[3].seq_hash,
    ];
    index.apply_removed(w, &batch, &mut map);
    reference.apply_removed(w, &batch);

    assert_eq!(index.worker_block_count(w), 4);
    assert_eq!(map.len(), 4);
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(scores(&index, &chain_a), vec![(w, 1)]);
    assert_eq!(scores(&index, &chain_b), vec![(w, 1)]);
}

#[test]
fn lock_free_store_plan_reuses_held_state_and_preserves_landing_mismatches() {
    let index = ChainIndex::with_max_workers(8);
    let mut reference = ReferenceIndexer::new();
    let a = index.intern_worker("a").expect("a");
    let b = index.intern_worker("b").expect("b");
    let c = index.intern_worker("c").expect("c");
    let d = index.intern_worker("d").expect("d");
    let (mut ma, mut mb, mut mc) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let chain: Vec<ContentHash> = (0..4).map(|p| content(73, p)).collect();
    let blocks = blocks_of(&chain);
    let mut branch = chain[..3].to_vec();
    branch.push(content(74, 3));
    let branch_blocks = blocks_of(&branch);

    index.apply_stored(a, &blocks, None, &mut ma).expect("a");
    reference.apply_stored(a, &blocks, None).expect("ref a");
    index
        .apply_stored(c, &branch_blocks, None, &mut mc)
        .expect("c");
    reference
        .apply_stored(c, &branch_blocks, None)
        .expect("ref c");
    index
        .apply_stored(b, &blocks[..2], None, &mut mb)
        .expect("b");
    reference
        .apply_stored(b, &blocks[..2], None)
        .expect("ref b");

    let run_id = ma.get(blocks[0].seq_hash).expect("run").run;
    let (run, writer, coverage) = index.slab.run_writer_and_coverage(run_id);
    let (window, _) = run.snapshot_full(writer);
    assert_eq!(index.held_in(coverage, &window, a), 4);
    assert_eq!(index.held_in(coverage, &window, b), 2);
    assert_eq!(index.held_in(coverage, &window, d), 0);
    {
        let mut meta = writer.meta.lock();
        let mut pending = PendingRuns::Empty;
        assert!(matches!(
            index.store_in_run(
                a,
                run_id,
                run,
                writer,
                coverage,
                &mut meta,
                0,
                &blocks,
                0,
                &mut pending,
            ),
            InRun::Done
        ));
    }

    let child_id = mc.get(branch_blocks[3].seq_hash).expect("child").run;
    let (child_run, child_writer, child_cov) = index.slab.run_writer_and_coverage(child_id);
    let (child_win, _) = child_run.snapshot_full(child_writer);
    assert_eq!(index.held_in(child_cov, &child_win, d), 0);

    let diverge_at_held = [StoredBlock {
        seq_hash: blocks[2].seq_hash,
        content_hash: content(75, 2),
    }];
    index
        .apply_stored(b, &diverge_at_held, Some(blocks[1].seq_hash), &mut mb)
        .expect("b diverge at held");
    reference
        .apply_stored(b, &diverge_at_held, Some(blocks[1].seq_hash))
        .expect("ref b diverge at held");
    assert_eq!(index.stats().landing_mismatches, 0);
    assert_eq!(scores(&index, &chain), vec![(a, 4), (b, 2), (c, 3)]);
    assert_eq!(
        scores(&index, &[chain[0], chain[1], content(75, 2)]),
        vec![(a, 2), (b, 3), (c, 2)]
    );
    assert_eq!(index.debug_blocks(), reference.blocks());

    let chain2: Vec<ContentHash> = (0..4).map(|p| content(77, p)).collect();
    let blocks2 = blocks_of(&chain2);
    let mut branch2 = chain2[..3].to_vec();
    branch2.push(content(78, 3));
    let branch2_blocks = blocks_of(&branch2);
    index.apply_stored(a, &blocks2, None, &mut ma).expect("a2");
    reference.apply_stored(a, &blocks2, None).expect("ref a2");
    index
        .apply_stored(c, &branch2_blocks, None, &mut mc)
        .expect("c2");
    reference
        .apply_stored(c, &branch2_blocks, None)
        .expect("ref c2");
    index
        .apply_stored(b, &blocks2[..2], None, &mut mb)
        .expect("b2");
    reference
        .apply_stored(b, &blocks2[..2], None)
        .expect("ref b2");

    let skip_impostor = [
        blocks2[0],
        StoredBlock {
            seq_hash: blocks2[1].seq_hash,
            content_hash: content(79, 1),
        },
    ];
    index
        .apply_stored(b, &skip_impostor, None, &mut mb)
        .expect("b skip impostor");
    reference
        .apply_stored(b, &skip_impostor, None)
        .expect("ref b skip impostor");
    assert_eq!(index.stats().landing_mismatches, 0);
    assert_eq!(scores(&index, &chain2), vec![(a, 4), (b, 1), (c, 3)]);
    assert_eq!(
        scores(&index, &[chain2[0], content(79, 1)]),
        vec![(a, 1), (b, 2), (c, 1)]
    );
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn drop_worker_skips_recycled_slot_and_deduplicates_forwarded_suffix() {
    use std::sync::atomic::AtomicBool;
    let index = Arc::new(ChainIndex::with_max_workers(8));
    let w = index.intern_worker("w").expect("w");
    let u = index.intern_worker("u").expect("u");
    let (mut mw, mut mu, mut other_mw) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );

    let chain: Vec<ContentHash> = (0..5).map(|p| content(81, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks[..4], None, &mut mw)
        .expect("w");
    index
        .apply_stored(u, &blocks[..4], None, &mut mu)
        .expect("u");
    index.apply_removed(u, &[blocks[1].seq_hash], &mut mu);
    index.apply_removed(
        u,
        &[blocks[0].seq_hash, blocks[2].seq_hash, blocks[3].seq_hash],
        &mut mu,
    );
    index
        .apply_stored(w, &blocks[4..], Some(blocks[3].seq_hash), &mut mw)
        .expect("w extend suffix");
    let prefix_id = mw.get(blocks[0].seq_hash).expect("prefix").run;
    let suffix_id = mw.get(blocks[4].seq_hash).expect("suffix").run;
    assert_ne!(prefix_id, suffix_id);
    let suffix_gen = index.slab.run(suffix_id).generation();

    let probe_blocks = blocks_of(&[content(82, 0)]);
    index
        .apply_stored(w, &probe_blocks, None, &mut mw)
        .expect("probe");
    let probe_id = mw.get(probe_blocks[0].seq_hash).expect("probe id").run;

    let blocker_blocks = blocks_of(&[content(83, 0)]);
    index
        .apply_stored(w, &blocker_blocks, None, &mut mw)
        .expect("blocker");
    let blocker_id = mw.get(blocker_blocks[0].seq_hash).expect("blocker id").run;

    let other_chain: Vec<ContentHash> = (0..4).map(|p| content(84, p)).collect();
    let other_blocks = blocks_of(&other_chain);
    index
        .apply_stored(u, &other_blocks, None, &mut mu)
        .expect("u other");
    index
        .apply_stored(w, &other_blocks[..3], None, &mut other_mw)
        .expect("w other partial");

    let mut clear_map = ChainBlockMap::default();
    for k in 1u64..=4 {
        clear_map.insert(SequenceHash(k), BlockRef { run: 0, offset: 0 });
    }
    let keys: Vec<SequenceHash> = clear_map.iter().map(|(k, _)| k).collect();
    assert_eq!(keys.len(), 4);
    clear_map.insert(
        keys[0],
        BlockRef {
            run: suffix_id,
            offset: 0,
        },
    );
    clear_map.insert(
        keys[1],
        BlockRef {
            run: blocker_id,
            offset: 0,
        },
    );
    clear_map.insert(
        keys[2],
        BlockRef {
            run: GONE,
            offset: 0,
        },
    );
    clear_map.insert(
        keys[3],
        BlockRef {
            run: probe_id,
            offset: 0,
        },
    );
    let places: Vec<u32> = clear_map.places().map(|at| at.run).collect();
    assert_eq!(places, vec![suffix_id, blocker_id, GONE, probe_id]);

    let free_before = index.slab.free.len();
    let done = Arc::new(AtomicBool::new(false));
    let guard = index.slab.writer(blocker_id).meta.lock();
    let t = {
        let index = Arc::clone(&index);
        let done = Arc::clone(&done);
        std::thread::spawn(move || {
            index.apply_cleared(w, &mut clear_map);
            done.store(true, Ordering::Release);
        })
    };

    for _ in 0..10_000_000 {
        if index.slab.free.len() > free_before || done.load(Ordering::Acquire) {
            break;
        }
        std::thread::yield_now();
    }
    if index.slab.free.len() == free_before || done.load(Ordering::Acquire) {
        drop(guard);
        let _ = t.join();
        panic!("clear thread did not park on blocker after freeing probe");
    }

    let filler_blocks = blocks_of(&[content(85, 0)]);
    index
        .apply_stored(u, &filler_blocks, None, &mut mu)
        .expect("u filler");
    assert_eq!(index.slab.free.len(), free_before);

    index.apply_removed(
        w,
        &[blocks[2].seq_hash, blocks[3].seq_hash, blocks[4].seq_hash],
        &mut mw,
    );
    assert!(index.slab.writer(suffix_id).meta.lock().dead);
    assert_eq!(index.slab.free.len(), free_before + 1);

    index.apply_removed(u, &[other_blocks[1].seq_hash], &mut mu);
    let recycled_id = index
        .resolve(mu.get(other_blocks[2].seq_hash).expect("d2"))
        .expect("recycled live")
        .0
        .run;
    assert_eq!(recycled_id, suffix_id);
    assert_eq!(index.slab.run(suffix_id).generation(), suffix_gen + 1);
    assert!(has(index.slab.coverage(suffix_id), u));
    assert_eq!(scores(&index, &other_chain), vec![(w, 3), (u, 1)]);

    let w_blocks_before = index.worker_block_count(w);
    let distinct_before = index.entry_count();
    drop(guard);
    t.join().expect("clear thread");

    assert!(has(index.slab.coverage(suffix_id), u));
    assert_eq!(scores(&index, &other_chain), vec![(w, 3), (u, 1)]);
    assert_eq!(index.worker_block_count(w), w_blocks_before - 1);
    assert_eq!(index.entry_count(), distinct_before - 1);

    let index2 = ChainIndex::with_max_workers(32);
    let a = index2.intern_worker("a").expect("a");
    let b = index2.intern_worker("b").expect("b");
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain2: Vec<ContentHash> = (0..5).map(|p| content(86, p)).collect();
    let blocks2 = blocks_of(&chain2);
    index2
        .apply_stored(a, &blocks2[..4], None, &mut ma)
        .expect("a");
    index2
        .apply_stored(b, &blocks2[..4], None, &mut mb)
        .expect("b");
    index2.apply_removed(b, &[blocks2[1].seq_hash], &mut mb);
    index2.apply_cleared(b, &mut mb);
    index2
        .apply_stored(a, &blocks2[4..], Some(blocks2[3].seq_hash), &mut ma)
        .expect("a extend suffix");
    assert_ne!(
        ma.get(blocks2[0].seq_hash).expect("p2").run,
        ma.get(blocks2[4].seq_hash).expect("s2").run
    );
    index2.apply_cleared(a, &mut ma);
    assert_eq!(index2.worker_block_count(a), 0);
    assert_eq!(index2.stats().runs_live, 0);
    assert_eq!(index2.stats().blocks_live, 0);

    let chain3: Vec<ContentHash> = (0..4).map(|p| content(87, p)).collect();
    let blocks3 = blocks_of(&chain3);
    index2.apply_stored(a, &blocks3, None, &mut ma).expect("a3");
    index2.apply_removed(a, &[blocks3[2].seq_hash, blocks3[3].seq_hash], &mut ma);
    let run3 = ma.get(blocks3[0].seq_hash).expect("run3").run;
    let mut extra_maps = Vec::new();
    for i in 0..PARTIAL_CAP {
        let wi = index2
            .intern_worker(&format!("p-{i}"))
            .expect("partial worker");
        let mut mi = ChainBlockMap::default();
        index2
            .apply_stored(wi, &blocks3[..2], None, &mut mi)
            .expect("partial store");
        extra_maps.push((wi, mi));
    }
    let forwards3 = index2.slab.writer(run3).forwards.load(Ordering::Relaxed);
    assert!(index2
        .arena
        .forward_records(forwards3)
        .iter()
        .any(|&(_, suffix, _)| suffix == GONE));
    index2.apply_cleared(a, &mut ma);
    assert_eq!(index2.worker_block_count(a), 0);
    for (wi, mut mi) in extra_maps {
        index2.apply_cleared(wi, &mut mi);
    }
    assert_eq!(index2.stats().runs_live, 0);
    assert_eq!(index2.stats().blocks_live, 0);
}

#[test]
fn drop_worker_wraps_low_version_and_reincarnate_inits_coverage_in_step() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let u = index.intern_worker("u").expect("u");
    let (mut mw, mut mu) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..3).map(|p| content(88, p)).collect();
    let blocks = blocks_of(&chain);

    index
        .apply_stored(w, &blocks[..2], None, &mut mw)
        .expect("w parent");
    index
        .apply_stored(u, &blocks[..2], None, &mut mu)
        .expect("u parent");
    index
        .apply_stored(w, &blocks[2..], Some(blocks[1].seq_hash), &mut mw)
        .expect("w child");
    index.apply_cleared(u, &mut mu);

    let parent_id = mw.get(blocks[0].seq_hash).expect("parent").run;
    let child_id = mw.get(blocks[2].seq_hash).expect("child").run;
    assert_ne!(parent_id, child_id);
    assert_eq!(
        index.slab.writer(child_id).parent.load(Ordering::Relaxed),
        parent_id
    );
    assert_eq!(
        index
            .arena
            .table_live(index.slab.run(parent_id).children.load(Ordering::Relaxed)),
        1
    );

    index
        .slab
        .run(parent_id)
        .version
        .store((3u64 << 32) | (SEQ_MASK - 1), Ordering::Relaxed);

    let mut clear_map = ChainBlockMap::default();
    clear_map.insert(SequenceHash(1), BlockRef { run: 0, offset: 0 });
    clear_map.insert(SequenceHash(2), BlockRef { run: 0, offset: 0 });
    let keys: Vec<SequenceHash> = clear_map.iter().map(|(k, _)| k).collect();
    assert_eq!(keys.len(), 2);
    clear_map.insert(
        keys[0],
        BlockRef {
            run: parent_id,
            offset: 0,
        },
    );
    clear_map.insert(
        keys[1],
        BlockRef {
            run: child_id,
            offset: 0,
        },
    );
    let places: Vec<u32> = clear_map.places().map(|at| at.run).collect();
    assert_eq!(places, vec![parent_id, child_id]);

    index.apply_cleared(w, &mut clear_map);

    assert_eq!(index.slab.run(parent_id).generation(), 3);
    assert_eq!(
        index.slab.run(parent_id).version.load(Ordering::Relaxed),
        (3u64 << 32) | 2
    );
    assert!(index.slab.writer(parent_id).meta.lock().dead);
    assert!(!has(index.slab.coverage(parent_id), w));
    assert_eq!(index.worker_block_count(w), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
    assert_eq!(index.stats().blocks_live, 0);

    let slab = RunSlab::new(1);
    let window = Window {
        block: 10,
        base: 0,
        engine: 20,
        len: 3,
        children: NONE,
        partials: NONE,
        forwards: NONE,
    };
    let id = slab.alloc(0, ROOT, window).expect("fresh slot");
    let (run, writer, _) = slab.run_writer_and_coverage(id);
    run.version
        .store((3u64 << 32) | (SEQ_MASK - 1), Ordering::Relaxed);
    writer.meta.lock().dead = true;
    slab.free.push(id);
    let mut observed = None;
    let recycled = slab
        .alloc_with(1, ROOT, window, |cov| {
            assert!(writer.meta.try_lock().is_none());
            observed = Some(run.version.load(Ordering::Relaxed));
            set(cov, 0);
        })
        .expect("recycled slot");
    assert_eq!(recycled, id);
    assert_eq!(observed, Some((4u64 << 32) | SEQ_MASK));
    assert!(!writer.meta.lock().dead);
    assert_eq!(run.version.load(Ordering::Relaxed), 4u64 << 32);
    assert_eq!(run.generation(), 4);
    assert!(has(slab.coverage(id), 0));
}

fn arena_fn_body<'a>(source: &'a str, signature: &str) -> &'a str {
    let (_, after) = source
        .split_once(signature)
        .unwrap_or_else(|| panic!("{signature} missing from arena.rs"));
    let open = after.find('{').expect("opening brace");
    let mut depth = 0usize;
    for (offset, ch) in after[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &after[open..=open + offset];
                }
            }
            _ => {}
        }
    }
    panic!("unclosed brace in {signature}");
}

#[test]
fn in_place_table_shape_loads_use_acquire_ordering() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/chain_index/arena.rs"
    ));
    for (reader, writer) in [
        ("fn partials_shape(", "fn partial_put("),
        ("fn forwards_shape(", "fn forwards_push("),
    ] {
        let reader_body = arena_fn_body(source, reader);
        assert!(
            reader_body.contains(".load(Ordering::Acquire)"),
            "{reader} must load its header with Ordering::Acquire:\n{reader_body}"
        );
        assert!(
            !reader_body.contains(".load(Ordering::Relaxed)"),
            "{reader} must not load its header with Ordering::Relaxed:\n{reader_body}"
        );
        let writer_body = arena_fn_body(source, writer);
        assert!(
            writer_body.contains("Ordering::Release"),
            "{writer} must publish its header with Ordering::Release:\n{writer_body}"
        );
    }
}

#[test]
fn concurrent_in_place_partial_updates_never_duplicate_or_drop_holders() {
    use std::sync::{atomic::AtomicBool, Barrier};

    struct DoneGuard<'a>(&'a AtomicBool);
    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let index = ChainIndex::with_max_workers(16);
    let chain: Vec<ContentHash> = (0..12).map(|p| content(91, p)).collect();
    let blocks = blocks_of(&chain);
    let hashes: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();

    let anchor = index.intern_worker("anchor").expect("id");
    let mut anchor_map = ChainBlockMap::default();
    index
        .apply_stored(anchor, &blocks, None, &mut anchor_map)
        .expect("anchor");

    let pinned_cutoffs = [3usize, 4, 5, 6];
    let mut pinned = Vec::with_capacity(pinned_cutoffs.len());
    let mut pinned_maps = Vec::with_capacity(pinned_cutoffs.len());
    for (i, &cutoff) in pinned_cutoffs.iter().enumerate() {
        let id = index.intern_worker(&format!("pinned-{i}")).expect("id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(id, &blocks[..cutoff], None, &mut map)
            .expect("pinned");
        pinned.push((id, cutoff as u32));
        pinned_maps.push(map);
    }

    let churn0 = index.intern_worker("churn-0").expect("id");
    let churn1 = index.intern_worker("churn-1").expect("id");
    let mut map0 = ChainBlockMap::default();
    let mut map1 = ChainBlockMap::default();
    index
        .apply_stored(churn0, &blocks[..2], None, &mut map0)
        .expect("churn0 init");

    let run_id = anchor_map.get(blocks[0].seq_hash).expect("mapped").run;
    let run = index.slab.run(run_id);
    let table_before = run.partials.load(Ordering::Acquire);
    let version_before = run.version.load(Ordering::Acquire);
    let (slots_before, used_before) = index.arena.partials_shape(table_before);
    assert!(used_before < slots_before, "expected in-place partial room");

    index.apply_removed(churn0, &hashes[..2], &mut map0);
    index
        .apply_stored(churn0, &blocks[..8], None, &mut map0)
        .expect("churn0 re-store");
    assert_eq!(run.version.load(Ordering::Acquire), version_before);
    assert_eq!(run.partials.load(Ordering::Acquire), table_before);
    assert_eq!(index.arena.partials_shape(table_before).1, used_before + 1);

    let mut steady_mask = 1u64 << anchor;
    for &(id, _) in &pinned {
        steady_mask |= 1u64 << id;
    }
    let done = AtomicBool::new(false);
    let lookups = AtomicUsize::new(0);
    let gate = Barrier::new(4);

    std::thread::scope(|scope| {
        let mut readers = Vec::new();
        for reader in 0..2u64 {
            let (index, chain, pinned, done, lookups, gate) =
                (&index, &chain, &pinned, &done, &lookups, &gate);
            readers.push(scope.spawn(move || {
                gate.wait();
                let mut round = reader + 1;
                loop {
                    let ended = done.load(Ordering::Acquire);
                    let mut seen = 0u64;
                    index.score_into(
                        chain,
                        |c| c.0,
                        false,
                        |worker, score| {
                            let bit = 1u64 << worker;
                            assert_eq!(seen & bit, 0, "duplicate worker {worker} in score_into");
                            seen |= bit;
                            if worker == anchor {
                                assert_eq!(score, 12);
                            } else if let Some(&(_, expected)) =
                                pinned.iter().find(|&&(id, _)| id == worker)
                            {
                                assert_eq!(score, expected);
                            } else {
                                assert!(
                                    worker == churn0 || worker == churn1,
                                    "unexpected worker {worker}"
                                );
                                assert!(score == 2 || score == 8, "unexpected cutoff {score}");
                            }
                        },
                    );
                    assert_eq!(seen & steady_mask, steady_mask, "missed a steady holder");

                    let mut early_seen = 0u64;
                    index.score_into(
                        chain,
                        |c| c.0,
                        true,
                        |worker, score| {
                            let bit = 1u64 << worker;
                            assert_eq!(early_seen & bit, 0, "duplicate worker {worker} early_exit");
                            early_seen |= bit;
                            assert_eq!(score, 1);
                        },
                    );
                    assert_eq!(early_seen & steady_mask, steady_mask);

                    let (kept, _) = deepest(index, chain, &EVERY, 16, round);
                    assert!(
                        kept.windows(2).all(|pair| pair[0].0 != pair[1].0),
                        "duplicate worker in deepest_into: {kept:?}"
                    );
                    assert!(kept.contains(&(anchor, 12)));
                    for &entry in pinned {
                        assert!(kept.contains(&entry), "missing {entry:?} in {kept:?}");
                    }

                    lookups.fetch_add(1, Ordering::Relaxed);
                    round += 2;
                    if ended {
                        break;
                    }
                }
            }));
        }

        let mut writers = Vec::new();
        for (worker, map, initial) in [(churn0, &mut map0, 8usize), (churn1, &mut map1, 0usize)] {
            let (index, blocks, hashes, gate) = (&index, &blocks, &hashes, &gate);
            writers.push(scope.spawn(move || {
                gate.wait();
                let mut held = initial;
                for round in 0..2_000usize {
                    if held > 0 {
                        index.apply_removed(worker, &hashes[..held], map);
                    }
                    let next = if round % 2 == 0 { 2 } else { 8 };
                    index
                        .apply_stored(worker, &blocks[..next], None, map)
                        .expect("churn store");
                    held = next;
                }
            }));
        }

        {
            let _guard = DoneGuard(&done);
            for handle in writers {
                handle.join().expect("writer thread");
            }
        }
        for handle in readers {
            handle.join().expect("reader thread");
        }
    });

    assert!(lookups.load(Ordering::Relaxed) > 0);
    assert_eq!(index.stats().splits_by_prefix_holders, 0);
    assert_eq!(index.stats().moved_hashes, 0);

    let mut reference = ReferenceIndexer::new();
    reference.apply_stored(anchor, &blocks, None).expect("ref");
    for &(id, cutoff) in &pinned {
        reference
            .apply_stored(id, &blocks[..cutoff as usize], None)
            .expect("ref pinned");
    }
    for worker in [churn0, churn1] {
        reference
            .apply_stored(worker, &blocks[..8], None)
            .expect("ref churn");
    }
    assert_eq!(index.debug_blocks(), reference.blocks());
    let mut expected_scores: Vec<(u32, u32)> = reference.find_matches(&chain).into_iter().collect();
    expected_scores.sort_unstable();
    assert_eq!(scores(&index, &chain), expected_scores);
}

mod internal_invariants;

fn promote(index: &ChainIndex, run_id: u32) {
    let gen = index.slab.run(run_id).generation();
    for _ in 0..PROMOTE_MISSES {
        drop(index.lock_slow(run_id, gen));
    }
}

fn direct_hinted(index: &ChainIndex, v: u64) -> bool {
    v & HOT_DIRECT != 0 && index.slab.hot_get(v).is_some_and(HotCoverage::hinted)
}

fn assert_blocks_in_drain(pin: &AtomicU32, run_id: u32, op: impl FnOnce() + Send) {
    use std::sync::atomic::AtomicBool;
    struct ClearPin<'a>(&'a AtomicU32);
    impl Drop for ClearPin<'_> {
        fn drop(&mut self) {
            self.0.store(GONE, Ordering::SeqCst);
        }
    }
    struct MarkDone<'a>(&'a AtomicBool);
    impl Drop for MarkDone<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let hits = Arc::new(AtomicUsize::new(0));
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let guard = ClearPin(pin);
        pin.store(run_id, Ordering::SeqCst);
        let child_hits = Arc::clone(&hits);
        let done_ref = &done;
        scope.spawn(move || {
            let _done = MarkDone(done_ref);
            with_drain_busy_hook(run_id, child_hits, op);
        });
        let mut observed = false;
        for _ in 0..2_000_000 {
            if hits.load(Ordering::Acquire) >= 2 {
                observed = true;
                break;
            }
            if done.load(Ordering::Acquire) {
                break;
            }
            std::thread::yield_now();
        }
        assert!(observed, "drain_hot did not observe busy slot for {run_id}");
        for _ in 0..64 {
            assert!(!done.load(Ordering::Acquire));
            std::thread::yield_now();
        }
        drop(guard);
    });
    assert!(done.load(Ordering::Acquire));
}

fn assert_does_not_block_in_drain(pin: &AtomicU32, run_id: u32, op: impl FnOnce() + Send) {
    use std::{sync::mpsc, time::Duration};
    struct ClearPin<'a>(&'a AtomicU32);
    impl Drop for ClearPin<'_> {
        fn drop(&mut self) {
            self.0.store(GONE, Ordering::SeqCst);
        }
    }
    let (tx, rx) = mpsc::channel();
    let mut finished = false;
    std::thread::scope(|scope| {
        let guard = ClearPin(pin);
        pin.store(run_id, Ordering::SeqCst);
        scope.spawn(move || {
            op();
            let _ = tx.send(());
        });
        finished = rx.recv_timeout(Duration::from_secs(5)).is_ok();
        drop(guard);
    });
    assert!(finished, "cold drain_hot blocked on pinned run {run_id}");
}

#[test]
fn hot_run_covers_whole_run_edge_cases() {
    let mut asc: Vec<u32> = (0..8).collect();
    assert!(covers_whole_run(&mut asc, 8));
    let mut desc: Vec<u32> = (0..8).rev().collect();
    assert!(covers_whole_run(&mut desc, 8));
    let mut shuf = vec![3, 0, 2, 1, 2];
    assert!(covers_whole_run(&mut shuf, 4));
    let mut gap = vec![0, 1, 3, 3];
    assert!(!covers_whole_run(&mut gap, 4));
    let mut no_fixed = vec![3, 2, 1, 1];
    assert!(!covers_whole_run(&mut no_fixed, 4));
    let mut zeros = vec![0, 0, 0, 0];
    assert!(!covers_whole_run(&mut zeros, 4));
    let mut over: Vec<u32> = (0..8).collect();
    assert!(!covers_whole_run(&mut over, 4));
    let mut short = vec![0, 1, 2];
    assert!(!covers_whole_run(&mut short, 4));
    let mut one = vec![0];
    assert!(covers_whole_run(&mut one, 1));
    let mut one_bad = vec![1];
    assert!(!covers_whole_run(&mut one_bad, 1));
}

#[test]
fn hot_run_join_leave_mode_switch_witness_handoff_and_unlink() {
    let index = ChainIndex::with_max_workers(64);
    let chain: Vec<ContentHash> = (0..8).map(|p| content(90, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    let v = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert!(hot_slot(v).is_some());
    assert!(v & HOT_DIRECT != 0);
    assert_eq!(
        index
            .slab
            .hot_get(v)
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w0
    );

    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");
    assert!(index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT != 0);
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w1, 8)]);
    assert!(index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT != 0);
    assert!(index
        .slab
        .hot_get(index.slab.run(run_id).version.load(Ordering::Relaxed))
        .expect("hot")
        .hinted());

    index.apply_stored(w2, &blocks, None, &mut m2).expect("s2");
    assert!(index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT == 0);
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w1, 8), (w2, 8)]);
    assert_eq!(index.current_size(), 24);
    assert_eq!(index.entry_count(), 8);

    index.apply_removed(w1, &seqs, &mut m1);
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w2, 8)]);
    assert_eq!(index.worker_block_count(w1), 0);

    index.apply_removed(w0, &seqs, &mut m0);
    assert_eq!(scores(&index, &chain), vec![(w2, 8)]);
    assert_eq!(
        index
            .slab
            .hot_get(index.slab.run(run_id).version.load(Ordering::Relaxed))
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w2
    );

    index.apply_removed(w2, &seqs, &mut m2);
    assert!(scores(&index, &chain).is_empty());
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
    assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_none());

    let chain_d: Vec<ContentHash> = (0..6).map(|p| content(93, p)).collect();
    let bl_d = blocks_of(&chain_d);
    let sq_d: Vec<SequenceHash> = bl_d.iter().map(|b| b.seq_hash).collect();
    index.apply_stored(w0, &bl_d, None, &mut m0).expect("d0");
    let rd = m0.get(bl_d[0].seq_hash).expect("rd").run;
    promote(&index, rd);
    index.apply_stored(w1, &bl_d, None, &mut m1).expect("d1");
    index.apply_removed(w0, &sq_d, &mut m0);
    assert!(index.slab.run(rd).version.load(Ordering::Relaxed) & HOT_DIRECT != 0);
    assert_eq!(scores(&index, &chain_d), vec![(w1, 6)]);
    index
        .apply_stored(w2, &bl_d[..3], None, &mut m2)
        .expect("d2");
    assert_eq!(scores(&index, &chain_d), vec![(w1, 6), (w2, 3)]);
    index.apply_removed(w2, &sq_d[..3], &mut m2);
    index.apply_removed(w1, &sq_d, &mut m1);
}

#[test]
fn hot_run_split_clear_remove_worker_and_reincarnation() {
    let index = ChainIndex::with_max_workers(64);
    let chain: Vec<ContentHash> = (0..8).map(|p| content(91, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let w3 = index.intern_worker("w3").expect("w3");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();
    let mut m3 = ChainBlockMap::default();

    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    let gen0 = index.slab.run(run_id).generation();
    promote(&index, run_id);
    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");
    index.apply_stored(w2, &blocks, None, &mut m2).expect("s2");
    index.apply_stored(w3, &blocks, None, &mut m3).expect("s3");

    index.apply_removed(w1, &[blocks[3].seq_hash], &mut m1);
    assert_eq!(
        scores(&index, &chain),
        vec![(w0, 8), (w1, 3), (w2, 8), (w3, 8)]
    );

    index.apply_removed(w2, &seqs, &mut m2);
    assert_eq!(index.worker_block_count(w2), 0);
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w1, 3), (w3, 8)]);

    index.apply_cleared(w0, &mut m0);
    assert_eq!(index.worker_block_count(w0), 0);
    assert_eq!(scores(&index, &chain), vec![(w1, 3), (w3, 8)]);

    index.remove_worker(w3, m3);
    assert_eq!(scores(&index, &chain), vec![(w1, 3)]);
    index.apply_cleared(w1, &mut m1);
    assert_eq!(index.stats().runs_live, 0);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);

    let chain2: Vec<ContentHash> = (0..6).map(|p| content(92, p)).collect();
    let blocks2 = blocks_of(&chain2);
    let w4 = index.intern_worker("w4").expect("w4");
    let mut m4 = ChainBlockMap::default();
    index.apply_stored(w4, &blocks2, None, &mut m4).expect("s4");
    let reused = m4.get(blocks2[0].seq_hash).expect("reused").run;
    assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_none());
    let reincarnated = u32::from(reused == run_id);
    assert_eq!(index.slab.run(run_id).generation(), gen0 + reincarnated);
    if reused != run_id {
        let chain3: Vec<ContentHash> = (0..6).map(|p| content(94, p)).collect();
        let blocks3 = blocks_of(&chain3);
        index
            .apply_stored(w4, &blocks3, None, &mut m4)
            .expect("s4_2");
        assert_eq!(m4.get(blocks3[0].seq_hash).expect("reused2").run, run_id);
        assert_eq!(index.slab.run(run_id).generation(), gen0 + 1);
        assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_none());
    }
    assert_eq!(scores(&index, &chain2), vec![(w4, 6)]);
}

#[test]
fn hot_run_pool_cap_exceeds_64_and_recycles_slots() {
    let total = 64 + 13;
    let index = ChainIndex::with_max_workers(64);
    let base_slab = index.stats().slab_bytes;
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut runs = Vec::with_capacity(total);
    let mut chains = Vec::with_capacity(total);

    for k in 0..total {
        let ch: Vec<ContentHash> = (0..4).map(|p| content(200 + k as u64, p)).collect();
        let bl = blocks_of(&ch);
        index.apply_stored(w0, &bl, None, &mut m0).expect("store");
        let run_id = m0.get(bl[0].seq_hash).expect("mapped").run;
        promote(&index, run_id);
        if k == 0 {
            assert_eq!(
                index.stats().slab_bytes,
                base_slab + size_of::<HotPool>() + size_of::<HotCoverage>()
            );
        }
        runs.push(run_id);
        chains.push((ch, bl));
    }

    let full_slab = base_slab + size_of::<HotPool>() + 64 * size_of::<HotCoverage>();
    assert_eq!(index.stats().slab_bytes, full_slab);

    let mut slots = BTreeSet::new();
    let mut cold = Vec::new();
    for (idx, &run_id) in runs.iter().enumerate() {
        let v = index.slab.run(run_id).version.load(Ordering::Relaxed);
        if let Some(slot) = hot_slot(v) {
            assert!(slots.insert(slot), "duplicate hot slot {slot}");
        } else {
            cold.push(idx);
        }
    }
    assert_eq!(slots.len(), 64);
    assert_eq!(cold.len(), 13);

    for (ch, bl) in &chains {
        index.apply_stored(w1, bl, None, &mut m1).expect("join");
        assert_eq!(scores(&index, ch), vec![(w0, 4), (w1, 4)]);
    }

    for (_, bl) in chains.iter().take(5) {
        let seqs: Vec<SequenceHash> = bl.iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w0, &seqs, &mut m0);
        index.apply_removed(w1, &seqs, &mut m1);
    }
    for &idx in &cold[..5] {
        let run_id = runs[idx];
        promote(&index, run_id);
        assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_some());
    }
    assert_eq!(index.stats().slab_bytes, full_slab);
    assert_eq!(index.entry_count(), (total - 5) * 4);
}

#[test]
fn hot_run_overflow_past_64_workers_up_to_1024() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let chain: Vec<ContentHash> = (0..12).map(|p| content(500, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();

    let w0 = index.intern_worker("w0").expect("w0");
    let mut maps: Vec<(u32, ChainBlockMap)> = Vec::new();
    let mut m0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_some());
    maps.push((w0, m0));

    for i in 1..(MAX_WORDS * 64) {
        let wid = index.intern_worker(&format!("w{i}")).expect("intern");
        let mut m = ChainBlockMap::default();
        if i % 17 == 0 || matches!(i, 63 | 64 | 65 | 127 | 128 | 511 | 512 | 1022 | 1023) {
            index
                .apply_stored(wid, &blocks, None, &mut m)
                .expect("join");
            maps.push((wid, m));
        }
    }

    let expected: Vec<(u32, u32)> = maps.iter().map(|&(w, _)| (w, 12)).collect();
    assert_eq!(scores(&index, &chain), expected);
    assert_eq!(index.current_size(), maps.len() * 12);
    assert_eq!(index.entry_count(), 12);

    let mid = maps.len() / 2;
    let mid_w = maps[mid].0;
    index.apply_removed(mid_w, &[blocks[6].seq_hash], &mut maps[mid].1);
    let got = scores(&index, &chain);
    assert_eq!(got.len(), maps.len());
    assert!(got.contains(&(mid_w, 6)));
    assert!(got.contains(&(1023, 12)));

    for (w, mut m) in maps {
        index.apply_removed(w, &seqs, &mut m);
        assert_eq!(index.worker_block_count(w), 0);
    }
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn hot_run_concurrent_join_leave_splits_clears_and_readers() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize},
        Barrier,
    };
    let index = ChainIndex::with_max_workers(128);
    let chain: Vec<ContentHash> = (0..16).map(|p| content(777, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let anchor = index.intern_worker("anchor").expect("anchor");
    let mut amap = ChainBlockMap::default();
    index
        .apply_stored(anchor, &blocks, None, &mut amap)
        .expect("anchor");
    let anchor_run = amap.get(blocks[0].seq_hash).expect("anchor_run").run;
    promote(&index, anchor_run);
    assert!(hot_slot(index.slab.run(anchor_run).version.load(Ordering::Relaxed)).is_some());
    let writers: Vec<u32> = (0..10)
        .map(|i| index.intern_worker(&format!("cw{i}")).expect("w"))
        .collect();
    let splitter = index.intern_worker("splitter").expect("splitter");
    let stop = AtomicBool::new(false);
    let remaining = AtomicUsize::new(writers.len() + 1);
    let lookups = AtomicUsize::new(0);
    let start = Barrier::new(writers.len() + 4 + 1);
    struct WriterDone<'a>(&'a AtomicUsize, &'a AtomicBool, &'a ChainIndex, u32);
    impl Drop for WriterDone<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.2.active_runs[self.3 as usize].store(GONE, Ordering::SeqCst);
            }
            if std::thread::panicking() || self.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.1.store(true, Ordering::Release);
            }
        }
    }
    struct StopOnPanic<'a>(&'a AtomicBool);
    impl Drop for StopOnPanic<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.store(true, Ordering::Release);
            }
        }
    }

    std::thread::scope(|s| {
        for (idx, &w) in writers.iter().enumerate() {
            let (index, chain, blocks, seqs, stop, remaining, lookups, start) = (
                &index, &chain, &blocks, &seqs, &stop, &remaining, &lookups, &start,
            );
            s.spawn(move || {
                let _done = WriterDone(remaining, stop, index, w);
                start.wait();
                let mut map = ChainBlockMap::default();
                for round in 0..400 {
                    index
                        .apply_stored(w, blocks, None, &mut map)
                        .expect("store");
                    assert_eq!(index.find_matches(chain, false).scores.get(&w), Some(&16));
                    if idx == 0 && round % 25 == 0 {
                        index.apply_removed(w, &[seqs[7]], &mut map);
                        index.apply_cleared(w, &mut map);
                    } else if idx == 1 && round % 30 == 0 {
                        index.apply_cleared(w, &mut map);
                    } else {
                        index.apply_removed(w, seqs, &mut map);
                    }
                    assert!(map.is_empty());
                    assert_eq!(index.find_matches(chain, false).scores.get(&w), None);
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                }
                if idx == 0 {
                    while lookups.load(Ordering::Acquire) == 0 && !stop.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                    if !stop.load(Ordering::Acquire) {
                        index
                            .apply_stored(w, blocks, None, &mut map)
                            .expect("final_store");
                        assert_eq!(index.find_matches(chain, false).scores.get(&w), Some(&16));
                        index.apply_removed(w, seqs, &mut map);
                        assert!(map.is_empty());
                        assert_eq!(index.find_matches(chain, false).scores.get(&w), None);
                    }
                }
            });
        }
        for _ in 0..4 {
            let (index, chain, stop, lookups, start) = (&index, &chain, &stop, &lookups, &start);
            s.spawn(move || {
                let _guard = StopOnPanic(stop);
                start.wait();
                while !stop.load(Ordering::Acquire) {
                    let res = index.find_matches(chain, false);
                    assert_eq!(res.scores.get(&anchor), Some(&16));
                    assert!(res.scores.values().all(|&v| v <= 16));
                    lookups.fetch_add(1, Ordering::Release);
                }
            });
        }
        let _done = WriterDone(&remaining, &stop, &index, splitter);
        let mut smap = ChainBlockMap::default();
        start.wait();
        for _ in 0..80 {
            index
                .apply_stored(splitter, &blocks[..8], None, &mut smap)
                .expect("s");
            assert_eq!(
                index.find_matches(&chain, false).scores.get(&splitter),
                Some(&8)
            );
            index.apply_removed(splitter, &seqs[..8], &mut smap);
            assert_eq!(
                index.find_matches(&chain, false).scores.get(&splitter),
                None
            );
        }
    });

    assert!(lookups.load(Ordering::Acquire) > 0);
    assert_eq!(
        index.slab.run(anchor_run).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(index.current_size(), 16);
    assert_eq!(index.entry_count(), 16);
    assert_eq!(scores(&index, &chain), vec![(anchor, 16)]);
    for &w in &writers {
        assert_eq!(index.worker_block_count(w), 0);
    }
}

#[test]
fn hot_run_lock_slow_guards_and_version_wrapping() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let chain: Vec<ContentHash> = (0..6).map(|p| content(801, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    let gen0 = index.slab.run(run_id).generation();

    for _ in 0..PROMOTE_MISSES {
        drop(index.lock_slow(0, 0));
    }
    assert!(hot_slot(index.slab.run(0).version.load(Ordering::Relaxed)).is_none());

    for _ in 0..PROMOTE_MISSES {
        drop(index.lock_slow(run_id, gen0 + 1));
    }
    assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_none());
    assert!(index.slab.hot.get().is_none());

    let mut extra_maps = Vec::new();
    let mut alias_id = None;
    for k in 1..=64u64 {
        let ch: Vec<ContentHash> = (0..2).map(|p| content(810 + k, p)).collect();
        let bl = blocks_of(&ch);
        let mut m = ChainBlockMap::default();
        index.apply_stored(w0, &bl, None, &mut m).expect("extra");
        let rid = m.get(bl[0].seq_hash).expect("rid").run;
        if rid != run_id && (rid & 63) == (run_id & 63) {
            alias_id = Some(rid);
        }
        extra_maps.push((bl, m));
    }
    let alias = alias_id.expect("bucket alias");
    let alias_gen = index.slab.run(alias).generation();
    for _ in 0..(PROMOTE_MISSES - 2) {
        drop(index.lock_slow(run_id, gen0));
    }
    for _ in 0..(PROMOTE_MISSES - 2) {
        drop(index.lock_slow(alias, alias_gen));
    }
    assert!(hot_slot(index.slab.run(alias).version.load(Ordering::Relaxed)).is_none());
    assert!(index.slab.hot.get().is_none());

    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(run_id, gen0));
        assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_none());
        assert!(index.slab.hot.get().is_none());
    }
    drop(index.lock_slow(run_id, gen0));
    let v1 = index.slab.run(run_id).version.load(Ordering::Relaxed);
    let slot1 = hot_slot(v1).expect("promoted");
    assert_eq!(v1 & HOT_DIRECT, HOT_DIRECT);

    promote(&index, run_id);
    assert_eq!(
        hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)),
        Some(slot1)
    );

    let run = index.slab.run(run_id);
    let gen_v = (2u64 << 32) | (((slot1 + 1) as u64) << 25) | HOT_DIRECT | (SEQ_MASK - 1);
    run.version.store(gen_v, Ordering::Relaxed);
    assert_eq!(hot_slot(gen_v), Some(slot1));
    let w_before = index.slab.wraps.load(Ordering::Acquire);
    struct EndUpdate<'a>(RunAt<'a>);
    impl Drop for EndUpdate<'_> {
        fn drop(&mut self) {
            self.0.end_update();
        }
    }
    let odd_claims = std::thread::scope(|scope| {
        use std::{sync::mpsc, time::Duration};
        run.begin_update();
        let end_guard = EndUpdate(run);
        let odd = run.version.load(Ordering::Relaxed);
        assert_eq!(odd & SEQ_MASK, SEQ_MASK);
        assert_eq!(odd >> 32, 2);
        assert_eq!(hot_slot(odd), Some(slot1));
        assert_eq!(odd & HOT_DIRECT, HOT_DIRECT);
        let (tx, rx) = mpsc::channel();
        let idx = &index;
        scope.spawn(move || {
            let c1 = idx.insert_child(run_id, alias, 1, 42, (gen_v, w_before));
            let c2 = idx.insert_child(run_id, alias, 1, 42, (odd, w_before));
            let _ = tx.send((c1, c2));
        });
        let got = rx.recv_timeout(Duration::from_secs(5));
        if got.is_ok() {
            assert_eq!(
                index.slab.writer(run_id).inflight.load(Ordering::Acquire),
                0
            );
        }
        drop(end_guard);
        got
    });
    let (c1, c2) = odd_claims.expect("insert_child on odd version did not return in time");
    assert!(matches!(c1, Claim::Changed));
    assert!(matches!(c2, Claim::Changed));
    let wrapped = run.version.load(Ordering::Relaxed);
    assert_eq!(wrapped & SEQ_MASK, 0);
    assert_eq!(wrapped >> 32, 2);
    assert_eq!(hot_slot(wrapped), Some(slot1));
    assert_eq!(wrapped & HOT_DIRECT, HOT_DIRECT);
    let w_after = index.slab.wraps.load(Ordering::Acquire);
    assert_eq!(w_after, w_before + 1);
    assert!(!run.confirm((gen_v, w_after)));
    assert!(!run.confirm((wrapped, w_before)));
    assert!(run.confirm((wrapped, w_after)));
    assert!(matches!(
        index.insert_child(run_id, alias, 1, 42, (gen_v, w_after)),
        Claim::Changed
    ));
    assert!(matches!(
        index.insert_child(run_id, alias, 1, 42, (wrapped, w_before)),
        Claim::Changed
    ));
    assert_eq!(
        index.slab.writer(run_id).inflight.load(Ordering::Acquire),
        0
    );

    let w_nowrap = index.slab.wraps.load(Ordering::Acquire);
    for _ in 0..1000 {
        run.begin_update();
        run.end_update();
    }
    assert_eq!(index.slab.wraps.load(Ordering::Acquire), w_nowrap);

    let wrap_idx = ChainIndex::with_max_workers(16);
    let wf = wrap_idx.intern_worker("wf").expect("wf");
    let wp = wrap_idx.intern_worker("wp").expect("wp");
    let wx = wrap_idx.intern_worker("wx").expect("wx");
    let wchain: Vec<ContentHash> = (0..4).map(|p| content(897, p)).collect();
    let wbl = blocks_of(&wchain);
    let wsq: Vec<SequenceHash> = wbl.iter().map(|b| b.seq_hash).collect();
    let (mut mf, mut mp) = (ChainBlockMap::default(), ChainBlockMap::default());
    wrap_idx.apply_stored(wf, &wbl, None, &mut mf).expect("wf");
    let wrid = mf.get(wbl[0].seq_hash).expect("wrid").run;
    promote(&wrap_idx, wrid);
    wrap_idx
        .apply_stored(wp, &wbl[..2], None, &mut mp)
        .expect("wp");
    let (wrun, wwriter) = wrap_idx.slab.run_and_writer(wrid);
    let (win0, rev0) = wrun.snapshot_full(wwriter);
    assert_eq!(win0.len, 4);
    wrap_idx.apply_removed(wf, &wsq[..2], &mut mf);
    assert_eq!(wrun.len(), 2);
    let target_seq = rev0.0 & SEQ_MASK;
    {
        let _meta = wwriter.meta.lock();
        let cur = wrun.version.load(Ordering::Relaxed);
        wrun.version
            .store((cur & !SEQ_MASK) | (SEQ_MASK - 1), Ordering::Relaxed);
        wrun.begin_update();
        wrun.end_update();
        while wrun.version.load(Ordering::Relaxed) & SEQ_MASK != target_seq {
            wrun.begin_update();
            wrun.end_update();
        }
    }
    assert_eq!(wrun.version.load(Ordering::Relaxed), rev0.0);
    assert_eq!(wrap_idx.held_in(wrap_idx.slab.coverage(wrid), &win0, wp), 4);
    assert!(!wrun.confirm(rev0));
    assert!(!wrap_idx.try_hot_flip(wx, wrid, rev0, 2, true));
    wrap_idx
        .apply_stored(wp, &wbl[2..], Some(wsq[1]), &mut mp)
        .expect("wp_ext");
    assert_eq!(scores(&wrap_idx, &wchain), vec![(wp, 4)]);

    let (_, ins_rev) = wrun.snapshot();
    let ins_h = content(896, 0).0;
    let (ib, ie) = wrap_idx
        .arena
        .alloc_pair([ins_h].into_iter(), [896].into_iter(), capacity_for(1))
        .expect("pair");
    let ins_child = wrap_idx
        .slab
        .alloc(
            0,
            wrid,
            Window {
                block: ib,
                base: 0,
                engine: ie,
                len: 1,
                children: NONE,
                partials: NONE,
                forwards: NONE,
            },
        )
        .expect("ins_child");
    set(wrap_idx.slab.coverage(ins_child), wp);
    assert!(matches!(
        wrap_idx.insert_child(wrid, ins_child, 2, ins_h, ins_rev),
        Claim::Inserted
    ));
    {
        let _meta = wwriter.meta.lock();
        wrap_idx.unlink_child(wrid, wrun, wwriter, ins_child);
    }
    wrap_idx.discard_run(ins_child, wp);

    index.apply_removed(w0, &seqs, &mut m0);
    assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());
    promote(&index, run_id);
    assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());
    index.switch_hot(run_id, false);
    assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());

    let recycled_ch: Vec<ContentHash> = (0..4).map(|p| content(899, p)).collect();
    let recycled_bl = blocks_of(&recycled_ch);
    let mut mr = ChainBlockMap::default();
    index
        .apply_stored(w0, &recycled_bl, None, &mut mr)
        .expect("recycled");
    let rec_id = mr.get(recycled_bl[0].seq_hash).expect("rec").run;
    assert_eq!(rec_id, run_id);
    let rec_gen = run.generation();
    drop(index.lock_slow(rec_id, rec_gen));
    assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());
    let rec_sq: Vec<SequenceHash> = recycled_bl.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &rec_sq, &mut mr);

    run.version.store((1u64 << 32) | 4, Ordering::Relaxed);
    run.reincarnate(
        index.slab.writer(run_id),
        0,
        0,
        Window {
            block: NONE,
            base: 0,
            engine: NONE,
            len: 1,
            children: NONE,
            partials: NONE,
            forwards: NONE,
        },
        || {},
    );
    assert_eq!(run.version.load(Ordering::Relaxed), (2u64 << 32) | 6);
    for (bl, mut m) in extra_maps {
        let sq: Vec<SequenceHash> = bl.iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w0, &sq, &mut m);
    }
}

#[test]
fn hot_run_drain_hot_blocks_and_debug_sync_direct() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let chain: Vec<ContentHash> = (0..6).map(|p| content(802, p)).collect();
    let blocks = blocks_of(&chain);
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    let hot_v = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert_ne!(hot_v & HOT_DIRECT, 0);

    for &w in &[w0, w1] {
        assert_does_not_block_in_drain(&index.active_runs[w as usize], run_id, || {
            index.drain_hot(run_id, 0);
        });
        assert_blocks_in_drain(&index.active_runs[w as usize], run_id, || {
            index.drain_hot(run_id, hot_v);
        });
    }

    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");
    assert_ne!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    let all = index.debug_blocks();
    assert_eq!(all.len(), 12);
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    let v_after = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert_eq!(scores(&index, &chain), vec![(w0, 6), (w1, 6)]);
    assert!(!index.slab.hot_get(v_after).expect("hot").hinted());
    index.switch_hot(run_id, true);
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed),
        v_after
    );
    let w2 = index.intern_worker("w2").expect("w2");
    let mut m2 = ChainBlockMap::default();
    index
        .apply_stored(w2, &blocks[..3], None, &mut m2)
        .expect("s2_partial");
    assert_eq!(scores(&index, &chain), vec![(w0, 6), (w1, 6), (w2, 3)]);
    assert!(!index
        .slab
        .hot_get(index.slab.run(run_id).version.load(Ordering::Relaxed))
        .expect("hot")
        .hinted());

    let chain_ext: Vec<ContentHash> = (0..8).map(|p| content(803, p)).collect();
    let bl_ext = blocks_of(&chain_ext);
    let sq_ext: Vec<SequenceHash> = bl_ext.iter().map(|b| b.seq_hash).collect();
    let mut m_ext = ChainBlockMap::default();
    let mut m1_ext = ChainBlockMap::default();
    index
        .apply_stored(w0, &bl_ext[..4], None, &mut m_ext)
        .expect("head");
    let head_id = m_ext.get(bl_ext[0].seq_hash).expect("head").run;
    promote(&index, head_id);
    index
        .apply_stored(w1, &bl_ext[..4], None, &mut m1_ext)
        .expect("head_share");
    index
        .apply_stored(w0, &bl_ext[4..], Some(bl_ext[3].seq_hash), &mut m_ext)
        .expect("tail");
    let tail_id = m_ext.get(bl_ext[4].seq_hash).expect("tail").run;
    assert_ne!(head_id, tail_id);
    index.apply_removed(w1, &sq_ext[..4], &mut m1_ext);
    promote(&index, tail_id);
    assert_ne!(
        index.slab.run(head_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_ne!(
        index.slab.run(tail_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(index.debug_mergeable(), (1, 4));
    assert_eq!(
        index.slab.run(head_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(
        index.slab.run(tail_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
}

#[test]
fn hot_run_witness_handoff_partial_downgrade_and_high_worker() {
    let index = ChainIndex::with_max_workers(128);
    let mut workers = Vec::new();
    for i in 0..70 {
        workers.push(index.intern_worker(&format!("hw{i}")).expect("intern"));
    }
    let w0 = workers[0];
    let w65 = workers[65];

    let chain: Vec<ContentHash> = (0..8).map(|p| content(804, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m65 = ChainBlockMap::default();
    index
        .apply_stored(w65, &blocks, None, &mut m65)
        .expect("s65");
    let run_id = m65.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    let v = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert_eq!(
        index
            .slab
            .hot_get(v)
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w65
    );
    assert_eq!(scores(&index, &chain), vec![(w65, 8)]);

    let mut m0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w65, 8)]);
    index.apply_removed(w65, &seqs, &mut m65);
    assert_eq!(
        index
            .slab
            .hot_get(index.slab.run(run_id).version.load(Ordering::Relaxed))
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w0
    );
    assert_eq!(scores(&index, &chain), vec![(w0, 8)]);

    index
        .apply_stored(w65, &blocks, None, &mut m65)
        .expect("s65_2");
    index.apply_removed(w0, &[seqs[4]], &mut m0);
    let v_after_part = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert_eq!(v_after_part & 1, 0);
    assert_eq!(
        index
            .slab
            .hot_get(v_after_part)
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w65
    );
    assert_eq!(scores(&index, &chain), vec![(w0, 4), (w65, 8)]);

    index.apply_removed(w65, &seqs, &mut m65);
    assert_eq!(
        index
            .slab
            .hot_get(index.slab.run(run_id).version.load(Ordering::Relaxed))
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        GONE
    );
    assert_eq!(scores(&index, &chain), vec![(w0, 4)]);

    let mut m1 = ChainBlockMap::default();
    let w1 = workers[1];
    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");
    assert_eq!(
        index
            .slab
            .hot_get(index.slab.run(run_id).version.load(Ordering::Relaxed))
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w1
    );
    assert_eq!(scores(&index, &chain), vec![(w0, 4), (w1, 8)]);

    let idx2 = ChainIndex::with_max_workers(128);
    let u0 = idx2.intern_worker("u0").expect("u0");
    for i in 1..66 {
        idx2.intern_worker(&format!("u{i}")).expect("intern");
    }
    let ch2: Vec<ContentHash> = (0..4).map(|p| content(805, p)).collect();
    let bl2 = blocks_of(&ch2);
    let mut mu0 = ChainBlockMap::default();
    idx2.apply_stored(u0, &bl2, None, &mut mu0).expect("su0");
    let r2 = mu0.get(bl2[0].seq_hash).expect("r2").run;
    promote(&idx2, r2);
    assert_eq!(scores(&idx2, &ch2), vec![(u0, 4)]);
    idx2.switch_hot(r2, false);
    assert!(idx2.slab.coverage(r2).cell(1).is_none());
}

#[test]
fn hot_run_try_hot_flip_and_try_leave_hot_rejections() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let chain: Vec<ContentHash> = (0..8).map(|p| content(806, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();

    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let r0 = m0.get(blocks[0].seq_hash).expect("r0").run;
    index.apply_removed(w0, &seqs, &mut m0);

    let chain2: Vec<ContentHash> = (0..8).map(|p| content(807, p)).collect();
    let blocks2 = blocks_of(&chain2);
    let seqs2: Vec<SequenceHash> = blocks2.iter().map(|b| b.seq_hash).collect();
    index.apply_stored(w0, &blocks2, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks2[0].seq_hash).expect("r").run;
    assert_eq!(run_id, r0);
    let gen = index.slab.run(run_id).generation();
    assert!(gen >= 1);
    promote(&index, run_id);
    index.apply_stored(w1, &blocks2, None, &mut m1).expect("s1");
    let (_, rev) = index.slab.run(run_id).snapshot();

    assert!(!index.try_hot_flip(w2, run_id, rev, 8, false));
    assert!(!index.try_hot_flip(w1, run_id, (rev.0 + 2, rev.1), 8, false));
    assert!(!index.try_hot_flip(w0, run_id, rev, 8, false));

    let mut all_off: Vec<u32> = (0..8).collect();
    assert!(!index.try_leave_hot(w1, run_id, Some(gen + 1), &mut all_off));
    let mut part_off: Vec<u32> = (0..4).collect();
    assert!(!index.try_leave_hot(w1, run_id, Some(gen), &mut part_off));
    assert!(index.try_leave_hot(w1, run_id, Some(gen), &mut all_off));
    index
        .apply_stored(w1, &blocks2, None, &mut m1)
        .expect("s1_rejoin");

    let mut m2 = ChainBlockMap::default();
    index
        .apply_stored(w2, &blocks2[..4], None, &mut m2)
        .expect("part");
    assert!(!index.try_leave_hot(w1, run_id, Some(gen), &mut all_off));
    assert_eq!(scores(&index, &chain2), vec![(w0, 8), (w1, 8), (w2, 4)]);
    let mut m1_dup = ChainBlockMap::default();
    index
        .apply_stored(w1, &blocks2[..4], None, &mut m1_dup)
        .expect("re");

    index.apply_removed(w1, &[seqs2[4]], &mut m1);
    let mut off4: Vec<u32> = (0..4).collect();
    assert!(!index.try_leave_hot(w1, run_id, Some(gen), &mut off4));
}

#[test]
fn walk_match_prefix_even_odd_and_mismatch_positions() {
    for len in 1..=6usize {
        let index = ChainIndex::with_max_workers(16);
        let w = index.intern_worker("w").expect("w");
        let mut map = ChainBlockMap::default();
        let chain: Vec<ContentHash> = (0..len).map(|p| content(900 + len as u64, p)).collect();
        let blocks = blocks_of(&chain);
        index.apply_stored(w, &blocks, None, &mut map).expect("s");
        assert_eq!(scores(&index, &chain), vec![(w, len as u32)]);
        for div in 0..len {
            let mut query = chain.clone();
            query[div] = content(999, div);
            let expected = if div == 0 {
                vec![]
            } else {
                vec![(w, div as u32)]
            };
            assert_eq!(scores(&index, &query), expected);
        }
    }
}

#[test]
fn hot_run_lock_free_paths_bypass_writer_mutex() {
    use std::{sync::mpsc, time::Duration};
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let chain: Vec<ContentHash> = (0..8).map(|p| content(950, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();

    let (root_id, _) = index.root_for_key(chain[0].0);
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);

    let chain_root2: Vec<ContentHash> = (0..4).map(|p| content(951, p)).collect();
    let blocks_root2 = blocks_of(&chain_root2);
    let (root2_id, _) = index.root_for_key(chain_root2[0].0);
    let mut m_seed = ChainBlockMap::default();
    index
        .apply_stored(w0, &blocks_root2[..1], None, &mut m_seed)
        .expect("seed_root_table");

    let run_while_locked = |lock_id: u32, f: &(dyn Fn() + Sync)| -> bool {
        let (tx, rx) = mpsc::channel();
        let mut finished_while_locked = false;
        std::thread::scope(|s| {
            let guard = index.slab.writer(lock_id).meta.lock();
            s.spawn(|| {
                f();
                let _ = tx.send(());
            });
            finished_while_locked = rx.recv_timeout(Duration::from_secs(5)).is_ok();
            drop(guard);
        });
        finished_while_locked
    };

    assert!(run_while_locked(root_id, &|| {
        let mut m = ChainBlockMap::default();
        index.apply_stored(w1, &blocks, None, &mut m).expect("join");
        index.apply_removed(w1, &seqs, &mut m);
    }));
    assert!(run_while_locked(run_id, &|| {
        let mut m = ChainBlockMap::default();
        index.apply_stored(w1, &blocks, None, &mut m).expect("join");
        index.apply_removed(w1, &seqs, &mut m);
    }));
    let v_direct = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert_ne!(v_direct & HOT_DIRECT, 0);
    let stale_gen = index.slab.run(run_id).generation().wrapping_add(1);
    let mut stale_seen = Vec::new();
    index.score_from(
        (run_id, stale_gen),
        &chain,
        |c| c.0,
        false,
        |w, sc| stale_seen.push((w, sc)),
    );
    assert!(stale_seen.is_empty());
    assert!(!index.slab.hot_get(v_direct).expect("hot").hinted());
    assert!(run_while_locked(run_id, &|| {
        assert_eq!(scores(&index, &chain), vec![(w0, 8)]);
    }));
    assert!(index.slab.hot_get(v_direct).expect("hot").hinted());
    let mut m_switch = ChainBlockMap::default();
    index
        .apply_stored(w1, &blocks, None, &mut m_switch)
        .expect("switch_writer");
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    index.apply_removed(w1, &seqs, &mut m_switch);
    assert!(run_while_locked(run_id, &|| {
        let mut m = ChainBlockMap::default();
        index.apply_stored(w1, &blocks, None, &mut m).expect("join");
        index.apply_removed(w1, &seqs, &mut m);
    }));
    assert!(run_while_locked(root2_id, &|| {
        let mut m = ChainBlockMap::default();
        index
            .apply_stored(w1, &blocks_root2[..1], None, &mut m)
            .expect("root_descend");
        index.apply_removed(w1, &[blocks_root2[0].seq_hash], &mut m);
    }));
}

#[test]
fn hot_run_write_locked_version_witness_and_clear_all() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let chain: Vec<ContentHash> = (0..6).map(|p| content(960, p)).collect();
    let blocks = blocks_of(&chain);
    let mut m0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    assert_eq!(scores(&index, &chain), vec![(w0, 6)]);

    let (run, cov) = index.slab.run_and_coverage(run_id);
    let v_dir = run.version.load(Ordering::Relaxed);
    assert_ne!(v_dir & HOT_DIRECT, 0);
    let hot = index.slab.hot_get(v_dir).expect("hot");
    assert!(hot.hinted());

    {
        let _meta = index.slab.writer(run_id).meta.lock();
        run.begin_update();
        let v_odd_dir = run.version.load(Ordering::Relaxed);
        index.apply_hot(run_id, cov, Some((w1, true)), false);
        assert_eq!(run.version.load(Ordering::Relaxed), v_odd_dir);
        assert_ne!(run.version.load(Ordering::Relaxed) & HOT_DIRECT, 0);
        run.end_update();

        assert_blocks_in_drain(&index.active_runs[w2 as usize], run_id, || {
            index.apply_hot(run_id, cov, Some((w1, false)), false);
        });
        assert_eq!(run.version.load(Ordering::Relaxed) & HOT_DIRECT, 0);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);
        assert_ne!(cov.word(0), 0);

        let v0 = run.version.load(Ordering::Relaxed);
        index.apply_hot(run_id, cov, Some((w1, true)), false);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);
        assert_eq!(run.version.load(Ordering::Relaxed), v0);

        index.apply_hot(run_id, cov, Some((w1, false)), false);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);
        assert_eq!(run.version.load(Ordering::Relaxed), v0);

        index.apply_hot(run_id, cov, Some((w1, true)), false);
        index.apply_hot(run_id, cov, Some((w0, false)), false);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w1);
        assert_eq!(run.version.load(Ordering::Relaxed), v0);

        index.apply_hot(run_id, cov, Some((w0, true)), false);
        run.begin_update();
        let v_odd = run.version.load(Ordering::Relaxed);
        assert_eq!(v_odd & 1, 1);
        index.apply_hot(run_id, cov, Some((w1, false)), false);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);
        assert_eq!(run.version.load(Ordering::Relaxed), v_odd);
        run.end_update();

        assert!(hot.has(w0));
        assert_ne!(cov.word(0), 0);
        let v_kill = run.version.load(Ordering::Relaxed);
        run.begin_update();
        index.end_kill(run_id, run, v_kill);
        assert!(!hot.has(w0));
        assert_eq!(cov.word(0), 0);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), GONE);
        assert!(!hot.hinted());
        assert_eq!(hot.witness.1.load(Ordering::Acquire), 0);
    }
}

#[test]
fn hot_run_split_after_worker_64_crosses_live_words() {
    let index = ChainIndex::with_max_workers(128);
    let w0 = index.intern_worker("w0").expect("w0");
    for i in 1..64 {
        index.intern_worker(&format!("w{i}")).expect("intern");
    }
    let chain: Vec<ContentHash> = (0..8).map(|p| content(970, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    assert_eq!(index.slab.live_words.load(Ordering::Acquire), 1);
    assert_ne!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );

    let w64 = index.intern_worker("w64").expect("w64");
    assert_eq!(w64, 64);
    assert_eq!(index.slab.live_words.load(Ordering::Acquire), 2);
    let mut m64 = ChainBlockMap::default();
    index
        .apply_stored(w64, &blocks, None, &mut m64)
        .expect("s64");
    assert_eq!(index.worker_block_count(w64), 8);
    assert_ne!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );

    let suffix_id = {
        let mut meta = index.slab.writer(run_id).meta.lock();
        index
            .split_locked(run_id, &mut meta, 4)
            .ok()
            .expect("split")
    };
    assert_ne!(suffix_id, GONE);
    assert!(has(index.slab.coverage(suffix_id), w64));
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w64, 8)]);
    let dbg = index.debug_blocks();
    assert_eq!(dbg.len(), 16);
    assert_eq!(dbg.iter().filter(|&&(w, ..)| w == w64).count(), 8);

    index.apply_removed(w64, &seqs, &mut m64);
    assert_eq!(index.worker_block_count(w64), 0);
    assert!(m64.is_empty());
    assert_eq!(scores(&index, &chain), vec![(w0, 8)]);
    assert_eq!(
        index
            .debug_blocks()
            .iter()
            .filter(|&&(w, ..)| w == w64)
            .count(),
        0
    );

    index.apply_removed(w0, &seqs, &mut m0);
    assert_eq!(index.worker_block_count(w0), 0);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.stats().runs_live, 0);

    for round in 0..8u64 {
        use std::{
            sync::{atomic::AtomicBool, mpsc},
            time::Duration,
        };
        let idx = ChainIndex::with_max_workers(128);
        let a0 = idx.intern_worker("w0").expect("w0");
        for i in 1..64 {
            idx.intern_worker(&format!("w{i}")).expect("intern");
        }
        assert_eq!(idx.coverage_words(), 1);
        let ch: Vec<ContentHash> = (0..8).map(|p| content(971 + round, p)).collect();
        let bl = blocks_of(&ch);
        let sq: Vec<SequenceHash> = bl.iter().map(|b| b.seq_hash).collect();
        let mut ma = ChainBlockMap::default();
        idx.apply_stored(a0, &bl, None, &mut ma).expect("s0");
        let rid = ma.get(bl[0].seq_hash).expect("run").run;
        promote(&idx, rid);
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let timed_out = Arc::new(AtomicBool::new(false));
        let mut mb = ChainBlockMap::default();
        let (a64, suf) = std::thread::scope(|s| {
            struct ResumeOnDrop(Option<mpsc::Sender<()>>);
            impl Drop for ResumeOnDrop {
                fn drop(&mut self) {
                    if let Some(tx) = self.0.take() {
                        let _ = tx.send(());
                    }
                }
            }
            let idx_ref = &idx;
            let timed_out_child = Arc::clone(&timed_out);
            let split = s.spawn(move || {
                with_split_pause_hook(
                    rid,
                    Box::new(move || {
                        let _ = paused_tx.send(());
                        if resume_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                            timed_out_child.store(true, Ordering::Release);
                        }
                    }),
                    || {
                        let mut meta = idx_ref.slab.writer(rid).meta.lock();
                        idx_ref.split_locked(rid, &mut meta, 4).ok().expect("split")
                    },
                )
            });
            let resume = ResumeOnDrop(Some(resume_tx));
            assert!(
                paused_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
                "splitter did not pause after loading coverage width"
            );
            let id64 = idx.intern_worker("w64").expect("w64");
            assert_eq!(id64, 64);
            assert_eq!(idx.coverage_words(), 2);
            idx.apply_stored(id64, &bl, None, &mut mb).expect("s64");
            assert!(idx.has_cov(idx.slab.coverage(rid), id64));
            assert_ne!(
                idx.slab.run(rid).version.load(Ordering::Relaxed) & HOT_DIRECT,
                0
            );
            drop(resume);
            let suf = split.join().expect("split join");
            (id64, suf)
        });
        assert!(
            !timed_out.load(Ordering::Acquire),
            "splitter timed out waiting to resume"
        );
        assert_ne!(suf, GONE);
        assert!(has(idx.slab.coverage(suf), a0));
        assert!(has(idx.slab.coverage(suf), a64));
        assert_eq!(scores(&idx, &ch), vec![(a0, 8), (a64, 8)]);
        assert_eq!(
            idx.debug_blocks()
                .iter()
                .filter(|&&(w, ..)| w == a64)
                .count(),
            8
        );
        idx.apply_removed(a64, &sq, &mut mb);
        assert_eq!(idx.worker_block_count(a64), 0);
        assert_eq!(scores(&idx, &ch), vec![(a0, 8)]);
    }
}

#[test]
fn hot_run_recycled_resets_miss_counter_and_read_words_bounds() {
    let index = ChainIndex::with_max_workers(MAX_WORDS * 64);
    let mut workers = Vec::new();
    for i in 0..=64 {
        workers.push(index.intern_worker(&format!("rw{i}")).expect("intern"));
    }
    let w0 = workers[0];
    let w3 = workers[3];
    let w10 = workers[10];
    let w64 = workers[64];

    let chain: Vec<ContentHash> = (0..6).map(|p| content(1100, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let r0 = m0.get(blocks[0].seq_hash).expect("r0").run;
    let gen0 = index.slab.run(r0).generation();
    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(r0, gen0));
        assert!(hot_slot(index.slab.run(r0).version.load(Ordering::Relaxed)).is_none());
        assert!(index.slab.hot.get().is_none());
    }

    index.apply_removed(w0, &seqs, &mut m0);
    let chain2: Vec<ContentHash> = (0..6).map(|p| content(1101, p)).collect();
    let blocks2 = blocks_of(&chain2);
    index
        .apply_stored(w3, &blocks2, None, &mut m0)
        .expect("s0_recycled");
    let r1 = m0.get(blocks2[0].seq_hash).expect("r1").run;
    assert_eq!(r1, r0);
    let gen1 = index.slab.run(r1).generation();
    assert_eq!(gen1, gen0 + 1);
    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(r1, gen1));
        assert!(hot_slot(index.slab.run(r1).version.load(Ordering::Relaxed)).is_none());
        assert!(index.slab.hot.get().is_none());
    }
    drop(index.lock_slow(r1, gen1));
    let v = index.slab.run(r1).version.load(Ordering::Relaxed);
    assert!(hot_slot(v).is_some());
    assert_ne!(v & HOT_DIRECT, 0);

    let mut m10 = ChainBlockMap::default();
    let mut m64 = ChainBlockMap::default();
    index
        .apply_stored(w10, &blocks2, None, &mut m10)
        .expect("s10");
    index
        .apply_stored(w64, &blocks2, None, &mut m64)
        .expect("s64");
    let hot = index.slab.hot_get(v).expect("hot");

    let mut one_word = [0u64; 1];
    hot.read_words(&mut one_word, 65);
    assert_eq!(one_word, [(1u64 << w3) | (1u64 << w10)]);

    let mut prefix_stripes = [0u64; 2];
    hot.read_words(&mut prefix_stripes, 4);
    assert_eq!(prefix_stripes, [1u64 << w3, 1u64]);

    let mut all_words = [0u64; 2];
    hot.read_words(&mut all_words, 65);
    assert_eq!(all_words, [(1u64 << w3) | (1u64 << w10), 1u64]);

    assert_eq!(scores(&index, &chain2), vec![(w3, 6), (w10, 6), (w64, 6)]);
    assert!(hot.hinted());
    let mut m0_b = ChainBlockMap::default();
    index
        .apply_stored(w0, &blocks2, None, &mut m0_b)
        .expect("switch");
    assert_eq!(
        index.slab.run(r1).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(
        scores(&index, &chain2),
        vec![(w0, 6), (w3, 6), (w10, 6), (w64, 6)]
    );
}

#[test]
fn hot_run_seqlock_wrap_revalidates_window_before_flip() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let w3 = index.intern_worker("w3").expect("w3");
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1200, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    let gen = index.slab.run(run_id).generation();
    promote(&index, run_id);
    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");

    let (run, writer) = index.slab.run_and_writer(run_id);
    let (win_pre, v_pre) = run.snapshot_full(writer);
    assert_eq!(win_pre.len, 8);
    assert_eq!((win_pre.forwards, win_pre.partials), (NONE, NONE));

    assert!(!index.try_hot_flip(w1, run_id, v_pre, 4, false));
    assert!(!index.try_hot_flip(w2, run_id, v_pre, 4, true));
    assert_eq!(index.worker_block_count(w2), 0);
    assert!(index.slab.hot_get(v_pre.0).expect("hot").has(w1));

    index
        .apply_stored(w2, &blocks[..4], None, &mut m2)
        .expect("partial");
    let (_, v_part) = run.snapshot();
    assert!(!index.try_hot_flip(w1, run_id, v_part, 8, false));
    assert!(!index.try_hot_flip(w3, run_id, v_part, 8, true));
    index.apply_removed(w2, &seqs[..4], &mut m2);

    let suffix_id = {
        let mut meta = writer.meta.lock();
        index
            .split_locked(run_id, &mut meta, 4)
            .ok()
            .expect("split")
    };
    assert_ne!(suffix_id, GONE);
    assert_eq!(run.len(), 4);
    assert_ne!(writer.forwards.load(Ordering::Relaxed), NONE);

    run.version.store(v_pre.0, Ordering::SeqCst);
    assert!(!index.try_hot_flip(w1, run_id, v_pre, 8, false));
    assert!(!index.try_hot_flip(w1, run_id, v_pre, 4, false));
    let mut off8: Vec<u32> = (0..8).collect();
    assert!(!index.try_leave_hot(w1, run_id, Some(gen), &mut off8));
    let mut off4: Vec<u32> = (0..4).collect();
    assert!(!index.try_leave_hot(w1, run_id, Some(gen), &mut off4));
    assert_eq!(index.worker_block_count(w1), 8);

    let w = index.slab.wraps.load(Ordering::Acquire);
    assert!(index.try_hot_flip(w2, run_id, (v_pre.0, w), 4, true));
    assert!(index.slab.hot_get(v_pre.0).expect("hot").has(w2));
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w1, 8), (w2, 4)]);
}

#[test]
fn hot_run_child_insertion_succeeds_under_witness_churn() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize},
        Barrier,
    };

    let unit = ChainIndex::with_max_workers(16);
    let uw = unit.intern_worker("uw").expect("uw");
    let mut um = ChainBlockMap::default();
    let base_ch: Vec<ContentHash> = (0..6).map(|p| content(1300, p)).collect();
    let base_bl = blocks_of(&base_ch);
    unit.apply_stored(uw, &base_bl, None, &mut um)
        .expect("base");
    let rid = um.get(base_bl[0].seq_hash).expect("rid").run;
    let suf = {
        let mut meta = unit.slab.writer(rid).meta.lock();
        unit.split_locked(rid, &mut meta, 2).ok().expect("split")
    };
    let suf_gen = unit.slab.run(suf).generation();
    assert_eq!(unit.slab.run(suf).start(), 2);
    assert_eq!(unit.slab.run(suf).base.load(Ordering::Relaxed), 2);
    assert_eq!(unit.slab.run(suf).len(), 4);

    let alloc_child = |idx: &ChainIndex, parent: u32, h: ContentHash, w: u32| -> u32 {
        let (b, e) = idx
            .arena
            .alloc_pair([h.0].into_iter(), [h.0 ^ 0x55].into_iter(), capacity_for(1))
            .expect("pair");
        let cid = idx
            .slab
            .alloc(
                0,
                parent,
                Window {
                    block: b,
                    base: 0,
                    engine: e,
                    len: 1,
                    children: NONE,
                    partials: NONE,
                    forwards: NONE,
                },
            )
            .expect("slab");
        set(idx.slab.coverage(cid), w);
        cid
    };

    let clash_h = base_ch[3];
    let div_h = content(1301, 0);
    let c_tmp = alloc_child(&unit, suf, div_h, uw);
    assert!(matches!(
        unit.claim_locked(uw, suf, suf_gen + 1, 1, c_tmp, div_h.0),
        Claim::Changed
    ));
    assert!(matches!(
        unit.claim_locked(uw, suf, suf_gen, 5, c_tmp, div_h.0),
        Claim::Changed
    ));
    assert!(matches!(
        unit.claim_locked(uw, suf, suf_gen, 1, c_tmp, clash_h.0),
        Claim::Changed
    ));
    unit.discard_run(c_tmp, uw);

    let c_ok = alloc_child(&unit, suf, div_h, uw);
    assert!(matches!(
        unit.claim_locked(uw, suf, suf_gen, 1, c_ok, div_h.0),
        Claim::Inserted
    ));
    assert_eq!(unit.slab.run(c_ok).start(), 3);
    let c_dup = alloc_child(&unit, suf, div_h, uw);
    let c_ok_gen = unit.slab.run(c_ok).generation();
    assert!(matches!(
        unit.claim_locked(uw, suf, suf_gen, 1, c_dup, div_h.0),
        Claim::Exists(existing, eg) if existing == c_ok && eg == c_ok_gen
    ));
    unit.discard_run(c_dup, uw);

    let mut q_div = base_ch[..3].to_vec();
    q_div.push(div_h);
    assert_eq!(scores(&unit, &q_div), vec![(uw, 4)]);

    let root_h = content(1303, 0);
    let (root_id, _) = unit.root_for_key(root_h.0);
    let c_root = alloc_child(&unit, root_id, root_h, uw);
    assert!(matches!(
        unit.claim_locked(uw, root_id, 0, 0, c_root, root_h.0),
        Claim::Inserted
    ));
    assert_eq!(scores(&unit, &[root_h]), vec![(uw, 1)]);

    let rid_gen = unit.slab.run(rid).generation();
    let stale_h = base_ch[2];
    let c_past_len = alloc_child(&unit, rid, stale_h, uw);
    assert!(matches!(
        unit.claim_locked(uw, rid, rid_gen, 2, c_past_len, stale_h.0),
        Claim::Exists(existing, _) if existing == suf
    ));
    unit.discard_run(c_past_len, uw);

    let mut cap_idx = ChainIndex::with_max_workers(16);
    let cw = cap_idx.intern_worker("cw").expect("cw");
    let cw2 = cap_idx.intern_worker("cw2").expect("cw2");
    let mut cm = ChainBlockMap::default();
    let mut cm2 = ChainBlockMap::default();
    let cap_ch: Vec<ContentHash> = (0..2).map(|p| content(1305, p)).collect();
    let cap_bl = blocks_of(&cap_ch);
    cap_idx
        .apply_stored(cw, &cap_bl, None, &mut cm)
        .expect("cs");
    cap_idx
        .apply_stored(cw2, &cap_bl, None, &mut cm2)
        .expect("cs2");
    let cap_parent = cm.get(cap_bl[0].seq_hash).expect("cp").run;
    let cap_gen = cap_idx.slab.run(cap_parent).generation();
    cap_idx.lower_arena_cap(6);
    for k in 0..2u64 {
        let ch = content(1306 + k, 0);
        let c = alloc_child(&cap_idx, cap_parent, ch, cw);
        assert!(matches!(
            cap_idx.claim_locked(cw, cap_parent, cap_gen, 2, c, ch.0),
            Claim::Inserted
        ));
    }
    let c_cap = alloc_child(&cap_idx, cap_parent, content(1308, 0), cw);
    assert!(matches!(
        cap_idx.claim_locked(cw, cap_parent, cap_gen, 2, c_cap, content(1308, 0).0),
        Claim::Full
    ));
    cap_idx.discard_run(c_cap, cw);

    let dead_ch: Vec<ContentHash> = (0..2).map(|p| content(1350, p)).collect();
    let dead_bl = blocks_of(&dead_ch);
    let dead_sq: Vec<SequenceHash> = dead_bl.iter().map(|b| b.seq_hash).collect();
    let idx_dead = ChainIndex::with_max_workers(16);
    let dw = idx_dead.intern_worker("dw").expect("dw");
    let mut dm = ChainBlockMap::default();
    idx_dead
        .apply_stored(dw, &dead_bl, None, &mut dm)
        .expect("ds");
    let dead_id = dm.get(dead_bl[0].seq_hash).expect("did").run;
    let dead_gen = idx_dead.slab.run(dead_id).generation();
    let c_dead = alloc_child(&idx_dead, dead_id, content(1351, 0), dw);
    assert_ne!(c_dead, dead_id);
    idx_dead.apply_removed(dw, &dead_sq, &mut dm);
    assert!(matches!(
        idx_dead.claim_locked(dw, dead_id, dead_gen, 0, c_dead, content(1351, 0).0),
        Claim::Changed
    ));
    idx_dead.discard_run(c_dead, dw);

    let index = ChainIndex::with_max_workers(64);
    let w_a = index.intern_worker("wa").expect("wa");
    let w_b = index.intern_worker("wb").expect("wb");
    let w_anchor = index.intern_worker("anchor").expect("anchor");
    let w_ins = index.intern_worker("ins").expect("ins");
    let prefix: Vec<ContentHash> = (0..8).map(|p| content(1400, p)).collect();
    let prefix_bl = blocks_of(&prefix);
    let prefix_sq: Vec<SequenceHash> = prefix_bl.iter().map(|b| b.seq_hash).collect();
    let mut ma = ChainBlockMap::default();
    let mut mb = ChainBlockMap::default();
    let mut m_anchor = ChainBlockMap::default();
    let mut m_ins = ChainBlockMap::default();
    index
        .apply_stored(w_a, &prefix_bl, None, &mut ma)
        .expect("a0");
    let hot_id = ma.get(prefix_bl[0].seq_hash).expect("hot_id").run;
    promote(&index, hot_id);
    assert_eq!(
        index
            .slab
            .hot_get(index.slab.run(hot_id).version.load(Ordering::Acquire))
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w_a
    );
    index
        .apply_stored(w_b, &prefix_bl, None, &mut mb)
        .expect("b0");
    index
        .apply_stored(w_anchor, &prefix_bl, None, &mut m_anchor)
        .expect("anchor");
    index
        .apply_stored(w_ins, &prefix_bl, None, &mut m_ins)
        .expect("ins_prefix");

    let mut seed_chain = prefix.clone();
    seed_chain.push(content(1401, 0));
    let seed_bl = blocks_of(&seed_chain);
    index
        .apply_stored(w_anchor, &seed_bl[8..], Some(prefix_sq[7]), &mut m_anchor)
        .expect("seed_child");
    assert_ne!(
        index.slab.run(hot_id).children.load(Ordering::Relaxed),
        NONE
    );

    let stop = AtomicBool::new(false);
    let handoffs = AtomicUsize::new(0);
    let gate = Barrier::new(2);
    let suffixes: Vec<(Vec<ContentHash>, Vec<StoredBlock>)> = (0..80u64)
        .map(|k| {
            let mut full = prefix.clone();
            full.extend((0..24).map(|p| content(1500 + k, p)));
            let bl = blocks_of(&full);
            (full, bl)
        })
        .collect();
    struct StopGuard<'a>(&'a AtomicBool);
    impl Drop for StopGuard<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let mut start_handoffs = 0usize;
    std::thread::scope(|s| {
        let (index, prefix_bl, prefix_sq, stop, handoffs, gate) =
            (&index, &prefix_bl, &prefix_sq, &stop, &handoffs, &gate);
        s.spawn(move || {
            let _stop = StopGuard(stop);
            gate.wait();
            while !stop.load(Ordering::Acquire) {
                index.apply_removed(w_a, prefix_sq, &mut ma);
                let v1 = index.slab.run(hot_id).version.load(Ordering::Acquire);
                assert_eq!(
                    index
                        .slab
                        .hot_get(v1)
                        .expect("hot")
                        .witness
                        .0
                        .load(Ordering::Acquire),
                    w_b
                );
                index
                    .apply_stored(w_a, prefix_bl, None, &mut ma)
                    .expect("a_re");
                index.apply_removed(w_b, prefix_sq, &mut mb);
                let v2 = index.slab.run(hot_id).version.load(Ordering::Acquire);
                assert_eq!(
                    index
                        .slab
                        .hot_get(v2)
                        .expect("hot")
                        .witness
                        .0
                        .load(Ordering::Acquire),
                    w_a
                );
                index
                    .apply_stored(w_b, prefix_bl, None, &mut mb)
                    .expect("b_re");
                handoffs.fetch_add(1, Ordering::Release);
            }
            index.apply_removed(w_a, prefix_sq, &mut ma);
            index.apply_removed(w_b, prefix_sq, &mut mb);
        });

        let _stop = StopGuard(stop);
        gate.wait();
        while handoffs.load(Ordering::Acquire) == 0 && !stop.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        start_handoffs = handoffs.load(Ordering::Acquire);
        for (_, bl) in &suffixes {
            index
                .apply_stored(w_ins, &bl[8..], Some(prefix_sq[7]), &mut m_ins)
                .expect("child_ins");
        }
        while handoffs.load(Ordering::Acquire) <= start_handoffs && !stop.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    });

    assert!(start_handoffs > 0);
    assert!(handoffs.load(Ordering::Acquire) > start_handoffs);
    for (full, _) in &suffixes {
        assert_eq!(scores(&index, full), vec![(w_anchor, 8), (w_ins, 32)]);
    }
}

#[test]
fn hot_run_randomized_differential_against_reference() {
    use std::collections::BTreeMap;
    let mut seed = 0x5EED_C0DE_4071_0001u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let index = ChainIndex::with_max_workers(128);
    let mut reference = ReferenceIndexer::new();
    let mut workers: Vec<u32> = Vec::new();
    let mut maps: BTreeMap<u32, ChainBlockMap> = BTreeMap::new();
    let mut held: BTreeMap<u32, Vec<Vec<ContentHash>>> = BTreeMap::new();
    let mut next_worker_num = 0usize;

    let add_worker = |next_num: &mut usize,
                      workers: &mut Vec<u32>,
                      maps: &mut BTreeMap<u32, ChainBlockMap>,
                      held: &mut BTreeMap<u32, Vec<Vec<ContentHash>>>| {
        let id = index
            .intern_worker(&format!("diff_w{next_num}"))
            .expect("intern");
        *next_num += 1;
        workers.push(id);
        maps.insert(id, ChainBlockMap::default());
        held.insert(id, Vec::new());
        id
    };

    for _ in 0..10 {
        add_worker(&mut next_worker_num, &mut workers, &mut maps, &mut held);
    }

    let prompts: Vec<Vec<ContentHash>> = (0..10u64)
        .map(|k| {
            let len = 4 + (next_u64() as usize % 12);
            (0..len).map(|p| content(2000 + k, p)).collect()
        })
        .collect();
    let mut next_stream = 3000u64;
    let mut saw_direct = false;
    let mut saw_combined = false;
    let mut saw_cold = false;

    for step in 0..650usize {
        let op = next_u64() % 100;
        let w_idx = next_u64() as usize % workers.len();
        let w = workers[w_idx];

        if op < 52 {
            let mut chain = prompts[next_u64() as usize % prompts.len()].clone();
            let roll = next_u64() % 10;
            if roll < 3 {
                let cut = 1 + (next_u64() as usize % chain.len());
                chain.truncate(cut);
            } else if roll < 8 {
                let extra = 2 + (next_u64() as usize % 10);
                let stream = if next_u64() % 3 == 0 {
                    2500 + (next_u64() % 12)
                } else {
                    next_stream += 1;
                    next_stream
                };
                chain.extend((0..extra).map(|p| content(stream, p)));
            }
            let bl = blocks_of(&chain);
            let map = maps.get_mut(&w).expect("map");
            let mut start = 0;
            while start < bl.len() && index.is_held(map, bl[start].seq_hash) {
                start += 1;
            }
            if start == bl.len() {
                start = bl.len() - 1;
            }
            let parent = (start > 0).then(|| bl[start - 1].seq_hash);
            let got = index.apply_stored(w, &bl[start..], parent, map);
            let exp = reference.apply_stored(w, &bl[start..], parent);
            assert_eq!(got.is_ok(), exp.is_ok(), "step {step}");
            if got.is_ok() {
                held.get_mut(&w).expect("held").push(chain);
            }
        } else if op < 78 {
            let chains = held.get_mut(&w).expect("held");
            if !chains.is_empty() {
                let ci = next_u64() as usize % chains.len();
                let ch = chains[ci].clone();
                let bl = blocks_of(&ch);
                let seqs: Vec<SequenceHash> = bl.iter().map(|b| b.seq_hash).collect();
                let mode = next_u64() % 3;
                let remove_seqs: Vec<SequenceHash> = if mode == 0 {
                    let mid = next_u64() as usize % seqs.len();
                    vec![seqs[mid]]
                } else if mode == 1 {
                    let mut s = seqs;
                    s.reverse();
                    s
                } else {
                    seqs
                };
                let map = maps.get_mut(&w).expect("map");
                index.apply_removed(w, &remove_seqs, map);
                reference.apply_removed(w, &remove_seqs);
                if mode != 0 {
                    chains.swap_remove(ci);
                }
            }
        } else if op < 90 {
            let map = maps.get_mut(&w).expect("map");
            index.apply_cleared(w, map);
            reference.apply_cleared(w);
            held.get_mut(&w).expect("held").clear();
        } else if workers.len() > 2 && next_worker_num < 110 {
            workers.swap_remove(w_idx);
            let map = maps.remove(&w).expect("map");
            held.remove(&w);
            index.remove_worker(w, map);
            reference.remove_worker(w);
            add_worker(&mut next_worker_num, &mut workers, &mut maps, &mut held);
        }

        if step % 15 == 14 {
            let alloc = index.slab.allocated() as u32;
            for id in ROOT_SHARDS..alloc {
                if id % 2 == 0 {
                    promote(&index, id);
                }
                let run = index.slab.run(id);
                if run.len() > 0 {
                    let v = run.version.load(Ordering::Relaxed);
                    if v & HOT_DIRECT != 0 {
                        saw_direct = true;
                    } else if hot_slot(v).is_some() {
                        saw_combined = true;
                    } else {
                        saw_cold = true;
                    }
                }
            }

            for _ in 0..6 {
                let mut query = prompts[next_u64() as usize % prompts.len()].clone();
                if next_u64() % 2 == 0 {
                    query.push(content(9999, 0));
                }
                let got: BTreeMap<u32, u32> = index
                    .find_matches(&query, false)
                    .scores
                    .into_iter()
                    .collect();
                let exp = reference.find_matches(&query);
                assert_eq!(got, exp, "scores mismatch at step {step}");
                let early = index.find_matches(&query, true).scores;
                assert_eq!(early.len(), exp.len());
                assert!(early
                    .iter()
                    .all(|(wk, &sc)| sc == 1 && exp.contains_key(wk)));
            }

            for &wk in &workers {
                assert_eq!(
                    index.worker_block_count(wk),
                    reference.worker_block_count(wk),
                    "worker {wk} count at step {step}"
                );
            }

            if step % 75 == 74 {
                assert_eq!(
                    index.debug_blocks(),
                    reference.blocks(),
                    "debug_blocks mismatch at step {step}"
                );
            }
        }
    }

    assert_eq!(index.debug_blocks(), reference.blocks());
    assert!(saw_direct && saw_combined && saw_cold);

    for wk in workers {
        let map = maps.remove(&wk).expect("map");
        index.remove_worker(wk, map);
        reference.remove_worker(wk);
    }
    assert!(index.debug_blocks().is_empty());
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn hot_run_switches_to_combined_on_extension_tail_trim_and_split() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");

    let base_a: Vec<ContentHash> = (0..8).map(|p| content(4100, p)).collect();
    let mut ext_a = base_a.clone();
    ext_a.extend((0..4).map(|p| content(4101, p)));
    let bl_a = blocks_of(&ext_a);
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    index
        .apply_stored(w0, &bl_a[..8], None, &mut m0)
        .expect("a0");
    let run_a = m0.get(bl_a[0].seq_hash).expect("run_a").run;
    promote(&index, run_a);
    index
        .apply_stored(w1, &bl_a[..8], None, &mut m1)
        .expect("a1");
    assert_ne!(
        index.slab.run(run_a).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert!(!direct_hinted(
        &index,
        index.slab.run(run_a).version.load(Ordering::Relaxed)
    ));
    assert_eq!(scores(&index, &base_a), vec![(w0, 8), (w1, 8)]);
    let (_, rev_a) = index.slab.run(run_a).snapshot();
    assert_ne!(rev_a.0 & HOT_DIRECT, 0);
    assert!(direct_hinted(&index, rev_a.0));
    assert!(!index.try_hot_flip(w2, run_a, rev_a, 8, true));
    assert!(!index.try_hot_flip(w1, run_a, rev_a, 8, false));
    index
        .apply_stored(w0, &bl_a[8..], Some(bl_a[7].seq_hash), &mut m0)
        .expect("ext_a");
    let v_a_after = index.slab.run(run_a).version.load(Ordering::Relaxed);
    assert_eq!(v_a_after & HOT_DIRECT, 0);
    assert!(!direct_hinted(&index, v_a_after));
    assert_eq!(scores(&index, &ext_a), vec![(w0, 12), (w1, 8)]);

    let base_b: Vec<ContentHash> = (0..8).map(|p| content(4110, p)).collect();
    let mut ext_b1 = base_b.clone();
    ext_b1.extend((0..3).map(|p| content(4111, p)));
    let mut ext_b2 = ext_b1.clone();
    ext_b2.extend((0..3).map(|p| content(4112, p)));
    let bl_b = blocks_of(&ext_b2);
    let (mut mb0, mut mb1) = (ChainBlockMap::default(), ChainBlockMap::default());
    index
        .apply_stored(w0, &bl_b[..8], None, &mut mb0)
        .expect("b0");
    let run_b = mb0.get(bl_b[0].seq_hash).expect("run_b").run;
    promote(&index, run_b);
    index
        .apply_stored(w1, &bl_b[..8], None, &mut mb1)
        .expect("b1");
    index
        .apply_stored(w0, &bl_b[8..11], Some(bl_b[7].seq_hash), &mut mb0)
        .expect("b_child");
    let child_b = mb0.get(bl_b[8].seq_hash).expect("child_b").run;
    assert_ne!(child_b, run_b);
    assert_eq!(scores(&index, &base_b), vec![(w0, 8), (w1, 8)]);
    let v_b_pre = index.slab.run(run_b).version.load(Ordering::Relaxed);
    assert_ne!(v_b_pre & HOT_DIRECT, 0);
    assert!(direct_hinted(&index, v_b_pre));
    index
        .apply_stored(w0, &bl_b[8..], Some(bl_b[7].seq_hash), &mut mb0)
        .expect("b_desc");
    assert_eq!(
        index.slab.run(run_b).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(mb0.get(bl_b[8].seq_hash).expect("child_b").run, child_b);
    assert_eq!(scores(&index, &ext_b2), vec![(w0, 14), (w1, 8)]);

    let base_c: Vec<ContentHash> = (0..8).map(|p| content(4120, p)).collect();
    let bl_c = blocks_of(&base_c);
    let sq_c: Vec<SequenceHash> = bl_c.iter().map(|b| b.seq_hash).collect();
    let (mut mc0, mut mc1) = (ChainBlockMap::default(), ChainBlockMap::default());
    index.apply_stored(w0, &bl_c, None, &mut mc0).expect("c0");
    let run_c = mc0.get(bl_c[0].seq_hash).expect("run_c").run;
    promote(&index, run_c);
    index.apply_stored(w1, &bl_c, None, &mut mc1).expect("c1");
    assert_eq!(scores(&index, &base_c), vec![(w0, 8), (w1, 8)]);
    assert_ne!(
        index.slab.run(run_c).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    index.apply_removed(w1, &sq_c[5..], &mut mc1);
    assert_eq!(
        index.slab.run(run_c).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(scores(&index, &base_c), vec![(w0, 8), (w1, 5)]);

    let base_d: Vec<ContentHash> = (0..8).map(|p| content(4130, p)).collect();
    let bl_d = blocks_of(&base_d);
    let (mut md0, mut md1) = (ChainBlockMap::default(), ChainBlockMap::default());
    index.apply_stored(w0, &bl_d, None, &mut md0).expect("d0");
    let run_d = md0.get(bl_d[0].seq_hash).expect("run_d").run;
    promote(&index, run_d);
    index.apply_stored(w1, &bl_d, None, &mut md1).expect("d1");
    assert_eq!(scores(&index, &base_d), vec![(w0, 8), (w1, 8)]);
    assert_ne!(
        index.slab.run(run_d).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    {
        let mut meta = index.slab.writer(run_d).meta.lock();
        let suf = index
            .split_locked(run_d, &mut meta, 4)
            .ok()
            .expect("split_d");
        assert_ne!(suf, GONE);
    }
    assert_eq!(
        index.slab.run(run_d).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(scores(&index, &base_d), vec![(w0, 8), (w1, 8)]);

    let cold_ch: Vec<ContentHash> = (0..4).map(|p| content(4140, p)).collect();
    let cold_bl = blocks_of(&cold_ch);
    let mut mcold = ChainBlockMap::default();
    index
        .apply_stored(w0, &cold_bl, None, &mut mcold)
        .expect("cold");
    let cold_id = mcold.get(cold_bl[0].seq_hash).expect("cold_id").run;
    assert!(!direct_hinted(
        &index,
        index.slab.run(cold_id).version.load(Ordering::Relaxed)
    ));
    index.switch_hot(cold_id, false);
    index.switch_hot(cold_id, true);
    {
        let _meta = index.slab.writer(cold_id).meta.lock();
        index.apply_hot(cold_id, index.slab.coverage(cold_id), None, false);
    }
    assert_eq!(scores(&index, &cold_ch), vec![(w0, 4)]);
}

#[test]
fn hot_run_stale_lookup_does_not_hint_replacement_owner() {
    const { assert!(RUN_DIR * RUN_CHUNK <= (1 << 31)) };
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let ch_seed: Vec<ContentHash> = (0..4).map(|p| content(4200, p)).collect();
    let bl_seed = blocks_of(&ch_seed);
    let sq_seed: Vec<SequenceHash> = bl_seed.iter().map(|b| b.seq_hash).collect();
    index
        .apply_stored(w0, &bl_seed, None, &mut m0)
        .expect("seed");
    let id_a = m0.get(bl_seed[0].seq_hash).expect("id_a").run;
    index.apply_removed(w0, &sq_seed, &mut m0);

    let ch_a: Vec<ContentHash> = (0..6).map(|p| content(4201, p)).collect();
    let bl_a = blocks_of(&ch_a);
    let sq_a: Vec<SequenceHash> = bl_a.iter().map(|b| b.seq_hash).collect();
    index.apply_stored(w0, &bl_a, None, &mut m0).expect("a0");
    assert_eq!(m0.get(bl_a[0].seq_hash).expect("a").run, id_a);
    let gen_a = index.slab.run(id_a).generation();
    assert!(gen_a >= 1);
    promote(&index, id_a);
    let v_a = index.slab.run(id_a).version.load(Ordering::Relaxed);
    let slot_a = hot_slot(v_a).expect("slot_a");
    let hot = index.slab.hot_get(v_a).expect("hot");

    let mut scratch = [0u64; 1];
    let wrong_gen_v = ((u64::from(gen_a + 1)) << 32) | (v_a & 0xFFFF_FFFF);
    index.or_hot(id_a, wrong_gen_v, &mut scratch);
    assert!(!hot.hinted());
    index.or_hot(id_a + 1, v_a, &mut scratch);
    assert!(!hot.hinted());

    index.apply_removed(w0, &sq_a, &mut m0);
    index.or_hot(id_a, v_a, &mut scratch);
    assert!(!hot.hinted());

    let ch_keep: Vec<ContentHash> = (0..4).map(|p| content(4202, p)).collect();
    let bl_keep = blocks_of(&ch_keep);
    index
        .apply_stored(w0, &bl_keep, None, &mut m0)
        .expect("keep");
    assert_eq!(m0.get(bl_keep[0].seq_hash).expect("keep").run, id_a);

    let ch_b: Vec<ContentHash> = (0..6).map(|p| content(4203, p)).collect();
    let bl_b = blocks_of(&ch_b);
    let sq_b: Vec<SequenceHash> = bl_b.iter().map(|b| b.seq_hash).collect();
    index.apply_stored(w0, &bl_b, None, &mut m0).expect("b0");
    let id_b = m0.get(bl_b[0].seq_hash).expect("id_b").run;
    assert_ne!(id_b, id_a);
    promote(&index, id_b);
    let v_b = index.slab.run(id_b).version.load(Ordering::Relaxed);
    assert_eq!(hot_slot(v_b), Some(slot_a));
    assert!(!hot.hinted());

    index.or_hot(id_a, v_a, &mut scratch);
    assert!(!hot.hinted());
    index.apply_stored(w1, &bl_b, None, &mut m1).expect("b1");
    assert_ne!(
        index.slab.run(id_b).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );

    index.apply_removed(w1, &sq_b, &mut m1);
    index.apply_removed(w0, &sq_b, &mut m0);

    promote(&index, id_a);
    let v_a2 = index.slab.run(id_a).version.load(Ordering::Relaxed);
    assert_eq!(hot_slot(v_a2), Some(slot_a));
    assert_eq!(index.slab.run(id_a).generation(), gen_a + 1);
    assert!(!hot.hinted());
    index.or_hot(id_a, v_a, &mut scratch);
    assert!(!hot.hinted());
    assert_eq!(scores(&index, &ch_keep), vec![(w0, 4)]);
    assert!(hot.hinted());
}

#[test]
fn hot_run_delayed_switch_hot_preserves_unread_replacement_direct_mode() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    assert_eq!(w0, 0);
    let mut m1 = ChainBlockMap::default();

    let ch_a: Vec<ContentHash> = (0..6).map(|p| content(4300, p)).collect();
    let bl_a = blocks_of(&ch_a);
    let sq_a: Vec<SequenceHash> = bl_a.iter().map(|b| b.seq_hash).collect();
    index.apply_stored(w1, &bl_a, None, &mut m1).expect("a");
    let id_a = m1.get(bl_a[0].seq_hash).expect("id_a").run;
    promote(&index, id_a);
    assert_eq!(scores(&index, &ch_a), vec![(w1, 6)]);
    assert!(direct_hinted(
        &index,
        index.slab.run(id_a).version.load(Ordering::Relaxed)
    ));

    // Run dies and is recycled while a writer pauses after `direct_hinted`.
    index.apply_removed(w1, &sq_a, &mut m1);
    index.switch_hot(id_a, true);
    assert!(hot_slot(index.slab.run(id_a).version.load(Ordering::Relaxed)).is_none());

    let ch_b: Vec<ContentHash> = (0..6).map(|p| content(4301, p)).collect();
    let bl_b = blocks_of(&ch_b);
    index.apply_stored(w1, &bl_b, None, &mut m1).expect("b");
    assert_eq!(m1.get(bl_b[0].seq_hash).expect("id_b").run, id_a);
    promote(&index, id_a);

    // Delayed writer calls `switch_hot(id_a, false)`: unread replacement stays in HOT_DIRECT.
    index.switch_hot(id_a, false);
    let v_b = index.slab.run(id_a).version.load(Ordering::Relaxed);
    assert_ne!(v_b & HOT_DIRECT, 0);
    assert!(!index.has_cov(index.slab.coverage(id_a), w0));

    // Once read, `switch_hot(id_a, false)` switches to combined mode without touching worker 0.
    assert_eq!(scores(&index, &ch_b), vec![(w1, 6)]);
    index.switch_hot(id_a, false);
    assert_eq!(
        index.slab.run(id_a).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(scores(&index, &ch_b), vec![(w1, 6)]);
    assert!(!index.has_cov(index.slab.coverage(id_a), w0));

    // `switch_hot(..., true)` forces an unread direct run into combined mode for debug scans.
    let ch_c: Vec<ContentHash> = (0..4).map(|p| content(4302, p)).collect();
    let bl_c = blocks_of(&ch_c);
    index.apply_stored(w1, &bl_c, None, &mut m1).expect("c");
    let id_c = m1.get(bl_c[0].seq_hash).expect("id_c").run;
    promote(&index, id_c);
    index.switch_hot(id_c, true);
    assert_eq!(
        index.slab.run(id_c).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_eq!(scores(&index, &ch_c), vec![(w1, 4)]);
}

#[test]
fn hot_run_rejected_join_under_witness_churn_does_not_starve() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize},
        Barrier,
    };
    struct Done<'a>(&'a AtomicBool);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct ClearActive<'a>(&'a AtomicU32);
    impl Drop for ClearActive<'_> {
        fn drop(&mut self) {
            self.0.store(GONE, Ordering::SeqCst);
        }
    }

    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let w_blk = index.intern_worker("blk").expect("blk");
    let chain: Vec<ContentHash> = (0..8).map(|p| content(4310, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    assert_eq!(scores(&index, &chain), vec![(w0, 8)]);
    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");
    let (run, writer) = index.slab.run_and_writer(run_id);
    let (_, rev0) = run.snapshot_full(writer);
    assert_eq!(rev0.0 & HOT_DIRECT, 0);
    let hot = index.slab.hot_get(rev0.0).expect("hot");
    assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);

    let handoff_done = AtomicBool::new(false);
    let join_started = AtomicBool::new(false);
    let join_done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let clear = ClearActive(&index.active_runs[w_blk as usize]);
        index.active_runs[w_blk as usize].store(run_id, Ordering::SeqCst);
        s.spawn(|| {
            let _done = Done(&handoff_done);
            index.apply_removed(w0, &seqs, &mut m0);
        });
        let mut saw_gone = false;
        for _ in 0..2_000_000 {
            if hot.witness.0.load(Ordering::Acquire) == GONE {
                saw_gone = true;
                break;
            }
            if handoff_done.load(Ordering::Acquire) {
                break;
            }
            std::thread::yield_now();
        }
        if !saw_gone {
            drop(clear);
            panic!("witness handoff did not publish GONE before draining");
        }
        assert!(!handoff_done.load(Ordering::Acquire));
        assert!(run.confirm(rev0));
        assert!(!index.try_hot_flip(w2, run_id, rev0, 8, true));
        assert!(!index.try_hot_flip(w1, run_id, rev0, 8, false));
        s.spawn(|| {
            join_started.store(true, Ordering::Release);
            index
                .apply_stored(w2, &blocks, None, &mut m2)
                .expect("s2_mid");
            join_done.store(true, Ordering::Release);
        });
        while !join_started.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        for _ in 0..64 {
            assert!(!join_done.load(Ordering::Acquire));
            std::thread::yield_now();
        }
        drop(clear);
    });
    assert!(handoff_done.load(Ordering::Acquire));
    assert!(join_done.load(Ordering::Acquire));
    assert_eq!(hot.witness.0.load(Ordering::Acquire), w1);
    assert_eq!(index.worker_block_count(w2), 8);
    assert!(run.confirm(rev0));
    index.apply_removed(w2, &seqs, &mut m2);
    index
        .apply_stored(w0, &blocks, None, &mut m0)
        .expect("s0_re");

    let mut ext = chain.clone();
    ext.push(content(4311, 0));
    let ext_bl = blocks_of(&ext);
    index
        .apply_stored(w0, &ext_bl[8..], Some(seqs[7]), &mut m0)
        .expect("child");
    let (_, rev_child) = run.snapshot_full(writer);
    index.apply_removed(w0, &seqs, &mut m0);
    index.apply_removed(w1, &seqs, &mut m1);
    assert_eq!(hot.witness.0.load(Ordering::Acquire), GONE);
    assert!(run.confirm(rev_child));
    index
        .apply_stored(w2, &blocks, None, &mut m2)
        .expect("s2_empty");
    assert_eq!(hot.witness.0.load(Ordering::Acquire), w2);
    assert_eq!(index.worker_block_count(w2), 8);
    assert!(run.confirm(rev_child));
    index.apply_removed(w0, &[ext_bl[8].seq_hash], &mut m0);
    index
        .apply_stored(w0, &blocks, None, &mut m0)
        .expect("s0_c");
    index
        .apply_stored(w1, &blocks, None, &mut m1)
        .expect("s1_c");
    index.apply_removed(w2, &seqs, &mut m2);
    let (_, rev_churn) = run.snapshot_full(writer);

    let done = AtomicBool::new(false);
    let handoffs = AtomicUsize::new(0);
    let gate = Barrier::new(2);
    let mut start_handoffs = 0usize;
    std::thread::scope(|s| {
        s.spawn(|| {
            let _done = Done(&done);
            gate.wait();
            while !done.load(Ordering::Acquire) {
                index.apply_removed(w0, &seqs, &mut m0);
                index.apply_stored(w0, &blocks, None, &mut m0).expect("r0");
                index.apply_removed(w1, &seqs, &mut m1);
                index.apply_stored(w1, &blocks, None, &mut m1).expect("r1");
                handoffs.fetch_add(1, Ordering::Release);
            }
        });
        let _done = Done(&done);
        gate.wait();
        while handoffs.load(Ordering::Acquire) == 0 && !done.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        start_handoffs = handoffs.load(Ordering::Acquire);
        for _ in 0..200 {
            index.apply_stored(w2, &blocks, None, &mut m2).expect("s2");
            assert_eq!(index.worker_block_count(w2), 8);
            index.apply_removed(w2, &seqs, &mut m2);
            assert_eq!(index.worker_block_count(w2), 0);
        }
        while handoffs.load(Ordering::Acquire) <= start_handoffs && !done.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    });

    assert!(start_handoffs > 0);
    assert!(handoffs.load(Ordering::Acquire) > start_handoffs);
    assert!(run.confirm(rev_churn));
    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w1, 8)]);
    index.apply_removed(w0, &seqs, &mut m0);
    index.apply_removed(w1, &seqs, &mut m1);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert_eq!(index.stats().runs_live, 0);
}

#[test]
fn hot_run_witness_handoff_preserves_version_for_lookups_and_plan_lock() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize},
        Barrier,
    };
    struct Done<'a>(&'a AtomicBool);
    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let chain: Vec<ContentHash> = (0..8).map(|p| content(4320, p)).collect();
    let blocks = blocks_of(&chain);
    let seqs: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    index.apply_stored(w1, &blocks, None, &mut m1).expect("s1");
    index.apply_stored(w2, &blocks, None, &mut m2).expect("s2");

    let (run, writer) = index.slab.run_and_writer(run_id);
    let (_, rev_dir) = run.snapshot_full(writer);
    assert_ne!(rev_dir.0 & HOT_DIRECT, 0);
    let hot = index.slab.hot_get(rev_dir.0).expect("hot");
    assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);

    for _ in 0..10 {
        index.apply_removed(w0, &seqs, &mut m0);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w1);
        assert_eq!(run.version.load(Ordering::Acquire), rev_dir.0);
        assert!(run.confirm(rev_dir));
        index
            .apply_stored(w0, &blocks, None, &mut m0)
            .expect("d_r0");
        index.apply_removed(w1, &seqs, &mut m1);
        assert_eq!(hot.witness.0.load(Ordering::Acquire), w0);
        assert_eq!(run.version.load(Ordering::Acquire), rev_dir.0);
        assert!(run.confirm(rev_dir));
        index
            .apply_stored(w1, &blocks, None, &mut m1)
            .expect("d_r1");
    }

    assert_eq!(scores(&index, &chain), vec![(w0, 8), (w1, 8), (w2, 8)]);
    index.switch_hot(run_id, false);
    let (_, rev_comb) = run.snapshot_full(writer);
    assert_eq!(rev_comb.0 & HOT_DIRECT, 0);
    assert_eq!(run.snapshot().1, rev_comb);

    let done = AtomicBool::new(false);
    let handoffs = AtomicUsize::new(0);
    let gate = Barrier::new(2);
    let mut start_handoffs = 0usize;
    std::thread::scope(|s| {
        s.spawn(|| {
            let _done = Done(&done);
            gate.wait();
            while !done.load(Ordering::Acquire) {
                index.apply_removed(w0, &seqs, &mut m0);
                index.apply_stored(w0, &blocks, None, &mut m0).expect("r0");
                index.apply_removed(w1, &seqs, &mut m1);
                index.apply_stored(w1, &blocks, None, &mut m1).expect("r1");
                handoffs.fetch_add(1, Ordering::Release);
            }
        });
        let _done = Done(&done);
        gate.wait();
        while handoffs.load(Ordering::Acquire) == 0 && !done.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        start_handoffs = handoffs.load(Ordering::Acquire);
        for _ in 0..500 {
            let (_, r_snap) = run.snapshot();
            assert_eq!(r_snap, rev_comb);
            assert!(scores(&index, &chain).contains(&(w2, 8)));
            assert!(run.confirm(r_snap));
            let (_, w_snap) = run.snapshot_full(writer);
            assert_eq!(w_snap, rev_comb);
            assert!(run.confirm(w_snap));
        }
        while handoffs.load(Ordering::Acquire) <= start_handoffs && !done.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    });
    assert!(start_handoffs > 0);
    assert!(handoffs.load(Ordering::Acquire) > start_handoffs);
    assert_eq!(run.version.load(Ordering::Acquire), rev_comb.0);

    let died_before = index.stats().runs_died;
    for k in 0..16u64 {
        let mut full = chain.clone();
        full.push(content(4330 + k, 0));
        let bl = blocks_of(&full);
        index
            .apply_stored(w2, &bl[8..], Some(seqs[7]), &mut m2)
            .expect("grow_child");
        assert_eq!(scores(&index, &full), vec![(w0, 8), (w1, 8), (w2, 9)]);
    }
    assert_eq!(index.stats().runs_died, died_before);
}

#[test]
fn full_child_table_at_arena_cap_returns_cap_without_retry_or_livelock() {
    use std::sync::Barrier;

    let index = ChainIndex::with_max_workers(16);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    let base: Vec<ContentHash> = (0..2).map(|p| content(4400, p)).collect();
    let base_bl = blocks_of(&base);
    index
        .apply_stored(w0, &base_bl, None, &mut m0)
        .expect("base0");
    index
        .apply_stored(w1, &base_bl, None, &mut m1)
        .expect("base1");
    let parent_id = m0.get(base_bl[0].seq_hash).expect("parent").run;

    for k in 0..2u64 {
        let mut full = base.clone();
        full.push(content(4401 + k, 0));
        let bl = blocks_of(&full);
        index
            .apply_stored(w0, &bl[2..], Some(base_bl[1].seq_hash), &mut m0)
            .expect("fill_child");
    }

    let scratch: Vec<_> = (0..2u64)
        .map(|k| blocks_of(&[content(4410 + k, 0)]))
        .collect();
    for blocks in &scratch {
        index
            .apply_stored(w2, blocks, None, &mut m2)
            .expect("scratch");
    }
    for blocks in &scratch {
        index.apply_removed(w2, &[blocks[0].seq_hash], &mut m2);
    }

    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    let free_before = index.stats().arena_free_bytes;
    assert!(free_before > 0);

    let mut one_new = base.clone();
    one_new.push(content(4420, 0));
    let one_bl = blocks_of(&one_new);
    let v_before = index.slab.run(parent_id).version.load(Ordering::Acquire);
    let err = index
        .apply_stored(w0, &one_bl[2..], Some(base_bl[1].seq_hash), &mut m0)
        .expect_err("cap");
    assert!(matches!(err, ApplyError::ArenaCapReached { placed: 0 }));
    assert_eq!(
        index.slab.run(parent_id).version.load(Ordering::Acquire),
        v_before + 2
    );
    assert_eq!(index.stats().arena_free_bytes, free_before);

    let parent_seq = base_bl[1].seq_hash;
    for r in 0..64u64 {
        let mut ch0 = base.clone();
        ch0.push(content(4500 + r * 2, 0));
        let bl0 = blocks_of(&ch0);
        let mut ch1 = base.clone();
        ch1.push(content(4501 + r * 2, 0));
        let bl1 = blocks_of(&ch1);
        let barrier = Barrier::new(2);
        let v_round = index.slab.run(parent_id).version.load(Ordering::Acquire);
        let (r0, r1) = std::thread::scope(|s| {
            let idx = &index;
            let b = &barrier;
            let m0_ref = &mut m0;
            let m1_ref = &mut m1;
            let h0 = s.spawn(move || {
                b.wait();
                idx.apply_stored(w0, &bl0[2..], Some(parent_seq), m0_ref)
            });
            let h1 = s.spawn(move || {
                b.wait();
                idx.apply_stored(w1, &bl1[2..], Some(parent_seq), m1_ref)
            });
            (h0.join().expect("w0"), h1.join().expect("w1"))
        });
        assert!(matches!(r0, Err(ApplyError::ArenaCapReached { placed: 0 })));
        assert!(matches!(r1, Err(ApplyError::ArenaCapReached { placed: 0 })));
        assert_eq!(
            index.slab.run(parent_id).version.load(Ordering::Acquire),
            v_round + 4
        );
    }

    assert_eq!(index.stats().arena_free_bytes, free_before);
    for k in 0..2u64 {
        let mut full = base.clone();
        full.push(content(4401 + k, 0));
        assert_eq!(scores(&index, &full), vec![(w0, 3), (w1, 2)]);
    }
}

#[test]
fn seqlock_wrap_in_one_index_keeps_other_index_snapshots_valid() {
    let idx_a = ChainIndex::with_max_workers(16);
    let idx_b = ChainIndex::with_max_workers(16);

    let wa = idx_a.intern_worker("wa").expect("wa");
    let wb0 = idx_b.intern_worker("wb0").expect("wb0");
    let wb1 = idx_b.intern_worker("wb1").expect("wb1");
    let wb2 = idx_b.intern_worker("wb2").expect("wb2");
    let mut ma = ChainBlockMap::default();
    let mut mb0 = ChainBlockMap::default();
    let mut mb1 = ChainBlockMap::default();

    let ch_a: Vec<ContentHash> = (0..4).map(|p| content(4600, p)).collect();
    let bl_a = blocks_of(&ch_a);
    idx_a.apply_stored(wa, &bl_a, None, &mut ma).expect("a");
    let run_a_id = ma.get(bl_a[0].seq_hash).expect("ra").run;
    promote(&idx_a, run_a_id);

    let ch_b: Vec<ContentHash> = (0..4).map(|p| content(4601, p)).collect();
    let bl_b = blocks_of(&ch_b);
    idx_b.apply_stored(wb0, &bl_b, None, &mut mb0).expect("b0");
    let run_b_id = mb0.get(bl_b[0].seq_hash).expect("rb").run;
    promote(&idx_b, run_b_id);
    idx_b.apply_stored(wb1, &bl_b, None, &mut mb1).expect("b1");

    let mut ch_b_seed = ch_b.clone();
    ch_b_seed.push(content(4602, 0));
    let bl_b_seed = blocks_of(&ch_b_seed);
    idx_b
        .apply_stored(wb0, &bl_b_seed[4..], Some(bl_b[3].seq_hash), &mut mb0)
        .expect("b_seed");

    let run_a = idx_a.slab.run(run_a_id);
    let (run_b, writer_b) = idx_b.slab.run_and_writer(run_b_id);
    let (_, snap_b) = run_b.snapshot();
    let (_, full_b) = run_b.snapshot_full(writer_b);
    assert_eq!(idx_a.slab.wraps.load(Ordering::Acquire), 0);
    assert_eq!(idx_b.slab.wraps.load(Ordering::Acquire), 0);

    let (_, snap_a_pre) = run_a.snapshot();
    let high_a = snap_a_pre.0 & !SEQ_MASK;
    for _ in 0..2 {
        run_a
            .version
            .store(high_a | (SEQ_MASK - 1), Ordering::Relaxed);
        run_a.begin_update();
        run_a.end_update();
    }
    while run_a.version.load(Ordering::Relaxed) & SEQ_MASK != snap_a_pre.0 & SEQ_MASK {
        run_a.begin_update();
        run_a.end_update();
    }
    assert_eq!(run_a.version.load(Ordering::Relaxed), snap_a_pre.0);
    assert_eq!(idx_a.slab.wraps.load(Ordering::Acquire), 2);
    assert_eq!(idx_b.slab.wraps.load(Ordering::Acquire), 0);

    assert!(!run_a.confirm(snap_a_pre));
    assert!(run_b.confirm(snap_b));
    assert!(run_b.confirm(full_b));
    assert!(idx_b.try_hot_flip(wb2, run_b_id, full_b, 4, true));

    let child_h = content(4603, 0).0;
    let (cb, ce) = idx_b
        .arena
        .alloc_pair([child_h].into_iter(), [4603].into_iter(), capacity_for(1))
        .expect("pair");
    let child_id = idx_b
        .slab
        .alloc(
            4,
            run_b_id,
            Window {
                block: cb,
                base: 0,
                engine: ce,
                len: 1,
                children: NONE,
                partials: NONE,
                forwards: NONE,
            },
        )
        .expect("child");
    set(idx_b.slab.coverage(child_id), wb0);
    assert!(matches!(
        idx_b.insert_child(run_b_id, child_id, 4, child_h, full_b),
        Claim::Inserted
    ));
    let mut ch_b_child = ch_b.clone();
    ch_b_child.push(content(4603, 0));
    assert_eq!(
        scores(&idx_b, &ch_b_child),
        vec![(wb0, 5), (wb1, 4), (wb2, 4)]
    );
}

#[test]
fn hot_run_contention_tag_distinguishes_high_generation_bits() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let chain: Vec<ContentHash> = (0..4).map(|p| content(4610, p)).collect();
    let blocks = blocks_of(&chain);
    let mut map = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut map).expect("s0");
    let run_id = map.get(blocks[0].seq_hash).expect("run").run;
    let run = index.slab.run(run_id);
    let low = run.version.load(Ordering::Relaxed) & 0xFFFF_FFFF;
    let gen0 = run.generation();
    assert_eq!(gen0, 0);

    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(run_id, gen0));
        assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());
        assert!(index.slab.hot.get().is_none());
    }
    let slot = run_id as usize & 63;
    assert_eq!(
        index.hot_misses[slot].load(Ordering::Relaxed),
        (u64::from(run_id) << 4) | (PROMOTE_MISSES - 1)
    );

    let gen_b28 = 1u32 << 28;
    run.version
        .store((u64::from(gen_b28) << 32) | low, Ordering::Relaxed);
    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(run_id, gen_b28));
        assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());
        assert!(index.slab.hot.get().is_none());
    }
    assert_eq!(
        index.hot_misses[slot].load(Ordering::Relaxed),
        (u64::from(gen_b28) << 32) | (u64::from(run_id) << 4) | (PROMOTE_MISSES - 1)
    );

    let gen_b31 = gen_b28 | (1u32 << 31);
    run.version
        .store((u64::from(gen_b31) << 32) | low, Ordering::Relaxed);
    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(run_id, gen_b31));
        assert!(hot_slot(run.version.load(Ordering::Relaxed)).is_none());
        assert!(index.slab.hot.get().is_none());
    }
    assert_eq!(
        index.hot_misses[slot].load(Ordering::Relaxed),
        (u64::from(gen_b31) << 32) | (u64::from(run_id) << 4) | (PROMOTE_MISSES - 1)
    );

    drop(index.lock_slow(run_id, gen_b31));
    let v = run.version.load(Ordering::Relaxed);
    assert_eq!(index.hot_misses[slot].load(Ordering::Relaxed), 0);
    assert!(hot_slot(v).is_some());
    assert_eq!(v & HOT_DIRECT, HOT_DIRECT);
    assert_eq!(run.generation(), gen_b31);
    let mut dst = [0u64; 1];
    index.or_hot(run_id, v, &mut dst);
    assert_eq!(dst, [1u64 << w0]);
    assert!(index.slab.hot_get(v).expect("hot").hinted());
}

#[test]
fn claim_locked_replans_in_place_append_after_last_child_unlinks_at_arena_cap() {
    let index = ChainIndex::with_max_workers(16);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    let base: Vec<ContentHash> = (0..2).map(|p| content(5000, p)).collect();
    let base_bl = blocks_of(&base);
    index
        .apply_stored(w0, &base_bl, None, &mut m0)
        .expect("base0");
    index
        .apply_stored(w1, &base_bl, None, &mut m1)
        .expect("base1");
    let parent_id = m0.get(base_bl[0].seq_hash).expect("parent").run;

    let mut child_ids = Vec::new();
    for k in 0..4u64 {
        let mut full = base.clone();
        full.push(content(5001 + k, 0));
        let bl = blocks_of(&full);
        index
            .apply_stored(w1, &bl[2..], Some(base_bl[1].seq_hash), &mut m1)
            .expect("child");
        child_ids.push(m1.get(bl[2].seq_hash).expect("cid").run);
    }
    let table_before = index.slab.run(parent_id).children.load(Ordering::Relaxed);
    assert_eq!(index.arena.table_slots(table_before), 4);
    assert_eq!(index.arena.table_live(table_before), 4);

    let dummy_base: Vec<ContentHash> = (0..2).map(|p| content(5010, p)).collect();
    let dummy_bl = blocks_of(&dummy_base);
    index
        .apply_stored(w2, &dummy_bl, None, &mut m2)
        .expect("dummy");
    let mut dummy_ext = dummy_base.clone();
    dummy_ext.push(content(5011, 0));
    let dummy_ext_bl = blocks_of(&dummy_ext);
    let w3 = index.intern_worker("w3").expect("w3");
    let mut m3 = ChainBlockMap::default();
    index
        .apply_stored(w3, &dummy_bl, None, &mut m3)
        .expect("dummy3");
    index
        .apply_stored(w2, &dummy_ext_bl[2..], Some(dummy_bl[1].seq_hash), &mut m2)
        .expect("consume_free_2slot");
    assert!(index.arena.free_tables[0].is_empty());

    let mut scratch_full = dummy_base.clone();
    scratch_full.push(content(5012, 0));
    let scratch_bl = blocks_of(&scratch_full);
    index
        .apply_stored(w2, &scratch_bl[2..], Some(dummy_bl[1].seq_hash), &mut m2)
        .expect("scratch");
    index.apply_removed(w2, &[scratch_bl[2].seq_hash], &mut m2);
    assert!(index.arena.free_tables[0].is_empty());

    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    assert!(index.arena.alloc_table(MIN_TABLE_SLOTS).is_none());

    let mut ext = base.clone();
    ext.push(content(5020, 0));
    let ext_bl = blocks_of(&ext);
    let live_before = index.slab.allocated() - index.slab.free.len();

    let res = std::thread::scope(|s| {
        let meta = index.slab.writer(parent_id).meta.lock();
        let handle =
            s.spawn(|| index.apply_stored(w0, &ext_bl[2..], Some(base_bl[1].seq_hash), &mut m0));
        let mut saw_alloc = false;
        for _ in 0..2_000_000 {
            if index.slab.allocated() - index.slab.free.len() > live_before {
                saw_alloc = true;
                break;
            }
            std::thread::yield_now();
        }
        assert!(saw_alloc, "writer did not reserve speculative child");
        let (run, writer) = index.slab.run_and_writer(parent_id);
        for &cid in &child_ids {
            index.unlink_child(parent_id, run, writer, cid);
        }
        clear(index.slab.coverage(parent_id), w1);
        assert_eq!(run.children.load(Ordering::Relaxed), NONE);
        assert!(index.arena.free_tables[0].is_empty());
        drop(meta);
        handle.join().expect("join")
    });

    res.expect("emptied cold leaf at arena cap should replan into in-place append");
    assert_eq!(
        m0.get(ext_bl[2].seq_hash),
        Some(BlockRef {
            run: parent_id,
            offset: 2
        })
    );
    assert_eq!(index.slab.run(parent_id).len(), 3);
    assert_eq!(
        index.slab.run(parent_id).children.load(Ordering::Relaxed),
        NONE
    );
    assert_eq!(scores(&index, &ext), vec![(w0, 3)]);
    assert_eq!(index.stats().cap_refusals, 0);
    for cid in child_ids {
        index.discard_run(cid, w1);
    }
}

#[test]
fn claim_locked_leaf_append_predicate_boundaries() {
    let alloc_child =
        |idx: &ChainIndex, parent: u32, len: usize, seed: u64, w: u32| -> (u32, u64) {
            let hs: Vec<u64> = (0..len).map(|i| content(seed, i).0).collect();
            let (b, e) = idx
                .arena
                .alloc_pair(
                    hs.iter().copied(),
                    hs.iter().map(|h| h ^ 0x55),
                    capacity_for(len),
                )
                .expect("pair");
            let cid = idx
                .slab
                .alloc(
                    0,
                    parent,
                    Window {
                        block: b,
                        base: 0,
                        engine: e,
                        len: len as u32,
                        children: NONE,
                        partials: NONE,
                        forwards: NONE,
                    },
                )
                .expect("slab");
            set(idx.slab.coverage(cid), w);
            (cid, hs[0])
        };

    let idx = ChainIndex::with_max_workers(16);
    let w0 = idx.intern_worker("w0").expect("w0");
    let w1 = idx.intern_worker("w1").expect("w1");
    let mut m0 = ChainBlockMap::default();
    let ch5: Vec<ContentHash> = (0..5).map(|p| content(5100, p)).collect();
    let bl5 = blocks_of(&ch5);
    idx.apply_stored(w0, &bl5, None, &mut m0).expect("s5");
    let rid = m0.get(bl5[0].seq_hash).expect("rid").run;
    let suf = {
        let mut meta = idx.slab.writer(rid).meta.lock();
        idx.split_locked(rid, &mut meta, 3).ok().expect("split")
    };
    let suf_run = idx.slab.run(suf);
    let suf_gen = suf_run.generation();
    assert_eq!(suf_run.base.load(Ordering::Relaxed), 3);
    assert_eq!(suf_run.len(), 2);
    let (used, cls) = unpack_array(
        idx.arena
            .array_header(suf_run.block.load(Ordering::Relaxed))
            .load(Ordering::Acquire),
    );
    assert_eq!(used, 5);
    assert_eq!(class_capacity(cls), 8);

    let (c_fit, h_fit) = alloc_child(&idx, suf, 3, 5101, w0);
    assert!(matches!(
        idx.claim_locked(w0, suf, suf_gen, 2, c_fit, h_fit),
        Claim::Changed
    ));
    idx.discard_run(c_fit, w0);

    let (c_over, h_over) = alloc_child(&idx, suf, 4, 5102, w0);
    assert!(matches!(
        idx.claim_locked(w0, suf, suf_gen, 2, c_over, h_over),
        Claim::Changed
    ));
    idx.discard_run(c_over, w0);

    let (c_mid, h_mid) = alloc_child(&idx, suf, 1, 5104, w0);
    assert!(matches!(
        idx.claim_locked(w0, suf, suf_gen, 1, c_mid, h_mid),
        Claim::Inserted
    ));

    let (c_has_children, h_has_children) = alloc_child(&idx, suf, 1, 5103, w0);
    assert!(matches!(
        idx.claim_locked(w0, suf, suf_gen, 2, c_has_children, h_has_children),
        Claim::Inserted
    ));

    let ch2: Vec<ContentHash> = (0..2).map(|p| content(5110, p)).collect();
    let bl2 = blocks_of(&ch2);
    idx.apply_stored(w0, &bl2, None, &mut m0).expect("s2_hot");
    let hot_id = m0.get(bl2[0].seq_hash).expect("hot").run;
    promote(&idx, hot_id);
    let hot_gen = idx.slab.run(hot_id).generation();
    let (c_hot, h_hot) = alloc_child(&idx, hot_id, 1, 5111, w0);
    assert!(matches!(
        idx.claim_locked(w0, hot_id, hot_gen, 2, c_hot, h_hot),
        Claim::Changed
    ));
    assert_eq!(idx.slab.run(hot_id).children.load(Ordering::Relaxed), NONE);
    idx.discard_run(c_hot, w0);

    let (c_hot_over, h_hot_over) = alloc_child(&idx, hot_id, 7, 5112, w0);
    assert!(matches!(
        idx.claim_locked(w0, hot_id, hot_gen, 2, c_hot_over, h_hot_over),
        Claim::Changed
    ));
    assert_eq!(idx.slab.run(hot_id).children.load(Ordering::Relaxed), NONE);
    idx.discard_run(c_hot_over, w0);

    let ch2_sh: Vec<ContentHash> = (0..2).map(|p| content(5113, p)).collect();
    let bl2_sh = blocks_of(&ch2_sh);
    let mut m1_hot = ChainBlockMap::default();
    idx.apply_stored(w0, &bl2_sh, None, &mut m0)
        .expect("s2_hsh0");
    idx.apply_stored(w1, &bl2_sh, None, &mut m1_hot)
        .expect("s2_hsh1");
    let hot_sh = m0.get(bl2_sh[0].seq_hash).expect("hot_sh").run;
    promote(&idx, hot_sh);
    let hot_sh_gen = idx.slab.run(hot_sh).generation();
    let (c_hot_sh, h_hot_sh) = alloc_child(&idx, hot_sh, 1, 5114, w0);
    assert!(matches!(
        idx.claim_locked(w0, hot_sh, hot_sh_gen, 2, c_hot_sh, h_hot_sh),
        Claim::Inserted
    ));

    let ch_fwd: Vec<ContentHash> = (0..2).map(|p| content(5120, p)).collect();
    let bl_fwd = blocks_of(&ch_fwd);
    idx.apply_stored(w0, &bl_fwd, None, &mut m0)
        .expect("s2_fwd");
    let fwd_id = m0.get(bl_fwd[0].seq_hash).expect("fwd").run;
    let fwd_gen = idx.slab.run(fwd_id).generation();
    let dummy_fwd = idx.arena.alloc_table(MIN_TABLE_SLOTS).expect("fwd_tbl");
    idx.slab
        .writer(fwd_id)
        .forwards
        .store(dummy_fwd, Ordering::Relaxed);
    let (c_fwd, h_fwd) = alloc_child(&idx, fwd_id, 1, 5121, w0);
    assert!(matches!(
        idx.claim_locked(w0, fwd_id, fwd_gen, 2, c_fwd, h_fwd),
        Claim::Inserted
    ));
    idx.slab
        .writer(fwd_id)
        .forwards
        .store(NONE, Ordering::Relaxed);
    idx.arena.free_table(dummy_fwd);

    let ch_used: Vec<ContentHash> = (0..2).map(|p| content(5130, p)).collect();
    let bl_used = blocks_of(&ch_used);
    idx.apply_stored(w0, &bl_used, None, &mut m0)
        .expect("s2_used");
    let used_id = m0.get(bl_used[0].seq_hash).expect("used").run;
    let used_gen = idx.slab.run(used_id).generation();
    idx.arena
        .array_header(idx.slab.run(used_id).block.load(Ordering::Relaxed))
        .fetch_add(1, Ordering::AcqRel);
    let (c_used, h_used) = alloc_child(&idx, used_id, 1, 5131, w0);
    assert!(matches!(
        idx.claim_locked(w0, used_id, used_gen, 2, c_used, h_used),
        Claim::Changed
    ));
    idx.discard_run(c_used, w0);

    let ch_shared: Vec<ContentHash> = (0..2).map(|p| content(5140, p)).collect();
    let bl_shared = blocks_of(&ch_shared);
    let mut m1 = ChainBlockMap::default();
    idx.apply_stored(w0, &bl_shared, None, &mut m0)
        .expect("s2_sh0");
    idx.apply_stored(w1, &bl_shared, None, &mut m1)
        .expect("s2_sh1");
    let shared_id = m0.get(bl_shared[0].seq_hash).expect("shared").run;
    let shared_gen = idx.slab.run(shared_id).generation();
    let (c_shared, h_shared) = alloc_child(&idx, shared_id, 1, 5141, w0);
    assert!(matches!(
        idx.claim_locked(w0, shared_id, shared_gen, 2, c_shared, h_shared),
        Claim::Inserted
    ));

    let ch_rec: Vec<ContentHash> = (0..2).map(|p| content(5145, p)).collect();
    let bl_rec = blocks_of(&ch_rec);
    idx.apply_stored(w0, &bl_rec, None, &mut m0)
        .expect("s2_rec0");
    let dead_rec_seq: Vec<SequenceHash> = bl_rec.iter().map(|b| b.seq_hash).collect();
    idx.apply_removed(w0, &dead_rec_seq, &mut m0);
    let ch_rec2: Vec<ContentHash> = (0..2).map(|p| content(5146, p)).collect();
    let bl_rec2 = blocks_of(&ch_rec2);
    idx.apply_stored(w0, &bl_rec2, None, &mut m0)
        .expect("s2_rec1");
    idx.apply_stored(w1, &bl_rec2, None, &mut m1)
        .expect("s2_rec1_sh");
    let rec_id = m0.get(bl_rec2[0].seq_hash).expect("rec").run;
    let rec_gen = idx.slab.run(rec_id).generation();
    assert!(rec_gen >= 1);
    let (c_rec, h_rec) = alloc_child(&idx, rec_id, 7, 5147, w0);
    assert!(matches!(
        idx.claim_locked(w0, rec_id, rec_gen, 2, c_rec, h_rec),
        Claim::Inserted
    ));
}

#[test]
fn claim_locked_reuses_reserved_pair_instead_of_clearing_worker_on_moved_hash() {
    for hot in [false, true] {
        let index = ChainIndex::with_max_workers(16);
        let w0 = index.intern_worker("w0").expect("w0");
        let w1 = index.intern_worker("w1").expect("w1");
        let w2 = index.intern_worker("w2").expect("w2");
        let mut m0 = ChainBlockMap::default();
        let mut m1 = ChainBlockMap::default();
        let mut m2 = ChainBlockMap::default();

        let ab: Vec<ContentHash> = (0..2).map(|p| content(5250, p)).collect();
        let ab_bl = blocks_of(&ab);
        index.apply_stored(w0, &ab_bl, None, &mut m0).expect("ab0");
        let parent_id = m0.get(ab_bl[0].seq_hash).expect("parent").run;
        if hot {
            promote(&index, parent_id);
        }
        index.apply_stored(w1, &ab_bl, None, &mut m1).expect("ab1");

        let mut child_ids = Vec::new();
        for k in 0..4u64 {
            let mut full = ab.clone();
            full.push(content(5251 + k, 0));
            let bl = blocks_of(&full);
            index
                .apply_stored(w1, &bl[2..], Some(ab_bl[1].seq_hash), &mut m1)
                .expect("child");
            child_ids.push(m1.get(bl[2].seq_hash).expect("cid").run);
        }
        let table_before = index.slab.run(parent_id).children.load(Ordering::Relaxed);
        assert_eq!(index.arena.table_slots(table_before), 4);
        assert_eq!(index.arena.table_live(table_before), 4);

        let ef: Vec<ContentHash> = (0..2).map(|p| content(5260, p)).collect();
        let ef_bl = blocks_of(&ef);
        index.apply_stored(w0, &ef_bl, None, &mut m0).expect("ef0");

        let dummy7: Vec<ContentHash> = (0..7).map(|p| content(5270, p)).collect();
        let dummy7_bl = blocks_of(&dummy7);
        index
            .apply_stored(w2, &dummy7_bl, None, &mut m2)
            .expect("dummy7");
        let dummy7_seq: Vec<SequenceHash> = dummy7_bl.iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w2, &dummy7_seq, &mut m2);
        assert_eq!(index.arena.free_arrays[ARRAY_CLASSES + 1].len(), 1);
        for list in &index.arena.free_tables {
            while list.pop().is_some() {}
        }
        for list in &index.arena.free_partials {
            while list.pop().is_some() {}
        }
        index
            .arena
            .next
            .store((WORD_DIR * WORD_CHUNK - 6) as u64, Ordering::Relaxed);

        let mut ext = ab.clone();
        ext.extend((0..7).map(|p| content(5280, p)));
        let mut ext_bl = blocks_of(&ext);
        ext_bl[8].seq_hash = ef_bl[1].seq_hash;
        let live_before = index.slab.allocated() - index.slab.free.len();

        let res = std::thread::scope(|s| {
            let meta = index.slab.writer(parent_id).meta.lock();
            let handle =
                s.spawn(|| index.apply_stored(w0, &ext_bl[2..], Some(ab_bl[1].seq_hash), &mut m0));
            let mut saw_alloc = false;
            for _ in 0..2_000_000 {
                if index.slab.allocated() - index.slab.free.len() > live_before {
                    saw_alloc = true;
                    break;
                }
                std::thread::yield_now();
            }
            assert!(saw_alloc, "writer did not reserve 7-block child");
            let (run, writer, cov) = index.slab.run_writer_and_coverage(parent_id);
            for &cid in &child_ids {
                index.unlink_child(parent_id, run, writer, cid);
            }
            index.apply_hot(parent_id, cov, Some((w1, false)), false);
            assert_eq!(run.children.load(Ordering::Relaxed), NONE);
            assert!(index.arena.free_tables[0].is_empty());
            assert!(index.arena.free_partials[0].is_empty());
            assert!(index.arena.free_arrays[ARRAY_CLASSES + 1].is_empty());
            drop(meta);
            handle.join().expect("join")
        });

        res.expect("reusing 12-slot pair must leave 6 words so E stays without clearing w0");
        assert_eq!(index.slab.run(parent_id).len(), 9);
        assert_eq!(
            index.slab.run(parent_id).children.load(Ordering::Relaxed),
            NONE
        );
        assert_eq!(
            m0.get(ef_bl[1].seq_hash),
            Some(BlockRef {
                run: parent_id,
                offset: 8,
            })
        );
        assert!(m0.contains_key(ef_bl[0].seq_hash));
        assert_eq!(scores(&index, &ef[..1]), vec![(w0, 1)]);
        assert_eq!(scores(&index, &ext), vec![(w0, 9)]);
        assert_eq!(index.worker_block_count(w0), 10);
        assert_eq!(index.stats().cap_refusals, 0);
        assert_eq!(
            index.arena.used(),
            (WORD_DIR * WORD_CHUNK - 2) as u64,
            "only the 4-word partial table for E should consume fresh words"
        );
        for cid in child_ids {
            index.discard_run(cid, w1);
        }
    }
}

#[test]
fn claim_locked_reuses_discarded_pair_on_link_failure_for_cold_leaf() {
    let index = ChainIndex::with_max_workers(16);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();

    let base: Vec<ContentHash> = (0..2).map(|p| content(5200, p)).collect();
    let base_bl = blocks_of(&base);
    index
        .apply_stored(w0, &base_bl, None, &mut m0)
        .expect("base0");
    index
        .apply_stored(w1, &base_bl, None, &mut m1)
        .expect("base1");
    let parent_id = m0.get(base_bl[0].seq_hash).expect("parent").run;
    let (used0, cls0) = unpack_array(
        index
            .arena
            .array_header(index.slab.run(parent_id).block.load(Ordering::Relaxed))
            .load(Ordering::Acquire),
    );
    assert_eq!(used0, 2);
    assert_eq!(class_capacity(cls0), 8);

    let mut child_ids = Vec::new();
    for k in 0..4u64 {
        let mut full = base.clone();
        full.push(content(5201 + k, 0));
        let bl = blocks_of(&full);
        index
            .apply_stored(w1, &bl[2..], Some(base_bl[1].seq_hash), &mut m1)
            .expect("child");
        child_ids.push(m1.get(bl[2].seq_hash).expect("cid").run);
    }
    let table_before = index.slab.run(parent_id).children.load(Ordering::Relaxed);
    assert_eq!(index.arena.table_slots(table_before), 4);
    assert_eq!(index.arena.table_live(table_before), 4);

    let dummy7: Vec<ContentHash> = (0..7).map(|p| content(5210, p)).collect();
    let dummy7_bl = blocks_of(&dummy7);
    index
        .apply_stored(w2, &dummy7_bl, None, &mut m2)
        .expect("dummy7");
    let dummy7_seq: Vec<SequenceHash> = dummy7_bl.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w2, &dummy7_seq, &mut m2);
    assert_eq!(index.arena.free_arrays[ARRAY_CLASSES + 1].len(), 1);
    while index.arena.free_tables[0].pop().is_some() {}
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    assert!(index.arena.alloc_table(MIN_TABLE_SLOTS).is_none());

    let mut ext = base.clone();
    ext.extend((0..7).map(|p| content(5220, p)));
    let ext_bl = blocks_of(&ext);
    let live_before = index.slab.allocated() - index.slab.free.len();

    let res = std::thread::scope(|s| {
        let meta = index.slab.writer(parent_id).meta.lock();
        let handle =
            s.spawn(|| index.apply_stored(w0, &ext_bl[2..], Some(base_bl[1].seq_hash), &mut m0));
        let mut saw_alloc = false;
        for _ in 0..2_000_000 {
            if index.slab.allocated() - index.slab.free.len() > live_before {
                saw_alloc = true;
                break;
            }
            std::thread::yield_now();
        }
        assert!(saw_alloc, "writer did not reserve 7-block child");
        let (run, writer) = index.slab.run_and_writer(parent_id);
        for &cid in &child_ids {
            index.unlink_child(parent_id, run, writer, cid);
        }
        clear(index.slab.coverage(parent_id), w1);
        assert_eq!(run.children.load(Ordering::Relaxed), NONE);
        assert!(index.arena.free_tables[0].is_empty());
        assert!(index.arena.free_arrays[ARRAY_CLASSES + 1].is_empty());
        drop(meta);
        handle.join().expect("join")
    });

    res.expect("exclusive cold leaf should replan and reuse discarded 12-slot pair");
    assert_eq!(index.slab.run(parent_id).len(), 9);
    assert_eq!(
        index.slab.run(parent_id).children.load(Ordering::Relaxed),
        NONE
    );
    for (i, b) in ext_bl.iter().enumerate() {
        assert_eq!(
            m0.get(b.seq_hash),
            Some(BlockRef {
                run: parent_id,
                offset: i as u32,
            })
        );
    }
    assert_eq!(scores(&index, &ext), vec![(w0, 9)]);
    assert_eq!(index.stats().cap_refusals, 0);
    for cid in child_ids {
        index.discard_run(cid, w1);
    }

    let idx2 = ChainIndex::with_max_workers(16);
    let a0 = idx2.intern_worker("a0").expect("a0");
    let a1 = idx2.intern_worker("a1").expect("a1");
    let mut ma0 = ChainBlockMap::default();
    let mut ma1 = ChainBlockMap::default();
    let b_sh: Vec<ContentHash> = (0..2).map(|p| content(5230, p)).collect();
    let bl_sh = blocks_of(&b_sh);
    idx2.apply_stored(a0, &bl_sh, None, &mut ma0).expect("sh0");
    idx2.apply_stored(a1, &bl_sh, None, &mut ma1).expect("sh1");
    let shared_id = ma0.get(bl_sh[0].seq_hash).expect("sh").run;
    let shared_gen = idx2.slab.run(shared_id).generation();

    let b_ht: Vec<ContentHash> = (0..2).map(|p| content(5231, p)).collect();
    let bl_ht = blocks_of(&b_ht);
    idx2.apply_stored(a0, &bl_ht, None, &mut ma0).expect("ht0");
    let hot_id = ma0.get(bl_ht[0].seq_hash).expect("ht").run;
    promote(&idx2, hot_id);
    let hot_gen = idx2.slab.run(hot_id).generation();

    let b_hsh: Vec<ContentHash> = (0..2).map(|p| content(5234, p)).collect();
    let bl_hsh = blocks_of(&b_hsh);
    idx2.apply_stored(a0, &bl_hsh, None, &mut ma0)
        .expect("hsh0");
    idx2.apply_stored(a1, &bl_hsh, None, &mut ma1)
        .expect("hsh1");
    let hot_sh_id = ma0.get(bl_hsh[0].seq_hash).expect("hsh").run;
    promote(&idx2, hot_sh_id);
    let hot_sh_gen = idx2.slab.run(hot_sh_id).generation();

    let make_c = |parent: u32, seed: u64, len: usize| {
        let ch: Vec<u64> = (0..len).map(|p| content(seed, p).0).collect();
        let h = ch[0];
        let (b, e) = idx2
            .arena
            .alloc_pair(
                ch.iter().copied(),
                ch.iter().map(|x| x ^ 0x33),
                capacity_for(len),
            )
            .expect("pair");
        let cid = idx2
            .slab
            .alloc(
                0,
                parent,
                Window {
                    block: b,
                    base: 0,
                    engine: e,
                    len: len as u32,
                    children: NONE,
                    partials: NONE,
                    forwards: NONE,
                },
            )
            .expect("slab");
        set(idx2.slab.coverage(cid), a0);
        (cid, h)
    };
    let (c_sh, h_sh) = make_c(shared_id, 5232, 1);
    let (c_ht, h_ht) = make_c(hot_id, 5233, 7);
    let (c_hsh, h_hsh) = make_c(hot_sh_id, 5235, 1);
    while idx2.arena.free_tables[0].pop().is_some() {}
    idx2.arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    assert!(idx2.arena.alloc_table(MIN_TABLE_SLOTS).is_none());
    assert!(matches!(
        idx2.claim_locked(a0, shared_id, shared_gen, 2, c_sh, h_sh),
        Claim::Full
    ));
    assert!(matches!(
        idx2.claim_locked(a0, hot_sh_id, hot_sh_gen, 2, c_hsh, h_hsh),
        Claim::Full
    ));
    assert!(matches!(
        idx2.claim_locked(a0, hot_id, hot_gen, 2, c_ht, h_ht),
        Claim::Changed
    ));
    idx2.discard_run(c_sh, a0);
    idx2.discard_run(c_hsh, a0);
    idx2.discard_run(c_ht, a0);
}

#[test]
fn promoted_four_block_leaf_appends_in_place_at_slab_cap() {
    let index = ChainIndex::with_max_workers(16);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();

    let ext: Vec<ContentHash> = (0..13).map(|p| content(5300, p)).collect();
    let ext_bl = blocks_of(&ext);
    index
        .apply_stored(w0, &ext_bl[..4], None, &mut m0)
        .expect("w0_4");
    index
        .apply_stored(w1, &ext_bl[..4], None, &mut m1)
        .expect("w1_4");
    let run_id = m0.get(ext_bl[0].seq_hash).expect("run").run;
    let run = index.slab.run(run_id);
    let (used0, cls0) = unpack_array(
        index
            .arena
            .array_header(run.block.load(Ordering::Relaxed))
            .load(Ordering::Acquire),
    );
    assert_eq!(used0, 4);
    assert_eq!(class_capacity(cls0), 8);

    promote(&index, run_id);
    let v_prom = run.version.load(Ordering::Relaxed);
    assert!(hot_slot(v_prom).is_some());
    assert_eq!(v_prom & HOT_DIRECT, HOT_DIRECT);

    let seq4: Vec<SequenceHash> = ext_bl[..4].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &seq4, &mut m1);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    while index.slab.free.pop().is_some() {}

    let v_before = run.version.load(Ordering::Relaxed);
    index
        .apply_stored(w0, &ext_bl[4..6], Some(ext_bl[3].seq_hash), &mut m0)
        .expect("promoted 4-block leaf should append in place at slab cap");
    let v_after = run.version.load(Ordering::Relaxed);
    assert_eq!(v_after, v_before);
    assert_eq!(v_after & HOT_DIRECT, HOT_DIRECT);
    assert_eq!(
        index
            .slab
            .hot_get(v_after)
            .expect("hot")
            .witness
            .0
            .load(Ordering::Acquire),
        w0
    );
    assert_eq!(run.len(), 6);
    assert_eq!(run.children.load(Ordering::Relaxed), NONE);
    for (i, b) in ext_bl.iter().enumerate().take(6) {
        assert_eq!(
            m0.get(b.seq_hash),
            Some(BlockRef {
                run: run_id,
                offset: i as u32,
            })
        );
    }
    assert_eq!(index.worker_blocks[w0 as usize].load(Ordering::Relaxed), 6);
    assert_eq!(
        index.distinct_blocks[w0 as usize].load(Ordering::Relaxed),
        6
    );
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 0);

    let old_block = run.block.load(Ordering::Relaxed);
    let free_before = index.arena.free_pair_words();
    index
        .apply_stored(w0, &ext_bl[6..9], Some(ext_bl[5].seq_hash), &mut m0)
        .expect("exclusive promoted leaf should replace hash pair at slab cap");
    let v9 = run.version.load(Ordering::Relaxed);
    assert_eq!(v9, v_after + 2);
    assert_eq!(v9 & HOT_DIRECT, HOT_DIRECT);
    let new_block = run.block.load(Ordering::Relaxed);
    assert_ne!(new_block, old_block);
    assert_eq!(run.base.load(Ordering::Relaxed), 0);
    let (used9, cls9) = unpack_array(index.arena.array_header(new_block).load(Ordering::Acquire));
    assert_eq!(used9, 9);
    assert_eq!(class_capacity(cls9), 12);
    assert!(index.arena.free_pair_words() > free_before);
    assert_eq!(run.len(), 9);
    assert_eq!(run.children.load(Ordering::Relaxed), NONE);
    for (i, b) in ext_bl.iter().enumerate().take(9) {
        assert_eq!(
            m0.get(b.seq_hash),
            Some(BlockRef {
                run: run_id,
                offset: i as u32,
            })
        );
    }
    assert_eq!(index.worker_blocks[w0 as usize].load(Ordering::Relaxed), 9);
    assert_eq!(
        index.distinct_blocks[w0 as usize].load(Ordering::Relaxed),
        9
    );
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(scores(&index, &ext[..9]), vec![(w0, 9)]);

    index.switch_hot(run_id, true);
    assert_eq!(run.version.load(Ordering::Relaxed) & HOT_DIRECT, 0);
    index
        .apply_stored(w0, &ext_bl[..10], None, &mut m0)
        .expect("combined hot leaf should append in place via full-chain walk");
    assert_eq!(run.version.load(Ordering::Relaxed) & 1, 0);
    assert_eq!(run.len(), 10);
    assert_eq!(
        m0.get(ext_bl[9].seq_hash),
        Some(BlockRef {
            run: run_id,
            offset: 9,
        })
    );
    assert_eq!(index.worker_blocks[w0 as usize].load(Ordering::Relaxed), 10);
    assert_eq!(
        index.distinct_blocks[w0 as usize].load(Ordering::Relaxed),
        10
    );
    assert_eq!(scores(&index, &ext[..10]), vec![(w0, 10)]);

    index
        .apply_stored(w1, &ext_bl[..10], None, &mut m1)
        .expect("w1 rejoin lock-free");
    let v_shared = run.version.load(Ordering::Relaxed);
    let hot_run = index.slab.hot_get(v_shared).expect("hot");
    assert_eq!(hot_run.witness.0.load(Ordering::Acquire), w0);
    assert_does_not_block_in_drain(&index.active_runs[w0 as usize], run_id, || {
        assert!(index
            .apply_stored(w1, &ext_bl[10..11], Some(ext_bl[9].seq_hash), &mut m1)
            .is_err());
    });
    assert_eq!(hot_run.witness.0.load(Ordering::Acquire), w0);
    for _ in 0..3 {
        assert!(index
            .apply_stored(w0, &ext_bl[10..11], Some(ext_bl[9].seq_hash), &mut m0)
            .is_err());
        assert_eq!(run.version.load(Ordering::Relaxed), v_shared);
    }
    assert_eq!(run.len(), 10);
    assert_eq!(index.worker_blocks[w0 as usize].load(Ordering::Relaxed), 10);
    assert_eq!(
        index.distinct_blocks[w0 as usize].load(Ordering::Relaxed),
        10
    );
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 4);
    assert_eq!(index.debug_blocks().len(), 20);

    let seq10: Vec<SequenceHash> = ext_bl[..10].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &seq10, &mut m1);
    for list in &index.arena.free_arrays {
        while list.pop().is_some() {}
    }
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    let (_, rev_cap) = run.snapshot();
    let v_cap = rev_cap.0;
    for _ in 0..4 {
        assert!(index
            .apply_stored(w0, &ext_bl[10..13], Some(ext_bl[9].seq_hash), &mut m0)
            .is_err());
        assert_eq!(run.version.load(Ordering::Relaxed), v_cap);
        assert!(run.confirm(rev_cap));
        assert_eq!(hot_run.witness.0.load(Ordering::Acquire), w0);
    }
    assert_eq!(run.len(), 10);
    assert_eq!(index.worker_blocks[w0 as usize].load(Ordering::Relaxed), 10);
    assert_eq!(
        index.distinct_blocks[w0 as usize].load(Ordering::Relaxed),
        10
    );
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 8);
    assert_eq!(scores(&index, &ext[..10]), vec![(w0, 10)]);
    index
        .apply_stored(w1, &ext_bl[..10], None, &mut m1)
        .expect("w1 lock-free join succeeds after refused growth restores witness");
    assert_eq!(scores(&index, &ext[..10]), vec![(w0, 10), (w1, 10)]);
    index.apply_removed(w1, &seq10, &mut m1);

    let hi_idx = ChainIndex::with_max_workers(128);
    let mut ids = Vec::with_capacity(66);
    for i in 0..66 {
        ids.push(hi_idx.intern_worker(&format!("hw{i}")).expect("hw"));
    }
    let (w_lo, w_hi) = (ids[1], ids[65]);
    assert_eq!(w_lo & 63, w_hi & 63);
    let mut m_lo = ChainBlockMap::default();
    let mut m_hi = ChainBlockMap::default();
    let hi_ch: Vec<ContentHash> = (0..13).map(|p| content(5310, p)).collect();
    let hi_bl = blocks_of(&hi_ch);
    hi_idx
        .apply_stored(w_hi, &hi_bl[..4], None, &mut m_hi)
        .expect("hi4");
    hi_idx
        .apply_stored(w_lo, &hi_bl[..4], None, &mut m_lo)
        .expect("lo4");
    let hi_run_id = m_hi.get(hi_bl[0].seq_hash).expect("hi_run").run;
    promote(&hi_idx, hi_run_id);
    hi_idx
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    while hi_idx.slab.free.pop().is_some() {}

    let v_hi_shared = hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed);
    assert!(hi_idx
        .apply_stored(w_hi, &hi_bl[4..6], Some(hi_bl[3].seq_hash), &mut m_hi)
        .is_err());
    assert_eq!(
        hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed),
        v_hi_shared
    );
    assert_eq!(hi_idx.slab.run(hi_run_id).len(), 4);

    let lo_seq: Vec<SequenceHash> = hi_bl[..4].iter().map(|b| b.seq_hash).collect();
    hi_idx.apply_removed(w_lo, &lo_seq, &mut m_lo);
    hi_idx
        .apply_stored(w_hi, &hi_bl[4..6], Some(hi_bl[3].seq_hash), &mut m_hi)
        .expect("exclusive high worker promoted leaf should append in place");
    assert_eq!(hi_idx.slab.run(hi_run_id).len(), 6);
    assert_eq!(scores(&hi_idx, &hi_ch[..6]), vec![(w_hi, 6)]);
    assert_eq!(
        hi_idx.worker_blocks[w_hi as usize].load(Ordering::Relaxed),
        6
    );
    assert_eq!(
        hi_idx.distinct_blocks[w_hi as usize].load(Ordering::Relaxed),
        6
    );

    hi_idx.switch_hot(hi_run_id, true);
    assert_eq!(
        hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert_blocks_in_drain(&hi_idx.active_runs[w_lo as usize], hi_run_id, || {
        hi_idx
            .apply_stored(w_hi, &hi_bl[6..7], Some(hi_bl[5].seq_hash), &mut m_hi)
            .expect("drain_hot grow in place");
    });
    assert_eq!(hi_idx.slab.run(hi_run_id).len(), 7);
    assert_eq!(
        hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed) & 1,
        0
    );

    let v_pre_rep = hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed);
    assert_blocks_in_drain(&hi_idx.active_runs[w_lo as usize], hi_run_id, || {
        hi_idx
            .apply_stored(w_hi, &hi_bl[7..10], Some(hi_bl[6].seq_hash), &mut m_hi)
            .expect("drain_hot grow pair replace");
    });
    assert_eq!(hi_idx.slab.run(hi_run_id).len(), 10);
    assert_eq!(
        hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed),
        v_pre_rep + 2
    );
    assert_eq!(scores(&hi_idx, &hi_ch[..10]), vec![(w_hi, 10)]);
    assert_eq!(hi_idx.debug_blocks().len(), 10);

    let mut revalidate = |slice: &[StoredBlock], parent: SequenceHash, check_no_bump: bool| {
        use std::sync::atomic::AtomicBool;
        let pin = &hi_idx.active_runs[w_lo as usize];
        let v_cur = hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed);
        let hot = hi_idx.slab.hot_get(v_cur).expect("hot");
        let free0 = hi_idx.arena.free_pair_words();
        let used0 = hi_idx.arena.used();
        let hits = Arc::new(AtomicUsize::new(0));
        let done = AtomicBool::new(false);
        let mut res = Ok(());
        std::thread::scope(|scope| {
            struct ClearPin<'a>(&'a AtomicU32);
            impl Drop for ClearPin<'_> {
                fn drop(&mut self) {
                    self.0.store(GONE, Ordering::SeqCst);
                }
            }
            let guard = ClearPin(pin);
            pin.store(hi_run_id, Ordering::SeqCst);
            let ch = Arc::clone(&hits);
            let d = &done;
            let idx = &hi_idx;
            let m = &mut m_hi;
            let r_out = &mut res;
            scope.spawn(move || {
                *r_out = with_drain_busy_hook(hi_run_id, ch, || {
                    idx.apply_stored(w_hi, slice, Some(parent), m)
                });
                d.store(true, Ordering::Release);
            });
            let mut observed = false;
            for _ in 0..2_000_000 {
                if hits.load(Ordering::Acquire) >= 2 {
                    observed = true;
                    break;
                }
                if done.load(Ordering::Acquire) {
                    break;
                }
                std::thread::yield_now();
            }
            if !observed {
                drop(guard);
                panic!("hot growth did not enter drain_hot");
            }
            test_set_stripe(hot, w_lo, true);
            drop(guard);
        });
        assert!(res.is_err());
        assert_eq!(hi_idx.slab.run(hi_run_id).len(), 10);
        assert_eq!(
            hi_idx.slab.run(hi_run_id).version.load(Ordering::Relaxed) & 1,
            0
        );
        assert_eq!(
            hi_idx.worker_blocks[w_hi as usize].load(Ordering::Relaxed),
            10
        );
        assert_eq!(
            hi_idx.distinct_blocks[w_hi as usize].load(Ordering::Relaxed),
            10
        );
        if check_no_bump {
            assert_eq!(hi_idx.arena.free_pair_words(), free0);
            assert_eq!(hi_idx.arena.used(), used0);
        }
        test_set_stripe(hot, w_lo, false);
    };
    revalidate(&hi_bl[10..11], hi_bl[9].seq_hash, false);
    revalidate(&hi_bl[10..13], hi_bl[9].seq_hash, true);
}

#[test]
fn hot_run_promotion_migrates_worker_64_joined_while_waiting_for_meta() {
    use std::sync::atomic::AtomicBool;
    let index = ChainIndex::with_max_workers(128);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    assert_eq!(index.coverage_words(), 1);
    let chain: Vec<ContentHash> = (0..4).map(|p| content(5320, p)).collect();
    let blocks = blocks_of(&chain);
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    let exp = index.slab.run(run_id).generation();
    for _ in 0..(PROMOTE_MISSES - 1) {
        drop(index.lock_slow(run_id, exp));
    }
    assert!(hot_slot(index.slab.run(run_id).version.load(Ordering::Relaxed)).is_none());

    let ready = Arc::new(AtomicBool::new(false));
    let mut w64 = 0;
    let mut join_res = Ok(());
    std::thread::scope(|scope| {
        let meta = index.slab.writer(run_id).meta.lock();
        let ready_child = Arc::clone(&ready);
        let idx = &index;
        let bl = &blocks;
        let m1_ref = &mut m1;
        let res_ref = &mut join_res;
        scope.spawn(move || {
            *res_ref = with_lock_slow_hook(run_id, ready_child, || {
                idx.apply_stored(w1, bl, None, m1_ref)
            });
        });
        let mut observed = false;
        for _ in 0..2_000_000 {
            if ready.load(Ordering::Acquire) {
                observed = true;
                break;
            }
            std::thread::yield_now();
        }
        assert!(observed, "contended apply_stored did not enter lock_slow");
        for i in 2..=64 {
            w64 = index.intern_worker(&format!("pw{i}")).expect("pw");
        }
        assert_eq!(w64, 64);
        assert_eq!(index.coverage_words(), 2);
        set(index.slab.coverage(run_id), w64);
        assert_eq!(index.slab.coverage(run_id).word(1), 1);
        drop(meta);
    });
    join_res.expect("w1 contended store should promote and join");

    let v = index.slab.run(run_id).version.load(Ordering::Relaxed);
    assert!(hot_slot(v).is_some());
    assert_eq!(v & HOT_DIRECT, HOT_DIRECT);
    assert!(index.has_cov(index.slab.coverage(run_id), w0));
    assert!(index.has_cov(index.slab.coverage(run_id), w1));
    assert!(index.has_cov(index.slab.coverage(run_id), w64));
    assert_eq!(index.slab.coverage(run_id).word(1), 0);
    assert_eq!(scores(&index, &chain), vec![(w0, 4), (w1, 4), (w64, 4)]);

    index.switch_hot(run_id, true);
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );
    assert!(index.has_cov(index.slab.coverage(run_id), w64));
    assert_eq!(index.slab.coverage(run_id).word(1), 1);
    assert_eq!(scores(&index, &chain), vec![(w0, 4), (w1, 4), (w64, 4)]);
}

#[test]
fn hot_run_copy_hot_derives_word_bound_from_interned_not_live_words() {
    let index = ChainIndex::with_max_workers(128);
    let w0 = index.intern_worker("w0").expect("w0");
    let mut w64 = 0;
    for i in 1..=64 {
        w64 = index.intern_worker(&format!("cw{i}")).expect("cw");
    }
    assert_eq!(w64, 64);
    let chain: Vec<ContentHash> = (0..4).map(|p| content(5330, p)).collect();
    let blocks = blocks_of(&chain);
    let mut m0 = ChainBlockMap::default();
    let mut m64 = ChainBlockMap::default();
    index.apply_stored(w0, &blocks, None, &mut m0).expect("s0");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);
    index.switch_hot(run_id, true);
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) & HOT_DIRECT,
        0
    );

    index.slab.live_words.store(1, Ordering::Relaxed);
    index
        .apply_stored(w64, &blocks, None, &mut m64)
        .expect("w64 combined join");
    index.slab.live_words.store(2, Ordering::Release);

    assert!(index.has_cov(index.slab.coverage(run_id), w64));
    assert_eq!(index.slab.coverage(run_id).word(1), 1);
    assert_eq!(scores(&index, &chain), vec![(w0, 4), (w64, 4)]);
}

#[test]
fn promoted_leaf_grows_at_slab_cap_with_exact_replacement_arena_words() {
    let index = ChainIndex::with_max_workers(16);
    let w0 = index.intern_worker("w0").expect("w0");
    let mut m0 = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..9).map(|p| content(5340, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w0, &blocks[..6], None, &mut m0)
        .expect("s6");
    let run_id = m0.get(blocks[0].seq_hash).expect("run").run;
    promote(&index, run_id);

    for list in &index.arena.free_arrays {
        while list.pop().is_some() {}
    }
    for list in &index.arena.free_tables {
        while list.pop().is_some() {}
    }
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    while index.slab.free.pop().is_some() {}
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 25) as u64, Ordering::Relaxed);

    index
        .apply_stored(w0, &blocks[6..9], Some(blocks[5].seq_hash), &mut m0)
        .expect("exclusive promoted leaf should grow using the exact 25 remaining arena words");
    assert_eq!(index.slab.run(run_id).len(), 9);
    assert_eq!(
        index.slab.run(run_id).children.load(Ordering::Relaxed),
        NONE
    );
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(scores(&index, &chain), vec![(w0, 9)]);

    let idx2 = ChainIndex::with_max_workers(16);
    let a0 = idx2.intern_worker("a0").expect("a0");
    let a1 = idx2.intern_worker("a1").expect("a1");
    let mut ma0 = ChainBlockMap::default();
    let mut ma1 = ChainBlockMap::default();
    let c_dead: Vec<ContentHash> = (0..4).map(|p| content(5341, p)).collect();
    let b_dead = blocks_of(&c_dead);
    idx2.apply_stored(a0, &b_dead, None, &mut ma0)
        .expect("dead_seed");
    let c2: Vec<ContentHash> = (0..9).map(|p| content(5342, p)).collect();
    let b2 = blocks_of(&c2);
    idx2.apply_stored(a0, &b2[..6], None, &mut ma0)
        .expect("c2_6");
    idx2.apply_stored(a1, &b2[..6], None, &mut ma1)
        .expect("c2_6_share");
    let r2 = ma0.get(b2[0].seq_hash).expect("r2").run;
    promote(&idx2, r2);
    let dead_seq: Vec<SequenceHash> = b_dead.iter().map(|b| b.seq_hash).collect();
    idx2.apply_removed(a0, &dead_seq, &mut ma0);
    assert!(!idx2.slab.free.is_empty());
    idx2.slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    idx2.apply_stored(a0, &b2[6..9], Some(b2[5].seq_hash), &mut ma0)
        .expect("recycled slab id should still allow child creation at slab.next cap");
    let child_id = ma0.get(b2[6].seq_hash).expect("child").run;
    assert_ne!(child_id, r2);
    assert_eq!(scores(&idx2, &c2), vec![(a0, 9), (a1, 6)]);

    let idx3 = ChainIndex::with_max_workers(16);
    let c0 = idx3.intern_worker("c0").expect("c0");
    let c1 = idx3.intern_worker("c1").expect("c1");
    let mut mc0 = ChainBlockMap::default();
    let ch3: Vec<ContentHash> = (0..9).map(|p| content(5343, p)).collect();
    let bl3 = blocks_of(&ch3);
    idx3.apply_stored(c0, &bl3[..6], None, &mut mc0)
        .expect("c0_6");
    let r3 = mc0.get(bl3[0].seq_hash).expect("r3").run;
    promote(&idx3, r3);
    let other_ch: Vec<ContentHash> = (0..2).map(|p| content(5344, p)).collect();
    let other_bl = blocks_of(&other_ch);
    for list in &idx3.arena.free_arrays {
        while list.pop().is_some() {}
    }
    for list in &idx3.arena.free_tables {
        while list.pop().is_some() {}
    }
    while idx3.slab.free.pop().is_some() {}
    let (other_b, other_e) = idx3
        .arena
        .alloc_pair(
            other_bl.iter().map(|b| b.content_hash.0),
            other_bl.iter().map(|b| b.seq_hash.0),
            capacity_for(other_bl.len()),
        )
        .expect("other pair");
    idx3.slab
        .next
        .store((RUN_DIR * RUN_CHUNK - 1) as u32, Ordering::Relaxed);
    idx3.arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 25) as u64, Ordering::Relaxed);
    use std::sync::atomic::AtomicBool;
    let entered = Arc::new(AtomicBool::new(false));
    let resume = Arc::new(AtomicBool::new(false));
    let done = AtomicBool::new(false);
    let other_len = other_bl.len() as u32;
    let mut store_res = Ok(());
    let taken = std::thread::scope(|s| {
        struct ResumeGuard(Arc<AtomicBool>);
        impl Drop for ResumeGuard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let guard = ResumeGuard(Arc::clone(&resume));
        let entered_ext = Arc::clone(&entered);
        let resume_ext = Arc::clone(&resume);
        let done_ref = &done;
        let idx_ref = &idx3;
        let bl3_ref = &bl3;
        let m_ref = &mut mc0;
        let res_ref = &mut store_res;
        let extender = s.spawn(move || {
            let hook: AllocPairHook = Box::new(move || {
                entered_ext.store(true, Ordering::Release);
                for _ in 0..2_000_000 {
                    if resume_ext.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::yield_now();
                }
            });
            *res_ref = with_alloc_pair_pause_hook(hook, || {
                idx_ref.apply_stored(c0, &bl3_ref[6..9], Some(bl3_ref[5].seq_hash), m_ref)
            });
            done_ref.store(true, Ordering::Release);
        });
        let mut paused = false;
        for _ in 0..2_000_000 {
            if entered.load(Ordering::Acquire) {
                paused = true;
                break;
            }
            if done.load(Ordering::Acquire) {
                break;
            }
            std::thread::yield_now();
        }
        assert!(paused, "extender did not pause at its first alloc_pair");
        let taken = idx3
            .slab
            .alloc(
                0,
                ROOT,
                Window {
                    block: other_b,
                    base: 0,
                    engine: other_e,
                    len: other_len,
                    children: NONE,
                    partials: NONE,
                    forwards: NONE,
                },
            )
            .expect("competing writer takes last run id while extender is paused at alloc_pair");
        drop(guard);
        extender.join().expect("extender join");
        taken
    });
    store_res.expect(
        "exclusive promoted leaf grows with 25 arena words while last run id is claimed mid-alloc",
    );
    assert_eq!(idx3.slab.allocated(), RUN_DIR * RUN_CHUNK);
    assert_eq!(idx3.slab.run(r3).len(), 9);
    assert_eq!(idx3.slab.run(r3).children.load(Ordering::Relaxed), NONE);
    assert_eq!(idx3.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(scores(&idx3, &ch3), vec![(c0, 9)]);
    idx3.discard_run(taken, c1);
}

#[test]
fn promoted_leaf_in_place_growth_preserves_arena_words_for_moved_block_split() {
    let index = ChainIndex::with_max_workers(16);
    let w0 = index.intern_worker("w0").expect("w0");
    let mut m0 = ChainBlockMap::default();
    let abcd: Vec<ContentHash> = (0..4).map(|p| content(5350, p)).collect();
    let abcd_bl = blocks_of(&abcd);
    let ef: Vec<ContentHash> = (0..2).map(|p| content(5351, p)).collect();
    let ef_bl = blocks_of(&ef);
    index
        .apply_stored(w0, &abcd_bl, None, &mut m0)
        .expect("abcd");
    let run_id = m0.get(abcd_bl[0].seq_hash).expect("abcd_run").run;
    promote(&index, run_id);
    index.apply_stored(w0, &ef_bl, None, &mut m0).expect("ef");
    for list in &index.arena.free_arrays {
        while list.pop().is_some() {}
    }
    for list in &index.arena.free_tables {
        while list.pop().is_some() {}
    }
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 17) as u64, Ordering::Relaxed);

    index
        .apply_stored(w0, &ef_bl[..1], Some(abcd_bl[3].seq_hash), &mut m0)
        .expect(
            "restoring E after promoted ABCD should append in place and split EF without clearing",
        );
    let mut abcde = abcd.clone();
    abcde.push(ef[0]);
    assert_eq!(index.slab.run(run_id).len(), 5);
    assert_eq!(
        index.slab.run(run_id).children.load(Ordering::Relaxed),
        NONE
    );
    assert_eq!(index.worker_block_count(w0), 6);
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(scores(&index, &abcde), vec![(w0, 5)]);
    assert!(m0.contains_key(ef_bl[1].seq_hash));

    let idx2 = ChainIndex::with_max_workers(16);
    let u0 = idx2.intern_worker("u0").expect("u0");
    let mut mu0 = ChainBlockMap::default();
    let ch2: Vec<ContentHash> = (0..9).map(|p| content(5352, p)).collect();
    let bl2 = blocks_of(&ch2);
    idx2.apply_stored(u0, &bl2[..6], None, &mut mu0)
        .expect("u0_6");
    let r2 = mu0.get(bl2[0].seq_hash).expect("r2").run;
    promote(&idx2, r2);
    idx2.apply_removed(u0, &[bl2[4].seq_hash, bl2[5].seq_hash], &mut mu0);
    let g_content = content(5352, 99);
    let fg_bl = vec![
        bl2[5],
        StoredBlock {
            content_hash: g_content,
            seq_hash: SequenceHash(g_content.0 ^ 0x5555),
        },
    ];
    idx2.apply_stored(u0, &fg_bl, None, &mut mu0)
        .expect("u0_fg");
    for list in &idx2.arena.free_arrays {
        while list.pop().is_some() {}
    }
    for list in &idx2.arena.free_tables {
        while list.pop().is_some() {}
    }
    for list in &idx2.arena.free_partials {
        while list.pop().is_some() {}
    }
    idx2.arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 17) as u64, Ordering::Relaxed);
    let err2 = idx2
        .apply_stored(u0, &bl2[4..9], Some(bl2[3].seq_hash), &mut mu0)
        .expect_err("declining 25-word growth must preserve 17 words for moved-block split");
    assert!(
        matches!(err2, ApplyError::ArenaCapReached { placed: 2 }),
        "expected placed: 2, got {err2:?}"
    );
    assert_eq!(idx2.slab.run(r2).len(), 6);
    assert_eq!(idx2.slab.run(r2).children.load(Ordering::Relaxed), NONE);
    assert_eq!(idx2.slab.run(r2).version.load(Ordering::Relaxed) & 1, 0);
    assert_eq!(idx2.worker_block_count(u0), 7);
    assert_eq!(scores(&idx2, &ch2[..6]), vec![(u0, 6)]);
    assert!(mu0.contains_key(fg_bl[1].seq_hash));

    use std::sync::atomic::AtomicBool;
    let idx4 = ChainIndex::with_max_workers(16);
    let q0 = idx4.intern_worker("q0").expect("q0");
    let q1 = idx4.intern_worker("q1").expect("q1");
    let q2 = idx4.intern_worker("q2").expect("q2");
    let mut mq0 = ChainBlockMap::default();
    let ch4: Vec<ContentHash> = (0..9).map(|p| content(5354, p)).collect();
    let bl4 = blocks_of(&ch4);
    idx4.apply_stored(q0, &bl4[..6], None, &mut mq0)
        .expect("q0_6");
    let r4 = mq0.get(bl4[0].seq_hash).expect("r4").run;
    promote(&idx4, r4);
    for list in &idx4.arena.free_arrays {
        while list.pop().is_some() {}
    }
    for list in &idx4.arena.free_tables {
        while list.pop().is_some() {}
    }
    idx4.arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 25) as u64, Ordering::Relaxed);
    let (_, rev4) = idx4.slab.run(r4).snapshot_full(idx4.slab.writer(r4));
    let hot4 = idx4.slab.hot_get(rev4.0).expect("hot4");
    let hits4 = Arc::new(AtomicUsize::new(0));
    let done4 = AtomicBool::new(false);
    let mut res4 = Ok(());
    std::thread::scope(|scope| {
        struct ClearPin<'a>(&'a AtomicU32);
        impl Drop for ClearPin<'_> {
            fn drop(&mut self) {
                self.0.store(GONE, Ordering::SeqCst);
            }
        }
        let pin = &idx4.active_runs[q1 as usize];
        let guard = ClearPin(pin);
        pin.store(r4, Ordering::SeqCst);
        let ch = Arc::clone(&hits4);
        let d = &done4;
        let idx_ref = &idx4;
        let bl4_ref = &bl4;
        let m_ref = &mut mq0;
        let r_out = &mut res4;
        scope.spawn(move || {
            *r_out = with_drain_busy_hook(r4, ch, || {
                idx_ref.apply_stored(q0, &bl4_ref[6..9], Some(bl4_ref[5].seq_hash), m_ref)
            });
            d.store(true, Ordering::Release);
        });
        let mut observed = false;
        for _ in 0..2_000_000 {
            if hits4.load(Ordering::Acquire) >= 2 {
                observed = true;
                break;
            }
            if done4.load(Ordering::Acquire) {
                break;
            }
            std::thread::yield_now();
        }
        assert!(observed, "realloc growth did not enter drain_hot");
        assert_eq!(idx4.slab.run(r4).version.load(Ordering::Acquire), rev4.0);
        assert!(idx4.slab.run(r4).confirm(rev4));
        assert_eq!(hot4.witness.0.load(Ordering::Acquire), GONE);
        assert!(!idx4.try_hot_flip(q2, r4, rev4, 6, true));
        assert_eq!(idx4.arena.used(), (WORD_DIR * WORD_CHUNK - 25) as u64);
        test_set_stripe(hot4, q1, true);
        drop(guard);
    });
    res4.expect("concurrent join before realloc must leave all 25 words for 23-word child");
    assert_eq!(hot4.witness.0.load(Ordering::Acquire), q0);
    assert_ne!(mq0.get(bl4[6].seq_hash).expect("child").run, r4);
    assert_eq!(idx4.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(scores(&idx4, &ch4), vec![(q0, 9), (q1, 6)]);

    let idx5 = ChainIndex::with_max_workers(16);
    let t0 = idx5.intern_worker("t0").expect("t0");
    let t1 = idx5.intern_worker("t1").expect("t1");
    let mut mt0 = ChainBlockMap::default();
    let mut mt1 = ChainBlockMap::default();
    let abcd5: Vec<ContentHash> = (0..4).map(|p| content(5355, p)).collect();
    let abcd5_bl = blocks_of(&abcd5);
    let x5 = blocks_of(&[content(5356, 0)]);
    let ef5: Vec<ContentHash> = (0..2).map(|p| content(5357, p)).collect();
    let ef5_bl = blocks_of(&ef5);
    idx5.apply_stored(t0, &abcd5_bl, None, &mut mt0)
        .expect("t0_abcd");
    let r5 = mt0.get(abcd5_bl[0].seq_hash).expect("r5").run;
    promote(&idx5, r5);
    idx5.apply_stored(t1, &abcd5_bl, None, &mut mt1)
        .expect("t1_abcd");
    idx5.apply_stored(t1, &x5, Some(abcd5_bl[3].seq_hash), &mut mt1)
        .expect("t1_x");
    idx5.apply_stored(t0, &ef5_bl, None, &mut mt0)
        .expect("t0_ef");
    let r5_gen = idx5.slab.run(r5).generation();
    let (c5_b, c5_e) = idx5
        .arena
        .alloc_pair(
            [ef5_bl[0].content_hash.0].into_iter(),
            [ef5_bl[0].seq_hash.0].into_iter(),
            capacity_for(1),
        )
        .expect("c5_pair");
    let c5 = idx5
        .slab
        .alloc(
            0,
            r5,
            Window {
                block: c5_b,
                base: 0,
                engine: c5_e,
                len: 1,
                children: NONE,
                partials: NONE,
                forwards: NONE,
            },
        )
        .expect("c5_run");
    set(idx5.slab.coverage(c5), t0);
    for list in &idx5.arena.free_arrays {
        while list.pop().is_some() {}
    }
    for list in &idx5.arena.free_tables {
        while list.pop().is_some() {}
    }
    let t1_all: Vec<SequenceHash> = abcd5_bl.iter().chain(&x5).map(|b| b.seq_hash).collect();
    idx5.apply_removed(t1, &t1_all, &mut mt1);
    assert_eq!(idx5.slab.run(r5).children.load(Ordering::Relaxed), NONE);
    assert!(!idx5.arena.free_tables[0].is_empty());
    idx5.arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 10) as u64, Ordering::Relaxed);
    assert!(matches!(
        idx5.claim_locked(t0, r5, r5_gen, 4, c5, ef5_bl[0].content_hash.0),
        Claim::Changed
    ));
    assert_eq!(idx5.slab.run(r5).children.load(Ordering::Relaxed), NONE);
    assert!(!idx5.arena.free_tables[0].is_empty());
    idx5.discard_run(c5, t0);
    idx5.apply_stored(t0, &ef5_bl[..1], Some(abcd5_bl[3].seq_hash), &mut mt0)
        .expect("restarted store appends E in place and splits EF with recycled table + 10 words");
    let mut abcde5 = abcd5.clone();
    abcde5.push(ef5[0]);
    assert_eq!(idx5.slab.run(r5).len(), 5);
    assert_eq!(idx5.slab.run(r5).children.load(Ordering::Relaxed), NONE);
    assert_eq!(idx5.worker_block_count(t0), 6);
    assert_eq!(idx5.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(scores(&idx5, &abcde5), vec![(t0, 5)]);
    assert!(mt0.contains_key(ef5_bl[1].seq_hash));

    let idx3 = ChainIndex::with_max_workers(16);
    let p0 = idx3.intern_worker("p0").expect("p0");
    let p1 = idx3.intern_worker("p1").expect("p1");
    let mut mp0 = ChainBlockMap::default();
    let ch3: Vec<ContentHash> = (0..6).map(|p| content(5353, p)).collect();
    let bl3 = blocks_of(&ch3);
    idx3.apply_stored(p0, &bl3[..4], None, &mut mp0)
        .expect("p0_4");
    let r3 = mp0.get(bl3[0].seq_hash).expect("r3").run;
    promote(&idx3, r3);
    let hot3 = idx3
        .slab
        .hot_get(idx3.slab.run(r3).version.load(Ordering::Relaxed))
        .expect("hot3");
    let hits = Arc::new(AtomicUsize::new(0));
    let done = AtomicBool::new(false);
    let mut res = Ok(());
    std::thread::scope(|scope| {
        struct ClearPin<'a>(&'a AtomicU32);
        impl Drop for ClearPin<'_> {
            fn drop(&mut self) {
                self.0.store(GONE, Ordering::SeqCst);
            }
        }
        let pin = &idx3.active_runs[p1 as usize];
        let guard = ClearPin(pin);
        pin.store(r3, Ordering::SeqCst);
        let ch = Arc::clone(&hits);
        let d = &done;
        let idx_ref = &idx3;
        let bl3_ref = &bl3;
        let m_ref = &mut mp0;
        let r_out = &mut res;
        scope.spawn(move || {
            *r_out = with_drain_busy_hook(r3, ch, || {
                idx_ref.apply_stored(p0, &bl3_ref[4..6], Some(bl3_ref[3].seq_hash), m_ref)
            });
            d.store(true, Ordering::Release);
        });
        let mut observed = false;
        for _ in 0..2_000_000 {
            if hits.load(Ordering::Acquire) >= 2 {
                observed = true;
                break;
            }
            if done.load(Ordering::Acquire) {
                break;
            }
            std::thread::yield_now();
        }
        assert!(observed, "leaf_append did not enter drain_hot");
        test_set_stripe(hot3, p1, true);
        drop(guard);
    });
    res.expect("concurrent join during drain_hot should fall back to child creation");
    assert_ne!(mp0.get(bl3[4].seq_hash).expect("child").run, r3);
    assert_eq!(scores(&idx3, &ch3), vec![(p0, 6), (p1, 4)]);
}
