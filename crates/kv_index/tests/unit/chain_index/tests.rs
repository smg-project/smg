use super::{arena::*, slab::*, *};
use crate::reference::{request_prefix_hashes, ReferenceIndexer};

mod shared_content_tests;
mod walk_lazy_partial_tests;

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

impl RunSlab {
    pub(super) fn set_next_for_test(&self, next: u32) {
        self.next.store(next, Ordering::Relaxed);
    }

    pub(super) fn pop_any_free(&self) -> Option<u32> {
        self.free.pop()
    }

    pub(super) fn free_count(&self) -> usize {
        self.free.len()
    }
}

impl WordArena {
    pub(super) fn drain_tables_for_test(&self) {
        for list in &*self.free_tables {
            while list.pop().is_some() {}
        }
    }

    pub(super) fn drain_free_for_test(&self) {
        for list in self
            .free_arrays
            .iter()
            .chain(&self.free_tables)
            .chain(&self.free_partials)
        {
            while list.pop().is_some() {}
        }
    }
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
        stats.runs_allocated <= 1 + 2,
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
    assert_ne!(first.child_key_mul, second.child_key_mul);
    assert_eq!(first.child_key_mul & 1, 1);
    assert_eq!(second.child_key_mul & 1, 1);
    assert_ne!(first.child_key(2, 7), first.child_key(6, 7));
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
    assert!(!is_inline_partial(partial_table));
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
            let _ = arena.partial_max(table);
            if !is_inline_partial(table) {
                let _ = arena.partial_find(table, 3);
                let (_, used) = arena.partials_shape(table);
                let _ = arena.words(table + 2, used).len();
            }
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
            held: 0,
            conflicts: 0,
        },
        Placed {
            run: suffix.run,
            offset: 0,
            start: 2,
            count: 6,
            held: 0,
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
    index.write_placements(a, &blocks, &pending, &mut ma, false);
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
    let p = index.intern_worker("p").expect("id");
    let (mut mv, mut mw, mut mp) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let chain: Vec<ContentHash> = (0..4).map(|i| content(33, i)).collect();
    let blocks = blocks_of(&chain);
    index.apply_stored(v, &blocks, None, &mut mv).expect("v");
    index.apply_stored(w, &blocks, None, &mut mw).expect("w");
    // Occupy the inline slot so an unmerged partial step would promote to a table and bump version.
    index
        .apply_stored(p, &blocks[..2], None, &mut mp)
        .expect("p");
    let run_id = mv.get(blocks[0].seq_hash).expect("mapped").run;
    let run = index.slab.run(run_id);
    assert!(is_inline_partial(run.partials.load(Ordering::Relaxed)));
    let before = index.stats();
    let before_version = run.version.load(Ordering::Relaxed);
    assert_eq!(before.arena_free_bytes, 0);
    let hashes: Vec<SequenceHash> = blocks.iter().map(|block| block.seq_hash).collect();
    index.apply_removed(w, &hashes, &mut mw);
    let after = index.stats();
    assert_eq!(after.arena_bytes, before.arena_bytes);
    assert_eq!(after.arena_free_bytes, 0);
    assert_eq!(after.splits_by_hole, 0);
    assert_eq!(run.version.load(Ordering::Relaxed), before_version);
    assert!(is_inline_partial(run.partials.load(Ordering::Relaxed)));
    assert_eq!(index.worker_block_count(w), 0);
    assert_eq!(scores(&index, &chain), vec![(v, 4), (p, 2)]);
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
    // Alone it stands in the run's header, beside another one in a table.
    follow_a_prefix_holder_past_the_cut(1);
    follow_a_prefix_holder_past_the_cut(2);
}

fn follow_a_prefix_holder_past_the_cut(holders: usize) {
    let index = ChainIndex::with_max_workers(8);
    let first = index.intern_worker("first").expect("id");
    let leaver = index.intern_worker("leaver").expect("id");
    let other = index.intern_worker("other").expect("id");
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
    let mut told = vec![(first, 4), (leaver, 10)];
    if holders == 2 {
        index
            .apply_stored(other, &blocks[..2], None, &mut ChainBlockMap::default())
            .expect("other");
        told.push((other, 2));
    }
    assert_eq!(scores(&index, &left), told);
    let cut = first_map.get(blocks[0].seq_hash).expect("mapped").run;
    let cut = index.slab.run(cut);
    let inline = is_inline_partial(cut.partials.load(Ordering::Relaxed));
    assert_eq!(inline, holders == 1);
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
        assert!(std::ptr::eq(run, slab.run(id)));
        assert!(std::ptr::eq(writer, slab.writer(id)));
        assert!(std::ptr::eq(run, run_cov));
        assert!(std::ptr::eq(writer, writer_cov));
        assert!(std::ptr::eq(run, run_only_cov));
        let arrays_addr =
            std::ptr::from_ref(&*slab.chunk((id as usize) >> RUN_CHUNK_BITS).arrays) as usize;
        assert_eq!(arrays_addr % 64, 0);
        let run_addr = std::ptr::from_ref(run) as usize;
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
        assert_eq!(v1, v2);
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
            + size_of_val(&*index.roots)
            + size_of_val(&*index.root_nonempty)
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
    const NEWEST: u64 = (RUN_CHUNK - 1 + 7) as u64;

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
fn leading_coverage_words_are_read_at_once_as_one_by_one() {
    let slots = [0, 1, RUN_CHUNK as u32 - 1];
    for (laid, held) in [
        (1, 1),
        (1, MAX_WORDS),
        (3, 3),
        (3, MAX_WORDS),
        (MAX_WORDS, MAX_WORDS),
    ] {
        let slab = RunSlab::new(MAX_WORDS);
        slab.live_words.store(laid, Ordering::Release);
        for slot in slots {
            for index in 0..held as u32 {
                set(slab.coverage(slot), index * 64 + slot % 7 + index);
            }
        }
        assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(held.max(laid)));
        for (slot, len) in slots
            .into_iter()
            .flat_map(|slot| (0..=MAX_WORDS).map(move |len| (slot, len)))
        {
            let coverage = slab.coverage(slot);
            let mut expected = [!0u64; MAX_WORDS];
            let mut read = expected;
            for (index, word) in expected[..len].iter_mut().enumerate() {
                *word = coverage.word(index);
                assert_eq!(*word != 0, index < held);
            }
            coverage.read_into(&mut read[..len]);
            assert_eq!(read, expected, "{laid} of {held} words, {len} read");

            let before: [u64; MAX_WORDS] = std::array::from_fn(|index| 1 << (63 - index));
            let mut both = before;
            coverage.or_into(&mut both[..len]);
            let expected: [u64; MAX_WORDS] = std::array::from_fn(|index| {
                before[index] | if index < len { expected[index] } else { 0 }
            });
            assert_eq!(both, expected, "{laid} of {held} words, {len} added");
            coverage.or_into(&mut both[..len]);
            assert_eq!(both, expected, "{laid} of {held} words, {len} added again");
        }
        assert_eq!(slab.chunk_bytes(), slab_chunk_bytes(held.max(laid)));
    }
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
    let c = index.intern_worker("c").expect("id");
    let mut maps = [
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    ];
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut maps[0])
        .expect("store");
    index
        .apply_stored(b, &blocks[..4], None, &mut maps[1])
        .expect("first prefix fits inline");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    assert!(matches!(
        index.apply_stored(c, &blocks[..3], None, &mut maps[2]),
        Err(ApplyError::ArenaCapReached { placed: 0 })
    ));
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 1);
    assert_eq!(index.worker_block_count(c), 0);
    assert_eq!(index.worker_block_count(b), 4);
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 4)]);
}

#[test]
fn a_tail_eviction_with_no_room_for_its_entry_forgets_the_worker() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("store a");
    index
        .apply_stored(b, &blocks, None, &mut map_b)
        .expect("store b");
    let tail_a: Vec<SequenceHash> = blocks[5..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(a, &tail_a, &mut map_a);
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    let tail_b: Vec<SequenceHash> = blocks[6..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(b, &tail_b, &mut map_b);
    assert_eq!(index.worker_block_count(b), 0);
    assert!(map_b.is_empty());
    assert_eq!(index.worker_block_count(a), 5);
    assert_eq!(scores(&index, &chain), vec![(a, 5)]);
}

#[test]
fn a_lone_prefix_store_succeeds_without_arena_words_at_the_end_of_the_arena() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("store a");
    let run_id = map_a.get(blocks[0].seq_hash).expect("mapped").run;
    let version_before = index.slab.run(run_id).version.load(Ordering::Relaxed);
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    index
        .apply_stored(b, &blocks[..4], None, &mut map_b)
        .expect("first prefix needs no arena words");
    let run = index.slab.run(run_id);
    assert!(is_inline_partial(run.partials.load(Ordering::Relaxed)));
    assert_eq!(
        run.version.load(Ordering::Relaxed) - version_before,
        2,
        "one seqlock step publishes the inline partial"
    );
    assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 0);
    assert_eq!(index.worker_block_count(b), 4);
    let stats = index.stats();
    assert_eq!(stats.partial_entries, 1);
    assert_eq!(stats.max_partials, 1);
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 4)]);
}

#[test]
fn a_first_tail_eviction_keeps_the_prefix_at_the_end_of_the_arena() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    let run_id = map.get(blocks[0].seq_hash).expect("mapped").run;
    let version_before = index.slab.run(run_id).version.load(Ordering::Relaxed);
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    let tail: Vec<SequenceHash> = blocks[5..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &tail, &mut map);
    let run = index.slab.run(run_id);
    assert!(is_inline_partial(run.partials.load(Ordering::Relaxed)));
    assert_eq!(
        run.version.load(Ordering::Relaxed) - version_before,
        2,
        "tail eviction stays inside one nested seqlock step"
    );
    assert_eq!(index.worker_block_count(w), 5);
    assert_eq!(index.entry_count(), 5);
    assert_eq!(scores(&index, &chain), vec![(w, 5)]);
    assert_eq!(index.stats().partial_entries, 1);

    let rest: Vec<SequenceHash> = blocks[..5].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &rest, &mut map);
    assert!(index.is_empty());
    assert_eq!(index.stats().runs_live, 0);
    assert!(index.arena.free_partials.iter().all(|q| q.is_empty()));
}

#[test]
fn a_second_tail_eviction_promotes_the_inline_partial_inside_one_version_step() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("store a");
    index
        .apply_stored(b, &blocks, None, &mut map_b)
        .expect("store b");
    let run_id = map_a.get(blocks[0].seq_hash).expect("mapped").run;
    let tail_a: Vec<SequenceHash> = blocks[5..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(a, &tail_a, &mut map_a);
    let run = index.slab.run(run_id);
    assert!(is_inline_partial(run.partials.load(Ordering::Relaxed)));
    let version_before = run.version.load(Ordering::Relaxed);
    let tail_b: Vec<SequenceHash> = blocks[6..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(b, &tail_b, &mut map_b);
    let partials = run.partials.load(Ordering::Relaxed);
    assert_ne!(partials, NONE);
    assert!(!is_inline_partial(partials));
    assert_eq!(
        run.version.load(Ordering::Relaxed) - version_before,
        2,
        "full-to-partial promotion stays inside the enclosing version step"
    );
    assert_eq!(index.stats().partial_entries, 2);
    assert_eq!(scores(&index, &chain), vec![(a, 5), (b, 6)]);

    // Shrinking an existing table entry updates in place without splitting or bumping version.
    let version_table = run.version.load(Ordering::Relaxed);
    let more_b: Vec<SequenceHash> = blocks[4..6].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(b, &more_b, &mut map_b);
    assert_eq!(run.partials.load(Ordering::Relaxed), partials);
    assert_eq!(run.version.load(Ordering::Relaxed), version_table);
    assert_eq!(index.stats().runs_live, 1);
    assert_eq!(index.stats().splits_by_hole, 0);
    assert_eq!(index.entry_count(), 5);
    assert_eq!(scores(&index, &chain), vec![(a, 5), (b, 4)]);
}

#[test]
fn inline_partial_lifecycle_encoding_split_and_walk_invariants() {
    for &(worker, cutoff) in &[
        (0u32, 1u32),
        (1, 7),
        (63, 4096),
        (1023, 1),
        (1023, 815_558),
        (517, WORD_CHUNK as u32 - 3),
    ] {
        let raw = encode_inline_partial(worker, cutoff);
        assert!(is_inline_partial(raw));
        assert_ne!(raw, NONE);
        assert_eq!(decode_inline_partial(raw), (worker, cutoff));
    }
    assert!(!is_inline_partial(NONE));

    let index = ChainIndex::with_max_workers(1024);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let c = index.intern_worker("c").expect("id");
    let (mut map_a, mut map_b, mut map_c) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let chain: Vec<ContentHash> = (0..12).map(|p| content(91, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("store a");
    let run_id = map_a.get(blocks[0].seq_hash).expect("mapped").run;
    let used_before = index.arena.used();
    let free_before = index.arena.free_words();

    index
        .apply_stored(b, &blocks[..3], None, &mut map_b)
        .expect("lone prefix");
    assert_eq!(index.arena.used(), used_before);
    assert_eq!(index.arena.free_words(), free_before);
    assert_eq!(index.arena.partial_cutoff(NONE, b), None);
    let (run, writer, coverage) = index.slab.run_writer_and_coverage(run_id);
    let (window, _) = run.snapshot_full(writer);
    assert_eq!(index.held_in(coverage, &window, a), 12);
    assert_eq!(index.held_in(coverage, &window, b), 3);
    assert_eq!(index.held_in(coverage, &window, c), 0);
    let raw = run.partials.load(Ordering::Relaxed);
    assert_eq!(index.arena.partial_cutoff(raw, b), Some(3));
    assert_eq!(index.arena.partial_cutoff(raw, c), None);
    assert_eq!(index.arena.partial_max(raw), 3);
    assert_eq!(index.arena.partial_live(raw), 1);
    assert_eq!(index.arena.partial_entries(raw), vec![(b, 3)]);
    assert_eq!(index.find_matches(&chain, true).scores.len(), 2);

    let v0 = index.slab.run(run_id).version.load(Ordering::Relaxed);
    index
        .apply_stored(b, &blocks[..3], None, &mut map_b)
        .expect("noop restore");
    assert_eq!(index.slab.run(run_id).version.load(Ordering::Relaxed), v0);

    index
        .apply_stored(b, &blocks[3..7], Some(blocks[2].seq_hash), &mut map_b)
        .expect("grow inline prefix");
    assert_eq!(index.arena.used(), used_before);
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) - v0,
        2
    );
    assert_eq!(scores(&index, &chain), vec![(a, 12), (b, 7)]);

    let v1 = index.slab.run(run_id).version.load(Ordering::Relaxed);
    index.apply_removed(b, &[blocks[5].seq_hash, blocks[6].seq_hash], &mut map_b);
    assert_eq!(index.arena.used(), used_before);
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) - v1,
        2
    );
    assert_eq!(scores(&index, &chain), vec![(a, 12), (b, 5)]);

    let v2 = index.slab.run(run_id).version.load(Ordering::Relaxed);
    index
        .apply_stored(b, &blocks[5..], Some(blocks[4].seq_hash), &mut map_b)
        .expect("promote inline to full");
    assert_eq!(index.arena.used(), used_before);
    assert_eq!(
        index.slab.run(run_id).partials.load(Ordering::Relaxed),
        NONE
    );
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) - v2,
        2
    );

    index.apply_removed(b, &[blocks[11].seq_hash, blocks[10].seq_hash], &mut map_b);
    let words_before_second = index.arena.used();
    let v3 = index.slab.run(run_id).version.load(Ordering::Relaxed);
    index
        .apply_stored(c, &blocks[..4], None, &mut map_c)
        .expect("second prefix allocates table");
    assert_eq!(
        index.arena.used() - words_before_second,
        4,
        "second prefix allocates a 2-slot (4-word) table"
    );
    assert_eq!(
        index.slab.run(run_id).version.load(Ordering::Relaxed) - v3,
        2,
        "the promoted table is published inside one version step"
    );
    assert!(!is_inline_partial(
        index.slab.run(run_id).partials.load(Ordering::Relaxed)
    ));
    let (table_window, _) = run.snapshot_full(writer);
    assert_eq!(index.held_in(coverage, &table_window, b), 10);
    assert_eq!(index.held_in(coverage, &table_window, c), 4);
    let mut kept = Vec::new();
    let within = [u64::MAX; MAX_WORDS];
    index.deepest_into(&chain, |h| h.0, &within, 3, |_| 0, &mut kept);
    kept.sort_unstable();
    assert_eq!(kept, vec![(a, 12), (b, 10), (c, 4)]);

    let words_before_split = index.arena.used();
    index.apply_removed(a, &[blocks[5].seq_hash], &mut map_a);
    let suffix_id = index
        .resolve(map_b.get(blocks[6].seq_hash).expect("suffix"))
        .expect("resolved")
        .0
        .run;
    let suffix_raw = index.slab.run(suffix_id).partials.load(Ordering::Relaxed);
    assert!(is_inline_partial(suffix_raw));
    assert_eq!(decode_inline_partial(suffix_raw), (b, 4));
    assert!(index.arena.used() > words_before_split);
    assert_eq!(scores(&index, &chain), vec![(a, 5), (b, 10), (c, 4)]);

    let arena = &index.arena;
    assert_eq!(arena.partials_from(&[]), Some(NONE));
    let u = arena.used();
    let one = arena.partials_from(&[(b, 4)]).expect("inline");
    assert!(is_inline_partial(one));
    assert_eq!(arena.used(), u);
    let free_before_one = arena.free_words();
    arena.free_partials(one);
    assert_eq!(
        arena.free_words(),
        free_before_one,
        "an inline word owns no table to free"
    );
    let two = arena.partials_from(&[(b, 4), (c, 3)]).expect("table");
    assert!(!is_inline_partial(two));
    assert_eq!(arena.partial_live(two), 2);
    let free_before_two = arena.free_words();
    arena.free_partials(two);
    assert_eq!(arena.free_words(), free_before_two + 6);

    let big = arena.alloc_partials(MAX_PARTIAL * 2).expect("big table");
    for w in 0..(MAX_PARTIAL as u32 + 5) {
        assert!(arena.partial_put(big, w % MAX_PARTIAL as u32, 1));
    }
    let mut buf = [0u64; MAX_PARTIAL];
    assert_eq!(arena.read_partial_table(big, &mut buf), MAX_PARTIAL);
    arena.free_partials(big);
}

#[test]
fn alloc_partials_aligns_after_odd_array_bumps_and_across_chunk_bounds() {
    let arena = WordArena::new();
    let a1 = arena
        .alloc_array((1..9u32).map(u64::from), 8)
        .expect("first 9-word array");
    assert_eq!(a1, 2);
    assert_eq!(arena.used(), 10);
    let a2 = arena
        .alloc_array((101..109u32).map(u64::from), 8)
        .expect("second 9-word array");
    assert_eq!(a2, 11);
    assert_eq!(arena.used(), 19);

    let t2 = arena.alloc_partials(2).expect("aligned 2-slot table");
    assert_eq!(t2, 20);
    assert!(!is_inline_partial(t2));
    assert_eq!(arena.used(), 24);
    assert_eq!(arena.word(18).load(Ordering::Relaxed), 108);

    let t4 = arena.alloc_partials(4).expect("already-even 4-slot table");
    assert_eq!(t4, 24);
    assert!(!is_inline_partial(t4));
    assert_eq!(arena.used(), 30);

    arena.next.store((WORD_CHUNK - 5) as u64, Ordering::Relaxed);
    assert_eq!(arena.bump_even(4), Some((WORD_CHUNK - 4) as u32));
    assert_eq!(arena.used(), WORD_CHUNK as u64);

    arena.next.store((WORD_CHUNK - 3) as u64, Ordering::Relaxed);
    assert_eq!(arena.bump_even(4), Some(WORD_CHUNK as u32));
    assert_eq!(arena.used(), (WORD_CHUNK + 4) as u64);

    arena.next.store((WORD_CHUNK - 1) as u64, Ordering::Relaxed);
    assert_eq!(arena.bump_even(4), Some(WORD_CHUNK as u32));
    assert_eq!(arena.used(), (WORD_CHUNK + 4) as u64);

    let end = WORD_DIR * WORD_CHUNK;
    arena.next.store((end - 3) as u64, Ordering::Relaxed);
    assert_eq!(arena.bump_even(4), None);
    assert_eq!(arena.used(), (end - 3) as u64);

    arena.next.store((end - 1) as u64, Ordering::Relaxed);
    assert_eq!(arena.bump_even(4), None);
    assert_eq!(arena.used(), (end - 1) as u64);

    arena.next.store((end - 5) as u64, Ordering::Relaxed);
    assert_eq!(arena.bump_even(4), Some((end - 4) as u32));
    assert_eq!(arena.used(), end as u64);

    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let c = index.intern_worker("c").expect("id");
    let (mut map_a, mut map_b, mut map_c) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let chain1: Vec<ContentHash> = (0..6).map(|p| content(201, p)).collect();
    let chain2: Vec<ContentHash> = (0..6).map(|p| content(202, p)).collect();
    let blocks1 = blocks_of(&chain1);
    let blocks2 = blocks_of(&chain2);
    index
        .apply_stored(a, &blocks1, None, &mut map_a)
        .expect("store chain1");
    index
        .apply_stored(a, &blocks2, None, &mut map_a)
        .expect("store chain2");
    assert_eq!(index.arena.used() & 1, 1);

    index
        .apply_stored(b, &blocks2[..3], None, &mut map_b)
        .expect("inline partial");
    let odd_before = index.arena.used();
    index
        .apply_stored(c, &blocks2[..4], None, &mut map_c)
        .expect("table partial after odd bump");
    let run_id = map_a.get(blocks2[0].seq_hash).expect("mapped").run;
    let table = index.slab.run(run_id).partials.load(Ordering::Relaxed);
    assert_eq!(table as u64, odd_before + 1);
    assert!(!is_inline_partial(table));
    assert_eq!(scores(&index, &chain2), vec![(a, 6), (b, 3), (c, 4)]);
    assert_eq!(scores(&index, &chain1), vec![(a, 6)]);

    index.apply_cleared(b, &mut map_b);
    index.apply_cleared(c, &mut map_c);
    assert_eq!(
        index.slab.run(run_id).partials.load(Ordering::Relaxed),
        NONE
    );
    assert_eq!(index.stats().partial_entries, 0);
}

#[test]
fn inline_cutoff_update_wraps_low_seqlock_without_bumping_generation() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("id");
    let b = index.intern_worker("b").expect("id");
    let c = index.intern_worker("c").expect("id");
    let (mut map_a, mut map_b, mut map_c) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let chain: Vec<ContentHash> = (0..8).map(|p| content(303, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("warm run id");
    index.apply_cleared(a, &mut map_a);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("reincarnate run");
    index
        .apply_stored(b, &blocks[..3], None, &mut map_b)
        .expect("inline prefix");

    let run_id = map_a.get(blocks[0].seq_hash).expect("mapped").run;
    let run = index.slab.run(run_id);
    let generation = run.generation();
    assert_eq!(generation, 1);

    run.version.store(
        (u64::from(generation) << 32) | 0xffff_fffe,
        Ordering::Relaxed,
    );
    index
        .apply_stored(b, &blocks[3..6], Some(blocks[2].seq_hash), &mut map_b)
        .expect("grow inline cutoff across low wrap");
    assert_eq!(run.generation(), generation);
    assert_eq!(
        run.version.load(Ordering::Relaxed),
        u64::from(generation) << 32
    );
    assert_eq!(
        decode_inline_partial(run.partials.load(Ordering::Relaxed)),
        (b, 6)
    );
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 6)]);

    index
        .apply_stored(c, &blocks, None, &mut map_c)
        .expect("root store reaches wrapped run");
    assert_eq!(map_c.get(blocks[0].seq_hash).expect("mapped").run, run_id);
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 6), (c, 8)]);

    run.version.store(
        (u64::from(generation) << 32) | 0xffff_fffe,
        Ordering::Relaxed,
    );
    index.apply_removed(b, &[blocks[4].seq_hash, blocks[5].seq_hash], &mut map_b);
    assert_eq!(run.generation(), generation);
    assert_eq!(
        run.version.load(Ordering::Relaxed),
        u64::from(generation) << 32
    );
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 4), (c, 8)]);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a version step opened inside another")]
fn nested_begin_update_panics_in_debug() {
    let run = Run::blank();
    run.begin_update();
    run.begin_update();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "`None` drops an inline word only")]
fn drop_partial_none_rejects_table_in_debug() {
    let index = ChainIndex::with_max_workers(8);
    let table = index.arena.alloc_partials(MIN_TABLE_SLOTS).expect("table");
    let run = Run::blank();
    run.partials.store(table, Ordering::Relaxed);
    index.drop_partial(&run, table, None);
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
    for list in &*index.arena.free_tables {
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
fn a_mid_run_store_declined_before_or_after_its_split_credits_nothing() {
    for (left, splits) in [(0, 0), (1, 1)] {
        let index = ChainIndex::with_max_workers(8);
        let (a, b) = (index.intern_worker("a"), index.intern_worker("b"));
        let (a, b) = (a.expect("id"), b.expect("id"));
        let (mut map_a, mut map_b) = (ChainBlockMap::default(), ChainBlockMap::default());
        let chain: Vec<ContentHash> = (0..8).map(|p| content(1, p)).collect();
        let blocks = blocks_of(&chain);
        for (worker, map) in [(a, &mut map_a), (b, &mut map_b)] {
            index
                .apply_stored(worker, &blocks, None, map)
                .expect("store");
        }
        let twins = twins_of(&blocks[4..6]);
        index
            .apply_stored(b, &twins, Some(blocks[3].seq_hash), &mut map_b)
            .expect("second names");
        let tail: Vec<SequenceHash> = blocks[4..].iter().map(|block| block.seq_hash).collect();
        index.apply_removed(b, &tail, &mut map_b);

        let end = RUN_DIR * RUN_CHUNK;
        index
            .slab
            .next
            .store((end - left) as u32, Ordering::Relaxed);
        let other = [StoredBlock {
            seq_hash: blocks[6].seq_hash,
            content_hash: content(2, 0),
        }];
        assert!(matches!(
            index.apply_stored(b, &other, Some(twins[1].seq_hash), &mut map_b),
            Err(ApplyError::ArenaCapReached { placed: 0 })
        ));
        let split = index.splits_mid_run.load(Ordering::Relaxed);
        assert_eq!(split, splits, "{left} ids left");
        assert_eq!(index.cap_refusals.load(Ordering::Relaxed), 1);
        assert_eq!(index.landing_mismatches.load(Ordering::Relaxed), 0);
        assert_eq!(index.slab.allocated(), end, "the suffix alone took an id");
        assert_eq!(index.worker_block_count(b), 4);
        assert_eq!(map_b.get(other[0].seq_hash), None);
        assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 4)]);
    }
}

fn colliding_head(index: &ChainIndex, at: usize, other_at: usize, other_head: u64) -> ContentHash {
    let s = |o: usize| {
        (o as u64 + 1)
            .wrapping_mul(index.child_key_mul)
            .rotate_left(23)
    };
    let head = other_head ^ s(other_at) ^ s(at);
    assert_eq!(
        index.child_key(at, head),
        index.child_key(other_at, other_head)
    );
    ContentHash(head)
}

#[test]
fn colliding_root_heads_both_store_and_score() {
    let index = ChainIndex::with_max_workers(256);
    let (w0, w1, w2, w3) = (
        index.intern_worker("w0").expect("w0"),
        index.intern_worker("w1").expect("w1"),
        index.intern_worker("w2").expect("w2"),
        index.intern_worker("w3").expect("w3"),
    );
    let (mut m0, mut m1, mut m2, mut m3) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let salt0 = index.child_key_mul.rotate_left(23);
    let h_zero = ContentHash(index.child_key_xor ^ salt0);
    let h_one = ContentHash(0x50bf_0966_8364_6df0 ^ index.child_key_xor ^ salt0);
    assert_ne!(h_zero, h_one);
    assert_eq!(index.child_key(0, h_zero.0), 1);
    assert_eq!(index.child_key(0, h_one.0), 1);

    let chain_zero = vec![h_zero, content(90, 1), content(90, 2)];
    let chain_one = vec![h_one, content(91, 1), content(91, 2), content(91, 3)];
    let blocks_zero = blocks_of(&chain_zero);
    let blocks_one = blocks_of(&chain_one);

    index
        .apply_stored(w0, &blocks_zero, None, &mut m0)
        .expect("w0 root single_key");
    let c0 = index.head_entry(h_zero.0).expect("c0 single_key");
    // Exercise `walk_colliding_root` on the `w.children == NONE` (`single_key`) root branch.
    index
        .slab
        .live_words
        .store(COLLISION_BIT | 1, Ordering::Release);
    let mut single_hit = Vec::new();
    index.score_from(
        (c0.0, c0.1.wrapping_add(1)),
        &chain_zero,
        |c| c.0,
        false,
        |w, s| single_hit.push((w, s)),
    );
    assert_eq!(single_hit, vec![(w0, 3)]);
    let mut single_miss = Vec::new();
    assert_eq!(
        index.score_from(
            (c0.0, c0.1.wrapping_add(1)),
            &chain_one,
            |c| c.0,
            false,
            |w, s| single_miss.push((w, s)),
        ),
        0
    );
    assert!(single_miss.is_empty());
    index.slab.live_words.store(1, Ordering::Release);
    // Non-colliding stale entry at position == 0 must not fall back to walk_colliding_root
    // (on both narrow `live_words == 1` and wide `live_words == 3` paths).
    for width in [1usize, 3] {
        index.slab.live_words.store(width, Ordering::Release);
        let mut non_colliding = Vec::new();
        assert_eq!(
            index.score_from(
                (c0.0, c0.1.wrapping_add(1)),
                &chain_zero,
                |c| c.0,
                false,
                |w, s| non_colliding.push((w, s)),
            ),
            0
        );
        assert!(non_colliding.is_empty());
    }
    index.slab.live_words.store(1, Ordering::Release);

    index
        .apply_stored(w1, &blocks_one, None, &mut m1)
        .expect("w1 colliding root promotes single_key");
    assert_eq!(scores(&index, &chain_zero), vec![(w0, 3)]);
    assert_eq!(scores(&index, &chain_one), vec![(w1, 4)]);

    index
        .apply_stored(w2, &blocks_one, None, &mut m2)
        .expect("w2 joins colliding root child");
    assert_eq!(scores(&index, &chain_one), vec![(w1, 4), (w2, 4)]);

    // Evict and reincarnate C1 while C2 stays live: score_from holding stale C1 must still find C2.
    let names_zero: Vec<_> = blocks_zero.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &names_zero, &mut m0);
    let reincarnated = blocks_of(&[content(92, 0), content(92, 1)]);
    index
        .apply_stored(w3, &reincarnated, None, &mut m3)
        .expect("w3 reuses c0 slab slot");
    assert_ne!(index.slab.run(c0.0).generation(), c0.1);
    let mut recovered = Vec::new();
    let walked = index.score_from(
        c0,
        &chain_one,
        |c| c.0,
        false,
        |w, s| {
            recovered.push((w, s));
        },
    );
    recovered.sort_unstable();
    assert_eq!(recovered, vec![(w1, 4), (w2, 4)]);
    assert_eq!(walked, 1);

    assert_eq!(scores(&index, &chain_zero), vec![]);
    assert_eq!(scores(&index, &chain_one), vec![(w1, 4), (w2, 4)]);

    // A stale child entry in a parent's child table under COLLISION_BIT must be filtered out and
    // emit the parent's matched prefix rather than descending or retrying root resolution.
    let parent_chain = vec![content(93, 0), content(93, 1), content(93, 2)];
    let child_chain = vec![content(93, 0), content(93, 1), content(94, 0)];
    let parent_blocks = blocks_of(&parent_chain);
    let child_blocks = blocks_of(&child_chain);
    index
        .apply_stored(w0, &parent_blocks, None, &mut m0)
        .expect("parent");
    index
        .apply_stored(w0, &child_blocks, None, &mut m0)
        .expect("child");
    let (p_id, p_gen) = index.head_entry(parent_chain[0].0).expect("p");
    let stale_child_tbl = index.arena.alloc_table(MIN_TABLE_SLOTS).expect("tbl");
    let p_run = index.slab.run(p_id);
    let real_child = index
        .arena
        .table_find(
            p_run.children.load(Ordering::Acquire),
            index.child_key(2, content(94, 0).0),
        )
        .expect("real child");
    index.arena.table_put(
        stale_child_tbl,
        index.child_key(2, content(94, 0).0),
        real_child.0,
        real_child.1.wrapping_add(1),
    );
    p_run.begin_update();
    p_run.children.store(stale_child_tbl, Ordering::Relaxed);
    p_run.end_update();
    let mut prefix_only = Vec::new();
    index.score_from(
        (p_id, p_gen),
        &child_chain,
        |c| c.0,
        false,
        |w, s| {
            prefix_only.push((w, s));
        },
    );
    assert_eq!(prefix_only, vec![(w0, 2)]);
}

#[test]
fn colliding_moved_children_across_a_split_both_score() {
    // Splitting at offset 2 moves offsets 4 and 8 to suffix offsets 2 and 6 where their keys match.
    let index = ChainIndex::with_max_workers(128);
    let (w0, w1) = (
        index.intern_worker("w0").expect("w0"),
        index.intern_worker("w1").expect("w1"),
    );
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let base: Vec<ContentHash> = (0..10).map(|p| content(95, p)).collect();
    let mut b4 = base[..4].to_vec();
    b4.push(colliding_head(&index, 2, 6, 7));
    let mut b8 = base[..8].to_vec();
    b8.push(ContentHash(7));
    let base_blocks = blocks_of(&base);
    let b8_blocks = blocks_of(&b8);
    index
        .apply_stored(w0, &base_blocks, None, &mut m0)
        .expect("base");
    index
        .apply_stored(w0, &blocks_of(&b4), None, &mut m0)
        .expect("branch at 4");
    index
        .apply_stored(w1, &b8_blocks, None, &mut m1)
        .expect("branch at 8");
    // Before the split their keys differ; no collision yet.
    assert_eq!(
        index.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
        0
    );
    // Removing block 1 from both workers splits `base` at 2, moving both children to the suffix.
    index.apply_removed(w0, &[base_blocks[1].seq_hash], &mut m0);
    index.apply_removed(w1, &[base_blocks[1].seq_hash], &mut m1);
    assert_ne!(
        index.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
        0
    );
    // Interning past 64 workers must preserve COLLISION_BIT while advancing live_words to 2.
    for i in 2..=64 {
        assert_eq!(index.intern_worker(&format!("w{i}")), Ok(i));
    }
    assert_eq!(
        index.slab.live_words.load(Ordering::Acquire),
        COLLISION_BIT | 2
    );
    assert_eq!(index.coverage_words(), 2);
    // Restore block 1 on both workers so lookups reach the split suffix and both moved children.
    index
        .apply_stored(w0, &base_blocks[..2], None, &mut m0)
        .expect("restore w0");
    index
        .apply_stored(w1, &base_blocks[..2], None, &mut m1)
        .expect("restore w1");
    assert_eq!(scores(&index, &b4), vec![(w0, 5), (w1, 4)]);
    assert_eq!(scores(&index, &b8), vec![(w0, 8), (w1, 9)]);

    // Removing b8's moved child leaves b4's colliding child on the suffix at position 2; querying
    // b8 hits the non-root collision-miss path at position=2, matched=6 (score 2 + 6 = 8).
    index.apply_removed(w1, &[b8_blocks[8].seq_hash], &mut m1);
    assert_eq!(scores(&index, &b8), vec![(w0, 8), (w1, 8)]);
}

#[test]
fn a_restarted_mid_run_split_preserves_its_deferred_same_engine_mismatch() {
    // Drive a real `Walk::Restart` through `apply_stored`: `b` splits `base` at offset 6 with a
    // `same_engine` mismatch and descends into `c`'s pre-existing diverging child; `BeforeConfirm`
    // evicts that child on `c`'s thread so `apply_stored` restarts against the already-split prefix.
    let index = ChainIndex::with_max_workers(8);
    let (a, b, c) = (
        index.intern_worker("a").expect("a"),
        index.intern_worker("b").expect("b"),
        index.intern_worker("c").expect("c"),
    );
    let (mut map_a, mut map_b, mut map_c) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let chain: Vec<ContentHash> = (0..8).map(|p| content(97, p)).collect();
    let blocks = blocks_of(&chain);
    let mut branch_contents = chain[..6].to_vec();
    branch_contents.push(content(98, 0));
    let branch_blocks = blocks_of(&branch_contents);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("a base");
    index
        .apply_stored(b, &blocks, None, &mut map_b)
        .expect("b base");
    let twins = twins_of(&blocks[4..6]);
    index
        .apply_stored(b, &twins, Some(blocks[3].seq_hash), &mut map_b)
        .expect("b twins");
    let tail: Vec<_> = blocks[4..].iter().map(|blk| blk.seq_hash).collect();
    index.apply_removed(b, &tail, &mut map_b);
    index
        .apply_stored(c, &branch_blocks, None, &mut map_c)
        .expect("c pre-stores diverging child");

    let other = [StoredBlock {
        seq_hash: blocks[6].seq_hash,
        content_hash: content(98, 0),
    }];
    use std::sync::mpsc;
    let (pause_tx, pause_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let confirm_hits = Arc::new(AtomicUsize::new(0));
    let hits_hook = Arc::clone(&confirm_hits);
    struct ClearHook;
    impl Drop for ClearHook {
        fn drop(&mut self) {
            WALK_HOOK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    std::thread::scope(|scope| {
        let (idx, mc_ref, evict_hash) = (&index, &mut map_c, branch_blocks[6].seq_hash);
        let helper = scope.spawn(move || {
            let notify = done_tx;
            if pause_rx.recv().is_ok() {
                idx.apply_removed(c, &[evict_hash], mc_ref);
                let _ = notify.send(());
            }
        });
        WALK_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move |point| {
                // Hit 0 is on `c`'s child right after `store_in_run` splits `base` and `store_at`
                // descends (`base` had `held < offset`, so `found` was `None` and skipped `BeforeConfirm`).
                if point == WalkPoint::BeforeConfirm
                    && hits_hook.fetch_add(1, Ordering::Relaxed) == 0
                {
                    let _ = pause_tx.send(());
                    let _ = done_rx.recv();
                }
            }));
        });
        let _hook = ClearHook;
        index
            .apply_stored(b, &other, Some(twins[1].seq_hash), &mut map_b)
            .expect("b restarts and lands");
        drop(_hook);
        helper.join().expect("helper");
    });
    assert!(
        index.arena.walk_restarts.load(Ordering::Relaxed) >= 1,
        "expected a real Walk::Restart through apply_stored"
    );
    assert_eq!(index.landing_mismatches.load(Ordering::Relaxed), 1);
    index
        .apply_stored(b, &blocks[4..6], Some(blocks[3].seq_hash), &mut map_b)
        .expect("b restores gap");
    assert_eq!(
        scores(&index, &branch_contents),
        vec![(a, 6), (b, 7), (c, 6)]
    );

    // Also pin that an `AtCap` after `InRun::Continue` (`rest.len() == remaining.len()`) does not
    // prematurely accept the deferred mismatch bit.
    let mut cap_idx = ChainIndex::with_max_workers(8);
    let (ca, cb) = (
        cap_idx.intern_worker("ca").expect("ca"),
        cap_idx.intern_worker("cb").expect("cb"),
    );
    let (mut mca, mut mcb) = (ChainBlockMap::default(), ChainBlockMap::default());
    cap_idx
        .apply_stored(ca, &blocks, None, &mut mca)
        .expect("ca base");
    cap_idx
        .apply_stored(cb, &blocks, None, &mut mcb)
        .expect("cb base");
    cap_idx
        .apply_stored(cb, &twins, Some(blocks[3].seq_hash), &mut mcb)
        .expect("cb twins");
    cap_idx.apply_removed(cb, &tail, &mut mcb);
    let (run_id, _) = cap_idx.head_entry(chain[0].0).expect("head");
    let mut meta = cap_idx.slab.writer(run_id).meta.lock();
    assert!(cap_idx.split_locked(run_id, &mut meta, 6).is_ok());
    drop(meta);
    let tbl = cap_idx.slab.run(run_id).children.load(Ordering::Acquire);
    for k in 1u64..=3 {
        cap_idx.arena.table_put(tbl, 0x1111_0000 + k, 0, 99);
    }
    cap_idx.arena.cap_words = 14;
    let origin = mcb
        .find(twins[1].seq_hash)
        .map(|(at, twin)| (twins[1].seq_hash, at, twin));
    let mut pending = PendingRuns::Empty;
    let outcome = cap_idx.store_walk(
        cb,
        &other,
        origin,
        &mut mcb,
        &mut pending,
        (Mismatches(1), false),
    );
    assert!(matches!(outcome, Walk::AtCap(0)));
    assert_eq!(cap_idx.landing_mismatches.load(Ordering::Relaxed), 0);
}

#[test]
fn a_deferred_mismatch_accepts_when_in_run_places_before_diverging() {
    let index = ChainIndex::with_max_workers(8);
    let (a, b) = (
        index.intern_worker("a").expect("a"),
        index.intern_worker("b").expect("b"),
    );
    let (mut map_a, mut map_b) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..6).map(|p| content(99, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(a, &blocks, None, &mut map_a)
        .expect("a base");
    index
        .apply_stored(b, &blocks[..1], None, &mut map_b)
        .expect("b head");
    // Cap the slab so the diverging child at offset 3 fails AtCap after placing blocks 1..3.
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let mut rest = blocks[1..4].to_vec();
    rest[2].content_hash = content(100, 0);
    let origin = map_b
        .find(blocks[0].seq_hash)
        .map(|(at, twin)| (blocks[0].seq_hash, at, twin));
    let mut pending = PendingRuns::Empty;
    let outcome = index.store_walk(
        b,
        &rest,
        origin,
        &mut map_b,
        &mut pending,
        (Mismatches(1), false),
    );
    assert!(matches!(outcome, Walk::AtCap(2)));
    assert_eq!(index.landing_mismatches.load(Ordering::Relaxed), 1);
}

#[test]
fn child_match_and_resolve_in_window_handle_stale_kill_and_split() {
    let index = ChainIndex::with_max_workers(8);
    let (w0, w1) = (
        index.intern_worker("w0").expect("w0"),
        index.intern_worker("w1").expect("w1"),
    );
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    // Recycle 6 slab slots so prefix, suffix, and both colliding children have generation >= 1.
    let warmup: Vec<StoredBlock> = (0..6)
        .map(|i| blocks_of(&[content(200 + i, 0)])[0])
        .collect();
    for blk in &warmup {
        index
            .apply_stored(w0, &[*blk], None, &mut m0)
            .expect("warm");
    }
    let warm_names: Vec<_> = warmup.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &warm_names, &mut m0);

    let base: Vec<ContentHash> = (0..10).map(|p| content(101, p)).collect();
    let col_h = colliding_head(&index, 2, 6, 7);
    let mut b4 = base[..4].to_vec();
    b4.push(col_h);
    let mut b8 = base[..8].to_vec();
    b8.push(ContentHash(7));
    let base_blocks = blocks_of(&base);
    index
        .apply_stored(w0, &base_blocks, None, &mut m0)
        .expect("base");
    index
        .apply_stored(w0, &blocks_of(&b4), None, &mut m0)
        .expect("b4");
    index
        .apply_stored(w1, &blocks_of(&b8), None, &mut m1)
        .expect("b8");
    // Split at 2 so suffix starts at 2 (len 8) with colliding children at local offsets 2 and 6.
    index.apply_removed(w0, &[base_blocks[1].seq_hash], &mut m0);
    index.apply_removed(w1, &[base_blocks[1].seq_hash], &mut m1);
    let (prefix_id, _) = index.head_entry(base[0].0).expect("prefix");
    let suffix_id = index
        .arena
        .table_find(
            index.slab.run(prefix_id).children.load(Ordering::Acquire),
            index.child_key(2, base[2].0),
        )
        .expect("suffix")
        .0;
    let suffix = index.slab.run(suffix_id);
    let (w, ver) = suffix.snapshot();
    let key = index.child_key(2, col_h.0);
    let c4 = index
        .resolve_in_window(suffix, ver, (w.children, key), (4, col_h.0))
        .expect("c4");
    let c8 = index
        .resolve_in_window(suffix, ver, (w.children, key), (8, 7))
        .expect("c8");
    assert_ne!(c4.0, c8.0);
    assert!(c4.1 >= 1 && c8.1 >= 1);
    assert_eq!(index.child_match(c4.0, c4.1, 4, col_h.0), Some(true));
    assert_eq!(index.child_match(c4.0, c4.1, 8, col_h.0), Some(false));
    assert_eq!(index.child_match(c4.0, c4.1, 4, 7), Some(false));
    assert_eq!(
        index.child_match(c4.0, c4.1.wrapping_add(1), 4, col_h.0),
        None
    );
    // Stale parent version must abort table_find_if without touching slab.run(u32::MAX).
    let bogus_tbl = index.arena.alloc_table(MIN_TABLE_SLOTS).expect("bogus");
    index.arena.table_put(bogus_tbl, key, u32::MAX, 0);
    assert_eq!(
        index.resolve_in_window(suffix, ver.wrapping_add(2), (bogus_tbl, key), (8, 7)),
        Some((u32::MAX, 0))
    );
    assert!(!suffix.confirm(ver.wrapping_add(2)));

    // A split at local offset 4 (< 6) advances suffix's version, failing hop_confirmed so the
    // walk retries into the new sub-suffix and preserves full score 9.
    index
        .apply_stored(w0, &base_blocks[..2], None, &mut m0)
        .expect("restore w0");
    index
        .apply_stored(w1, &base_blocks[..2], None, &mut m1)
        .expect("restore w1");
    let mut smeta = index.slab.writer(suffix_id).meta.lock();
    assert!(index.split_locked(suffix_id, &mut smeta, 4).is_ok());
    drop(smeta);
    assert!(!suffix.confirm(ver));
    assert_eq!(scores(&index, &b8), vec![(w0, 8), (w1, 9)]);

    // Deterministically kill whichever colliding child occupies the first probed slot for `key`
    // and assert `resolve_in_window` probes past that dead slot to its live sibling.
    let (w2_snap, ver2) = suffix.snapshot();
    let probe_tbl = index.arena.alloc_table(8).expect("probe_tbl");
    assert!(!index.arena.table_put(probe_tbl, key, c4.0, c4.1));
    assert!(index.arena.table_put(probe_tbl, key, c8.0, c8.1));
    let first = index.arena.table_find(probe_tbl, key).expect("first slot");
    let (first_w, first_target, sibling, sibling_target) = if first == c4 {
        (w0, (4, col_h.0), c8, (8, 7))
    } else {
        (w1, (8, 7), c4, (4, col_h.0))
    };
    let mut fmeta = index.slab.writer(first.0).meta.lock();
    index.kill(first_w, first.0, &mut fmeta);
    drop(fmeta);
    assert_eq!(
        index.child_match(first.0, first.1, first_target.0, first_target.1),
        None
    );
    assert_eq!(
        index.resolve_in_window(suffix, ver2, (probe_tbl, key), sibling_target),
        Some(sibling)
    );
    let _ = w2_snap;
}

#[test]
fn claim_child_stale_none_does_not_latch_collision_bit() {
    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("w0");
    let mut m0 = ChainBlockMap::default();
    let base = vec![content(410, 0), content(410, 1), content(410, 2)];
    let branch = vec![content(410, 0), content(410, 1), content(411, 0)];
    index
        .apply_stored(w0, &blocks_of(&base), None, &mut m0)
        .expect("base");
    index
        .apply_stored(w0, &blocks_of(&branch), None, &mut m0)
        .expect("branch");
    let (p_id, _) = index.head_entry(base[0].0).expect("parent");
    let parent = index.slab.run(p_id);
    let tbl = parent.children.load(Ordering::Acquire);
    let key = index.child_key(2, content(411, 0).0);
    let (c_id, c_gen) = index.arena.table_find(tbl, key).expect("child");
    // Kill the child without removing its table entry: `claim_child` sees `child_match == None`
    // and must NOT latch COLLISION_BIT.
    let mut cmeta = index.slab.writer(c_id).meta.lock();
    index.kill(w0, c_id, &mut cmeta);
    drop(cmeta);
    let fresh_tbl = index.arena.alloc_table(8).expect("fresh");
    assert!(!index.arena.table_put(fresh_tbl, key, c_id, c_gen));
    assert!(matches!(
        index.claim_child(fresh_tbl, parent, 2, content(411, 0).0, 99, 1),
        Claim::Inserted
    ));
    assert_eq!(
        index.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
        0,
        "stale candidate returning None must not latch COLLISION_BIT"
    );

    // `table_put` reports duplicate keys at slot 0 (`key % 8 == 0`, pinning `2 * index`), and
    // `table_from` propagates `collided` across 3 identical keys (pinning `|=` vs `^=` / `&=`).
    let table2 = index.arena.alloc_table(8).expect("table2");
    assert!(!index.arena.table_put(table2, 8, 10, 1));
    assert!(index.arena.table_put(table2, 8, 11, 2));
    let (_, three_collided) = index
        .arena
        .table_from(&[(8, 10, 1), (8, 11, 2), (8, 12, 3)])
        .expect("table_from 3 duplicates");
    assert!(three_collided);
}

#[test]
fn colliding_children_survive_table_growth_compaction_and_concurrent_split() {
    // Grow child table (4 -> 8 -> 16) and compact (>50% dead) with both colliding children live.
    let index = ChainIndex::with_max_workers(8);
    let (w0, w1) = (
        index.intern_worker("w0").expect("w0"),
        index.intern_worker("w1").expect("w1"),
    );
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let base: Vec<ContentHash> = (0..8).map(|p| content(105, p)).collect();
    let mut b2 = base[..2].to_vec();
    b2.push(colliding_head(&index, 2, 6, 7));
    let mut b6 = base[..6].to_vec();
    b6.push(ContentHash(7));
    index
        .apply_stored(w0, &blocks_of(&base), None, &mut m0)
        .expect("base");
    index
        .apply_stored(w0, &blocks_of(&b2), None, &mut m0)
        .expect("b2");
    index
        .apply_stored(w1, &blocks_of(&b6), None, &mut m1)
        .expect("b6");

    let mut siblings = Vec::new();
    for i in 0..9u64 {
        let mut s = base[..3].to_vec();
        s.push(content(120 + i, 0));
        let blks = blocks_of(&s);
        index.apply_stored(w0, &blks, None, &mut m0).expect("sib");
        siblings.push(blks[3].seq_hash);
    }
    let (run_id, _) = index.head_entry(base[0].0).expect("head");
    let grown_tbl = index.slab.run(run_id).children.load(Ordering::Acquire);
    assert!(index.arena.table_slots(grown_tbl) >= 16);
    assert_eq!(scores(&index, &b2), vec![(w0, 3), (w1, 2)]);
    assert_eq!(scores(&index, &b6), vec![(w0, 6), (w1, 7)]);

    // Removing all 9 siblings leaves >50% tombstones on the 16-slot table and compacts via table_from.
    for h in siblings {
        index.apply_removed(w0, &[h], &mut m0);
    }
    let compacted_tbl = index.slab.run(run_id).children.load(Ordering::Acquire);
    assert_eq!(index.arena.table_dead(compacted_tbl), 0);
    assert_eq!(scores(&index, &b2), vec![(w0, 3), (w1, 2)]);
    assert_eq!(scores(&index, &b6), vec![(w0, 6), (w1, 7)]);

    // Real-thread check: concurrent split at offset 4 never drops live colliding b6 score.
    use std::sync::atomic::AtomicBool;
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    for round in 0..32u64 {
        let idx = ChainIndex::with_max_workers(8);
        let (a, b) = (
            idx.intern_worker("a").expect("a"),
            idx.intern_worker("b").expect("b"),
        );
        let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
        let base_r: Vec<ContentHash> = (0..8).map(|p| content(300 + round, p)).collect();
        let mut c1 = base_r[..2].to_vec();
        c1.push(colliding_head(&idx, 2, 6, 7));
        let mut c2 = base_r[..6].to_vec();
        c2.push(ContentHash(7));
        idx.apply_stored(a, &blocks_of(&base_r), None, &mut ma)
            .expect("base");
        idx.apply_stored(a, &blocks_of(&c1), None, &mut ma)
            .expect("c1");
        idx.apply_stored(b, &blocks_of(&c2), None, &mut mb)
            .expect("c2");
        let (rid, _) = idx.head_entry(base_r[0].0).expect("rid");
        let started = AtomicBool::new(false);
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let _unblock_writer = SetOnDrop(&started);
                let mut reads = 0usize;
                while !done.load(Ordering::Acquire) || reads < 64 {
                    assert_eq!(scores(&idx, &c2), vec![(a, 6), (b, 7)]);
                    reads += 1;
                    if reads == 1 {
                        started.store(true, Ordering::Release);
                    }
                }
            });
            let _finish = SetOnDrop(&done);
            while !started.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            let mut meta = idx.slab.writer(rid).meta.lock();
            assert!(idx.split_locked(rid, &mut meta, 4).is_ok());
            drop(meta);
            drop(_finish);
            reader.join().expect("reader");
        });
    }
}

#[test]
fn child_match_rejects_odd_version_of_newer_generation_without_spinning() {
    let index = ChainIndex::with_max_workers(8);
    let (w0, w1) = (
        index.intern_worker("w0").expect("w0"),
        index.intern_worker("w1").expect("w1"),
    );
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let first = vec![content(401, 0), content(401, 1)];
    let first_blocks = blocks_of(&first);
    index
        .apply_stored(w0, &first_blocks, None, &mut m0)
        .expect("w0 first");
    let (run_id, g0) = index.head_entry(first[0].0).expect("first head");
    let names: Vec<_> = first_blocks.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &names, &mut m0);

    let second = vec![content(402, 0), content(402, 1)];
    index
        .apply_stored(w1, &blocks_of(&second), None, &mut m1)
        .expect("w1 recycles run_id");
    let run = index.slab.run(run_id);
    let g1 = run.generation();
    assert_eq!(g1, g0.wrapping_add(1));

    // Hold an odd seqlock version in the newer generation `g1`: `child_match` for stale `g0`
    // must return `None` immediately instead of spinning on `before & 1 == 1`.
    run.begin_update();
    assert_eq!(index.child_match(run_id, g0, 0, first[0].0), None);
    assert!(run.snapshot_at_gen(g0).is_none());
    run.end_update();
    assert_eq!(index.child_match(run_id, g1, 0, second[0].0), Some(true));
}

#[test]
fn lookup_starting_with_collision_bit_zero_keeps_full_score_across_split_creating_collision() {
    use std::sync::atomic::AtomicBool;
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    // 1. Hop-0 `kept` collision starting from COLLISION_BIT == 0 on both narrow (live_words == 1)
    // and wide (!EXACT, live_words == 3) paths.
    for width in [1usize, 3] {
        for round in 0..16u64 {
            let idx = ChainIndex::with_max_workers(256);
            let w0 = idx.intern_worker("w0").expect("w0");
            let mut m0 = ChainBlockMap::default();
            let mut base: Vec<ContentHash> = (0..8)
                .map(|p| content(500 + round + width as u64 * 100, p))
                .collect();
            base[6] = ContentHash(7);
            let mut branch = base[..2].to_vec();
            branch.push(colliding_head(&idx, 2, 6, 7));
            idx.apply_stored(w0, &blocks_of(&base), None, &mut m0)
                .expect("base");
            idx.apply_stored(w0, &blocks_of(&branch), None, &mut m0)
                .expect("branch");
            if width > 1 {
                idx.slab.live_words.store(width, Ordering::Release);
            }
            assert_eq!(
                idx.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
                0
            );
            let (rid, _) = idx.head_entry(base[0].0).expect("rid");
            let started = AtomicBool::new(false);
            let done = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let reader = scope.spawn(|| {
                    let _unblock = SetOnDrop(&started);
                    let mut reads = 0usize;
                    while !done.load(Ordering::Acquire) || reads < 64 {
                        assert_eq!(scores(&idx, &base), vec![(w0, 8)]);
                        reads += 1;
                        if reads == 1 {
                            started.store(true, Ordering::Release);
                        }
                    }
                });
                let _finish = SetOnDrop(&done);
                while !started.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                let mut meta = idx.slab.writer(rid).meta.lock();
                assert!(idx.split_locked(rid, &mut meta, 6).is_ok());
                drop(meta);
                drop(_finish);
                reader.join().expect("reader");
            });
            assert_ne!(
                idx.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
                0
            );
        }
    }

    // 2. Descendant `moved` collision at `position == 2 > 0` starting from COLLISION_BIT == 0:
    // `r0` (0..2) -> `r1` (2..12) holds non-colliding children at local offsets 4 and 8; splitting
    // `r1` at local offset 2 moves them to local offsets 2 and 6 where their keys collide.
    for round in 0..32u64 {
        let idx = ChainIndex::with_max_workers(8);
        let (w0, w1) = (
            idx.intern_worker("w0").expect("w0"),
            idx.intern_worker("w1").expect("w1"),
        );
        let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
        let base: Vec<ContentHash> = (0..12).map(|p| content(900 + round, p)).collect();
        let mut b6 = base[..6].to_vec();
        b6.push(colliding_head(&idx, 2, 6, 7));
        let mut b10 = base[..10].to_vec();
        b10.push(ContentHash(7));
        idx.apply_stored(w0, &blocks_of(&base), None, &mut m0)
            .expect("base");
        idx.apply_stored(w0, &blocks_of(&b6), None, &mut m0)
            .expect("b6");
        idx.apply_stored(w1, &blocks_of(&b10), None, &mut m1)
            .expect("b10");
        // Pre-split at global offset 2 so `r1` lives at `position == 2 > 0` with no collision yet.
        let (r0_id, _) = idx.head_entry(base[0].0).expect("r0");
        let mut r0_meta = idx.slab.writer(r0_id).meta.lock();
        let r1_id = idx
            .split_locked(r0_id, &mut r0_meta, 2)
            .ok()
            .expect("split r0");
        drop(r0_meta);
        assert_eq!(
            idx.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
            0
        );

        let started = AtomicBool::new(false);
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let _unblock = SetOnDrop(&started);
                let mut reads = 0usize;
                while !done.load(Ordering::Acquire) || reads < 64 {
                    assert_eq!(scores(&idx, &b10), vec![(w0, 10), (w1, 11)]);
                    reads += 1;
                    if reads == 1 {
                        started.store(true, Ordering::Release);
                    }
                }
            });
            let _finish = SetOnDrop(&done);
            while !started.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            let mut r1_meta = idx.slab.writer(r1_id).meta.lock();
            assert!(idx.split_locked(r1_id, &mut r1_meta, 2).is_ok());
            drop(r1_meta);
            drop(_finish);
            reader.join().expect("reader");
        });
        assert_ne!(
            idx.slab.live_words.load(Ordering::Acquire) & COLLISION_BIT,
            0
        );
    }

    // 3. Deterministic mid-walk `COLLISION_BIT` flip at `position > 0` inside `COLLISIONS == 0`:
    // `w2` is an inline partial on `r0` (cutoff 1), so its callback fires after hop 0 confirms
    // with `COLLISION_BIT == 0` and splits `r1` before hop 1 enters `r1`'s colliding suffix.
    {
        let idx = ChainIndex::with_max_workers(256);
        let (w0, w1, w2) = (
            idx.intern_worker("w0").expect("w0"),
            idx.intern_worker("w1").expect("w1"),
            idx.intern_worker("w2").expect("w2"),
        );
        let (mut m0, mut m1, mut m2) = (
            ChainBlockMap::default(),
            ChainBlockMap::default(),
            ChainBlockMap::default(),
        );
        let base: Vec<ContentHash> = (0..12).map(|p| content(999, p)).collect();
        let col_h = colliding_head(&idx, 2, 6, 7);
        let mut b6 = base[..6].to_vec();
        b6.push(col_h);
        let mut b10 = base[..10].to_vec();
        b10.push(ContentHash(7));
        let base_blocks = blocks_of(&base);
        idx.apply_stored(w0, &base_blocks, None, &mut m0)
            .expect("base");
        idx.apply_stored(w0, &blocks_of(&b6), None, &mut m0)
            .expect("b6");
        idx.apply_stored(w1, &blocks_of(&b10), None, &mut m1)
            .expect("b10");
        idx.apply_stored(w2, &base_blocks[..1], None, &mut m2)
            .expect("w2 inline partial on r0");
        let (r0_id, _) = idx.head_entry(base[0].0).expect("r0");
        let mut r0_meta = idx.slab.writer(r0_id).meta.lock();
        let r1_id = idx
            .split_locked(r0_id, &mut r0_meta, 2)
            .ok()
            .expect("split r0");
        drop(r0_meta);
        assert!(!idx.has_collisions());
        let r0 = idx.slab.run(r0_id);
        let (_, r0_ver) = r0.snapshot();
        assert!(idx.hop_confirmed(r0, r0_ver, 0, 1, false));

        // Query whichever of `b6`/`b10` is placed second in the split suffix table so an
        // unfiltered `table_find` would deterministically select the wrong colliding sibling.
        let r1_tbl = idx.slab.run(r1_id).children.load(Ordering::Acquire);
        let k6_before = idx.child_key(4, col_h.0);
        let first_is_b6 = idx.arena.table_entries(r1_tbl)[0].0 == k6_before;
        let (query, expected_scores, query_target) = if first_is_b6 {
            (&b10[..], vec![(w0, 10), (w1, 11), (w2, 1)], (10usize, 7u64))
        } else {
            (&b6[..], vec![(w0, 7), (w1, 6), (w2, 1)], (6usize, col_h.0))
        };

        let mut r2_id = None;
        let mut got = Vec::new();
        idx.score_into(
            query,
            |c| c.0,
            false,
            |worker, score| {
                got.push((worker, score));
                if worker == w2 && r2_id.is_none() {
                    let mut r1_meta = idx.slab.writer(r1_id).meta.lock();
                    r2_id = Some(
                        idx.split_locked(r1_id, &mut r1_meta, 2)
                            .ok()
                            .expect("split r1"),
                    );
                }
            },
        );
        let r2_id = r2_id.expect("callback split r1");
        assert!(idx.has_collisions());
        got.sort_unstable();
        assert_eq!(got, expected_scores);

        let r2_tbl = idx.slab.run(r2_id).children.load(Ordering::Acquire);
        let collided_key = idx.child_key(2, col_h.0);
        let unfiltered = idx.arena.table_find(r2_tbl, collided_key).expect("slot");
        assert_eq!(
            idx.child_match(unfiltered.0, unfiltered.1, query_target.0, query_target.1),
            Some(false),
            "unfiltered table_find must pick the wrong colliding sibling"
        );

        // Pin `hop_confirmed` under COLLISION_BIT and verify wide lookups return full scores.
        assert!(!idx.hop_confirmed(r0, r0_ver, 0, 1, false));
        assert!(idx.hop_confirmed(r0, r0_ver, 0, 1, true));
        assert!(idx.hop_confirmed(r0, r0_ver, 2, 1, false));
        assert!(!idx.hop_confirmed(r0, r0_ver, 0, 2, true));
        idx.slab
            .live_words
            .store(COLLISION_BIT | 3, Ordering::Release);
        assert_eq!(scores(&idx, &b10), vec![(w0, 10), (w1, 11), (w2, 1)]);
    }
}

#[test]
fn a_matching_mid_run_store_reaches_its_suffix_under_a_child_key_collision() {
    let index = ChainIndex::new();
    let (w0, w1) = (
        index.intern_worker("w0").expect("worker 0"),
        index.intern_worker("w1").expect("worker 1"),
    );
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let col_h = colliding_head(&index, 2, 6, 7);

    let mut base_contents: Vec<ContentHash> = (0..8).map(|p| content(60, p)).collect();
    base_contents[6] = ContentHash(7);
    let base = blocks_of(&base_contents);

    let mut branch_contents = base_contents[..2].to_vec();
    branch_contents.push(col_h);
    branch_contents.push(content(61, 0));
    let branch = blocks_of(&branch_contents);

    index
        .apply_stored(w0, &base, None, &mut m0)
        .expect("w0 base");
    index
        .apply_stored(w0, &branch, None, &mut m0)
        .expect("w0 colliding branch");
    index
        .apply_stored(w1, &base, None, &mut m1)
        .expect("w1 base");

    let twin4 = StoredBlock {
        seq_hash: blocks_of(&[content(62, 0)])[0].seq_hash,
        content_hash: base[4].content_hash,
    };
    let twin5 = StoredBlock {
        seq_hash: blocks_of(&[content(63, 0)])[0].seq_hash,
        content_hash: base[5].content_hash,
    };
    index
        .apply_stored(w1, &[twin4, twin5], Some(base[3].seq_hash), &mut m1)
        .expect("w1 twins");
    let remove_tail: Vec<_> = base[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &remove_tail, &mut m1);
    assert_eq!(index.worker_block_count(w1), 4);

    index
        .apply_stored(w1, &base[6..], Some(twin5.seq_hash), &mut m1)
        .expect("w1 matching mid-run store");
    let stats = index.stats();
    assert_eq!(stats.splits_by_mid_run_store, 1);
    assert_eq!(stats.runs_live, 3);
    assert_eq!(stats.blocks_live, 10);
    assert_eq!(stats.landing_mismatches, 0);
    assert_eq!(index.worker_block_count(w1), 6);

    let remove_branch: Vec<_> = branch[2..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &remove_branch, &mut m0);
    assert_eq!(index.stats().runs_live, 2);
    assert_eq!(index.stats().blocks_live, 8);

    index
        .apply_stored(w1, &base[4..6], Some(base[3].seq_hash), &mut m1)
        .expect("w1 fills gap");
    assert_eq!(scores(&index, &base_contents), vec![(w0, 8), (w1, 8)]);
}

#[test]
fn a_diverging_mid_run_store_under_a_child_key_collision_keeps_both_branches() {
    let index = ChainIndex::new();
    let (w0, w1, w2) = (
        index.intern_worker("w0").expect("worker 0"),
        index.intern_worker("w1").expect("worker 1"),
        index.intern_worker("w2").expect("worker 2"),
    );
    let (mut m0, mut m1, mut m2) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    let col_h = colliding_head(&index, 2, 6, 7);

    let mut base_contents: Vec<ContentHash> = (0..8).map(|p| content(80, p)).collect();
    base_contents[6] = ContentHash(8);
    let base = blocks_of(&base_contents);

    let mut branch_contents = base_contents[..2].to_vec();
    branch_contents.push(col_h);
    branch_contents.push(content(81, 0));
    let branch = blocks_of(&branch_contents);

    let mut diverged_contents = base_contents[..6].to_vec();
    diverged_contents.push(ContentHash(7));
    let diverged = blocks_of(&diverged_contents);

    let warmup = blocks_of(&[content(79, 0)]);
    index
        .apply_stored(w0, &warmup, None, &mut m0)
        .expect("warmup");
    index.apply_removed(w0, &[warmup[0].seq_hash], &mut m0);

    index
        .apply_stored(w0, &base, None, &mut m0)
        .expect("w0 base");
    index
        .apply_stored(w0, &branch, None, &mut m0)
        .expect("w0 branch");
    index
        .apply_stored(w1, &base, None, &mut m1)
        .expect("w1 base");

    let twin4 = StoredBlock {
        seq_hash: blocks_of(&[content(82, 0)])[0].seq_hash,
        content_hash: base[4].content_hash,
    };
    let twin5 = StoredBlock {
        seq_hash: blocks_of(&[content(83, 0)])[0].seq_hash,
        content_hash: base[5].content_hash,
    };
    index
        .apply_stored(w1, &[twin4, twin5], Some(base[3].seq_hash), &mut m1)
        .expect("w1 twins");
    let remove_tail: Vec<_> = base[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &remove_tail, &mut m1);

    index
        .apply_stored(w1, &diverged[6..], Some(twin5.seq_hash), &mut m1)
        .expect("w1 diverging mid-run store");
    let stats = index.stats();
    assert_eq!(stats.splits_by_mid_run_store, 1);
    assert_eq!(stats.runs_live, 4);
    assert_eq!(stats.blocks_live, 11);

    index
        .apply_stored(w1, &base[4..6], Some(base[3].seq_hash), &mut m1)
        .expect("w1 fills gap");
    assert_eq!(scores(&index, &branch_contents), vec![(w0, 4), (w1, 2)]);
    assert_eq!(scores(&index, &diverged_contents), vec![(w0, 6), (w1, 7)]);
    assert_eq!(scores(&index, &base_contents), vec![(w0, 8), (w1, 6)]);

    index
        .apply_stored(w2, &base[..6], None, &mut m2)
        .expect("w2 prefix");
    index
        .apply_stored(w2, &diverged, None, &mut m2)
        .expect("w2 joins diverging child under collision");
    index
        .apply_stored(w2, &base, None, &mut m2)
        .expect("w2 joins nonzero-base suffix");
    assert_eq!(index.stats().runs_live, 4);
    assert_eq!(index.stats().blocks_live, 11);
    assert_eq!(
        scores(&index, &diverged_contents),
        vec![(w0, 6), (w1, 7), (w2, 7)]
    );
    assert_eq!(
        scores(&index, &base_contents),
        vec![(w0, 8), (w1, 6), (w2, 8)]
    );

    let remove_branch: Vec<_> = branch[2..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w0, &remove_branch, &mut m0);
    assert_eq!(index.stats().runs_live, 3);
    assert_eq!(index.stats().blocks_live, 9);
    assert_eq!(
        scores(&index, &branch_contents),
        vec![(w0, 2), (w1, 2), (w2, 2)]
    );
    index
        .apply_stored(w0, &diverged, None, &mut m0)
        .expect("w0 joins diverged");
    assert_eq!(index.stats().runs_live, 3);
    assert_eq!(
        scores(&index, &diverged_contents),
        vec![(w0, 7), (w1, 7), (w2, 7)]
    );
}

#[test]
fn zero_progress_mid_run_divergence_skips_prefix_cap_split_under_tight_slab() {
    let index = ChainIndex::with_max_workers(32);
    let mut reference = ReferenceIndexer::new();
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::default(), ChainBlockMap::default());

    let base_contents: Vec<ContentHash> = (0..8).map(|p| content(710, p)).collect();
    let base = blocks_of(&base_contents);
    index
        .apply_stored(w0, &base, None, &mut m0)
        .expect("w0 base");
    reference.apply_stored(w0, &base, None).expect("ref w0");
    index
        .apply_stored(w1, &base, None, &mut m1)
        .expect("w1 base");
    reference.apply_stored(w1, &base, None).expect("ref w1");

    // 16 extra prefix holders (`PARTIAL_CAP`) on `base[..4]`; removing `base[4..]` from `w1`
    // pushes `base`'s partial table to 17 (`> PARTIAL_CAP`) without triggering a store-time split.
    let mut extras = Vec::new();
    for i in 0..PARTIAL_CAP {
        let wi = index.intern_worker(&format!("p{i}")).expect("pi");
        let mut mi = ChainBlockMap::default();
        index
            .apply_stored(wi, &base[..4], None, &mut mi)
            .expect("pi prefix");
        reference
            .apply_stored(wi, &base[..4], None)
            .expect("ref pi");
        extras.push((wi, mi));
    }

    let xy_contents = vec![content(711, 0), content(711, 1)];
    let xy = blocks_of(&xy_contents);
    index.apply_stored(w1, &xy, None, &mut m1).expect("w1 XY");
    reference.apply_stored(w1, &xy, None).expect("ref w1 XY");

    let twin4 = StoredBlock {
        seq_hash: blocks_of(&[content(712, 0)])[0].seq_hash,
        content_hash: base[4].content_hash,
    };
    let twin5 = StoredBlock {
        seq_hash: blocks_of(&[content(713, 0)])[0].seq_hash,
        content_hash: base[5].content_hash,
    };
    index
        .apply_stored(w1, &[twin4, twin5], Some(base[3].seq_hash), &mut m1)
        .expect("w1 twins");
    reference
        .apply_stored(w1, &[twin4, twin5], Some(base[3].seq_hash))
        .expect("ref w1 twins");
    // Cap the slab during `apply_removed` so `base` reaches 17 partials (`> PARTIAL_CAP`)
    // without splitting, then leave 3 free slab IDs (base suffix + X + XY suffix Y).
    assert!(index.slab.free.is_empty());
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let (base_run_id, _) = index.head_entry(base_contents[0].0).expect("base run");
    let remove_tail: Vec<_> = base[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &remove_tail, &mut m1);
    reference.apply_removed(w1, &remove_tail);
    assert_eq!(index.splits_prefix_holders.load(Ordering::Relaxed), 0);
    let base_partials = index.slab.run(base_run_id).partials.load(Ordering::Acquire);
    assert_eq!(index.arena.partial_live(base_partials), PARTIAL_CAP + 1);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK - 3) as u32, Ordering::Relaxed);

    index
        .apply_stored(w1, &[xy[0]], Some(twin5.seq_hash), &mut m1)
        .expect("move X under twin5 without clearing w1");
    reference
        .apply_stored(w1, &[xy[0]], Some(twin5.seq_hash))
        .expect("ref move X");

    assert_eq!(index.splits_prefix_holders.load(Ordering::Relaxed), 0);
    assert_eq!(index.splits_mid_run.load(Ordering::Relaxed), 1);
    assert_eq!(index.worker_block_count(w1), 6);
    assert!(m1.get(xy[1].seq_hash).is_some());

    // Restoring the gap `base[4..6]` on `w1` connects `w1` to moved `X` at offset 6 and leaves
    // `index` in exact block-set and score parity with `ReferenceIndexer` while `Y` survives.
    index
        .apply_stored(w1, &base[4..6], Some(base[3].seq_hash), &mut m1)
        .expect("w1 restores gap");
    reference
        .apply_stored(w1, &base[4..6], Some(base[3].seq_hash))
        .expect("ref w1 restores gap");
    assert_eq!(index.worker_block_count(w1), 8);
    assert!(m1.get(xy[1].seq_hash).is_some());
    assert_eq!(index.debug_blocks(), reference.blocks());
    let mut diverged = base_contents[..6].to_vec();
    diverged.push(xy_contents[0]);
    let mut expected_div: Vec<_> = reference.find_matches(&diverged).into_iter().collect();
    expected_div.sort_unstable();
    assert_eq!(scores(&index, &diverged), expected_div);
    assert!(scores(&index, &xy_contents).is_empty());
    let _ = extras;
}

#[test]
fn wide_lookup_rejects_stale_hop0_entry_without_collision_bit() {
    let index = ChainIndex::with_max_workers(256);
    let mut workers = Vec::with_capacity(129);
    for i in 0..129 {
        workers.push(index.intern_worker(&format!("w{i}")).expect("worker"));
    }
    assert_eq!(index.coverage_words(), 3);
    assert!(!index.has_collisions());

    let (w0, w1) = (workers[0], workers[1]);
    let (mut m0, m1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain = vec![content(720, 0), content(720, 1), content(720, 2)];
    let blocks = blocks_of(&chain);
    index.apply_stored(w0, &blocks, None, &mut m0).expect("w0");
    let entry = index.head_entry(chain[0].0).expect("entry");

    // Trigger hop-0 `hop_confirmed` failure on the 3-word wide path by clearing `w0` and
    // re-storing the same head for `w1` inside `hash_of` before `hop_confirmed` runs.
    let state = std::cell::RefCell::new((false, m0, m1));
    let mut got = Vec::new();
    let walked = index.score_from(
        entry,
        &chain,
        |c| {
            let mut st = state.borrow_mut();
            if !st.0 {
                st.0 = true;
                let names: Vec<_> = blocks.iter().map(|b| b.seq_hash).collect();
                index.apply_removed(w0, &names, &mut st.1);
                index
                    .apply_stored(w1, &blocks, None, &mut st.2)
                    .expect("w1");
            }
            c.0
        },
        false,
        |w, s| got.push((w, s)),
    );
    assert!(state.borrow().0);
    assert!(!index.has_collisions());
    assert_eq!(walked, 0);
    assert!(got.is_empty());

    // Direct stale entry on the wide path with `COLLISION_BIT == 0` is also rejected cleanly.
    let mut got_stale = Vec::new();
    assert_eq!(
        index.score_from(entry, &chain, |c| c.0, false, |w, s| got_stale.push((w, s))),
        0
    );
    assert!(got_stale.is_empty());
    assert_eq!(scores(&index, &chain), vec![(w1, 3)]);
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
        vec![packed(BlockRef {
            run: GONE,
            offset: 0
        })]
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

    let named = [1, 3].map(|offset| {
        packed(BlockRef {
            run: run_id,
            offset,
        })
    });
    let not_removed = |worker: u32, generation: u32| {
        let removal = Removal {
            run: run_id,
            generation,
            base: 0,
            blocks: &named,
        };
        let (mut todo, mut freed) = (InlineTwo::Empty, FreedRuns::Empty);
        assert!(!index.remove_from_run(worker, removal, &mut todo, &mut freed));
        assert!(todo.as_slice().is_empty() && freed.as_slice().is_empty());
    };
    not_removed(holder, live_gen.wrapping_add(1));
    not_removed(bystander, live_gen);
    assert_eq!(index.worker_block_count(holder), 6);

    let all: Vec<SequenceHash> = blocks.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(holder, &all, &mut map);
    assert!(index.slab.writer(run_id).meta.lock().dead);
    not_removed(holder, index.slab.run(run_id).generation());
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
fn lock_free_store_plan_reuses_held_state_and_counts_landing_mismatches() {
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
                coverage,
                &mut meta,
                0,
                &blocks,
                Some(index.match_run(&blocks, &window, 0)),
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
    assert_eq!(index.stats().landing_mismatches, 1);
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
    assert_eq!(index.stats().landing_mismatches, 2);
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
        .store((3u64 << 32) | 0xFFFF_FFFE, Ordering::Relaxed);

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
        .store((3u64 << 32) | 0xFFFF_FFFE, Ordering::Relaxed);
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
    assert_eq!(observed, Some((4u64 << 32) | 0xFFFF_FFFF));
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

// Uncover every ancestor so dropping the leaf forces an unlink of `len / 2 + 1` levels regardless
// of order: 6,001 for the 12,000 blocks of the small-stack tests.
fn build_deep_uncovered_chain(
    stream: u64,
    len: usize,
) -> (ChainIndex, u32, ChainBlockMap, SequenceHash, usize, usize) {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let words_before = words_in_use(&index);
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..len).map(|p| content(stream, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    let even: Vec<SequenceHash> = blocks.iter().step_by(2).map(|b| b.seq_hash).collect();
    index.apply_removed(w, &even, &mut map);
    let odd: Vec<SequenceHash> = blocks
        .iter()
        .skip(1)
        .step_by(2)
        .map(|b| b.seq_hash)
        .collect();
    let (&last, rest) = odd.split_last().expect("odd");
    index.apply_removed(w, rest, &mut map);
    assert_eq!(index.stats().runs_live, len / 2 + 1);
    assert_eq!(index.worker_block_count(w), 1);
    (index, w, map, last, len / 2 + 1, words_before)
}

fn assert_deep_chain_freed(
    index: &ChainIndex,
    w: u32,
    map: &ChainBlockMap,
    runs: usize,
    stats_before: &ChainIndexStats,
    words_before: usize,
) {
    assert!(map.is_empty());
    assert!(index.is_empty());
    assert_eq!(index.worker_block_count(w), 0);
    let stats_after = index.stats();
    assert_eq!(stats_after.runs_live, 0);
    assert_eq!(stats_after.runs_died, stats_before.runs_died + runs);
    assert_eq!(stats_after.runs_free, stats_before.runs_free + runs);
    assert_eq!(words_in_use(index), words_before);
    assert!(index.debug_blocks().is_empty());
}

#[test]
fn clearing_deeply_fragmented_chain_runs_on_small_stack() {
    let (index, w, mut map, _, runs, words_before) = build_deep_uncovered_chain(73, 12_000);
    let stats_before = index.stats();

    let (index, map) = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            index.apply_cleared(w, &mut map);
            (index, map)
        })
        .expect("spawn")
        .join()
        .expect("join");

    assert_deep_chain_freed(&index, w, &map, runs, &stats_before, words_before);
}

#[test]
fn removing_leaf_of_deep_uncovered_chain_runs_on_small_stack() {
    let (index, w, mut map, last, runs, words_before) = build_deep_uncovered_chain(77, 12_000);
    let stats_before = index.stats();

    let (index, map) = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            index.apply_removed(w, &[last], &mut map);
            (index, map)
        })
        .expect("spawn")
        .join()
        .expect("join");

    assert_deep_chain_freed(&index, w, &map, runs, &stats_before, words_before);
}

/// What a root holds beside the chain when a cascade of unlinks reaches it.
#[derive(Clone, Copy, Debug)]
enum RootLayout {
    /// The chain is the root's inline child.
    Inline,
    /// A table whose other child is gone: the cascade empties it.
    TableOfOne,
    /// A table that keeps its other child.
    TableOfTwo,
}

#[test]
fn an_unlink_cascade_ends_at_its_root_whatever_the_root_holds() {
    let layouts = [
        RootLayout::Inline,
        RootLayout::TableOfOne,
        RootLayout::TableOfTwo,
    ];
    for layout in layouts {
        for clear in [false, true] {
            let (index, w, mut map, last, runs, words_before) = build_deep_uncovered_chain(79, 8);
            let chain: Vec<ContentHash> = (0..8).map(|p| content(79, p)).collect();
            let shard = index.root_for(chain[0].0) as usize;
            let slot = &index.roots[shard];
            let children = || slot.run.run.children.load(Ordering::Relaxed);
            let v = index.intern_worker("v").expect("v");
            let mut mv = ChainBlockMap::default();
            let other = (1_000..11_000u64)
                .map(|stream| content(stream, 0))
                .find(|head| index.root_for(head.0) as usize == shard)
                .expect("a second head in the chain's root shard");
            let other_blocks = blocks_of(&[other]);
            assert_eq!(children(), NONE);
            assert_ne!(slot.run.single_key.load(Ordering::Relaxed), 0);
            if !matches!(layout, RootLayout::Inline) {
                index
                    .apply_stored(v, &other_blocks, None, &mut mv)
                    .expect("other");
                assert_ne!(children(), NONE);
            }
            if matches!(layout, RootLayout::TableOfOne) {
                index.apply_removed(v, &[other_blocks[0].seq_hash], &mut mv);
                assert_ne!(children(), NONE);
            }
            let kept = usize::from(matches!(layout, RootLayout::TableOfTwo));
            let head_id = index.head_entry(chain[0].0).expect("head").0;
            let before = index.stats();
            assert_eq!(before.runs_live, runs + kept);

            if clear {
                index.apply_cleared(w, &mut map);
            } else {
                index.apply_removed(w, &[last], &mut map);
            }

            let label = format!("{layout:?}, clear: {clear}");
            let after = index.stats();
            assert_eq!(after.runs_died, before.runs_died + runs, "{label}");
            assert_eq!(after.runs_free, before.runs_free + runs, "{label}");
            assert_eq!(after.runs_live, kept, "{label}");
            assert_eq!(index.head_entry(chain[0].0), None, "{label}");
            assert_eq!(slot.run.single_key.load(Ordering::Relaxed), 0, "{label}");
            assert_eq!(slot.run.single_val.load(Ordering::Relaxed), 0, "{label}");
            let stripe = shard / ROOT_STRIPE_BITS;
            assert_eq!(
                index.root_nonempty[stripe].load(Ordering::Acquire) >> ROOT_STRIPE_BITS,
                1,
                "{label}"
            );
            if kept == 0 {
                assert_eq!(children(), NONE, "{label}");
                assert_eq!(root_occupancy(&index), [0; ROOT_NONEMPTY_WORDS]);
                assert!(index.is_empty(), "{label}");
                assert_eq!(words_in_use(&index), words_before, "{label}");
            } else {
                assert_ne!(children(), NONE, "{label}");
                assert_eq!(root_occupancy(&index), only_root(shard), "{label}");
                assert_eq!(scores(&index, &[other]), vec![(v, 1)], "{label}");
            }

            let mut freed = FreedRuns::Empty;
            index.unlink_locked(
                w,
                root_id(shard as u32),
                slot.writer.0.meta.lock(),
                &mut freed,
            );
            index.unlink_locked(
                w,
                head_id,
                index.slab.writer(head_id).meta.lock(),
                &mut freed,
            );
            assert!(freed.as_slice().is_empty(), "{label}");
            assert_eq!(index.stats().runs_died, after.runs_died, "{label}");

            // The root is no run of the cascade: it takes the chain again.
            index
                .apply_stored(w, &blocks_of(&chain[..2]), None, &mut map)
                .expect("store again");
            assert_eq!(scores(&index, &chain[..2]), vec![(w, 2)], "{label}");
            assert_eq!(root_occupancy(&index), only_root(shard), "{label}");
            assert_eq!(
                index.root_nonempty[stripe].load(Ordering::Acquire) >> ROOT_STRIPE_BITS,
                1 + u64::from(kept == 0),
                "{label}"
            );
            if kept == 0 {
                assert_eq!(children(), NONE, "{label}");
                assert_ne!(slot.run.single_key.load(Ordering::Relaxed), 0, "{label}");
            }
            assert_eq!(index.stats().runs_live, 1 + kept, "{label}");
            index.unlink_locked(
                w,
                root_id(shard as u32),
                slot.writer.0.meta.lock(),
                &mut freed,
            );
            assert!(freed.as_slice().is_empty(), "{label}");
            assert_eq!(index.stats().runs_live, 1 + kept, "{label}");
        }
    }
}

#[test]
fn an_unlink_cascade_stops_at_a_parent_with_another_child_or_a_holder() {
    // Another child: `v` hangs a leaf of its own beside the chain's leaf.
    let (index, w, mut map, last, runs, words_before) = build_deep_uncovered_chain(81, 8);
    let mut forked: Vec<ContentHash> = (0..7).map(|p| content(81, p)).collect();
    forked.push(content(82, 7));
    let forked = blocks_of(&forked);
    let v = index.intern_worker("v").expect("v");
    let mut mv = ChainBlockMap::default();
    index.apply_stored(v, &forked, None, &mut mv).expect("fork");
    let shared: Vec<SequenceHash> = forked[..7].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(v, &shared, &mut mv);
    assert_eq!(positions_held(&index, v), vec![7]);
    let before = index.stats();
    assert_eq!(before.runs_live, runs + 1);

    index.apply_removed(w, &[last], &mut map);
    assert_eq!(index.stats().runs_died, before.runs_died + 1);
    assert_eq!(index.stats().runs_live, runs);
    assert_eq!(positions_held(&index, v), vec![7]);
    index.apply_removed(v, &[forked[7].seq_hash], &mut mv);
    assert_eq!(index.stats().runs_died, before.runs_died + 1 + runs);
    assert!(index.is_empty());
    assert_eq!(words_in_use(&index), words_before);

    // A holder: `v` keeps one block of a run in the middle of the chain.
    let (index, w, mut map, last, runs, words_before) = build_deep_uncovered_chain(83, 8);
    let blocks = blocks_of(&(0..4).map(|p| content(83, p)).collect::<Vec<_>>());
    let v = index.intern_worker("v").expect("v");
    let mut mv = ChainBlockMap::default();
    index
        .apply_stored(v, &blocks, None, &mut mv)
        .expect("prefix");
    let head: Vec<SequenceHash> = blocks[..3].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(v, &head, &mut mv);
    assert_eq!(positions_held(&index, v), vec![3]);
    let before = index.stats();
    assert_eq!(before.runs_live, runs);

    index.apply_removed(w, &[last], &mut map);
    assert_eq!(index.stats().runs_died, before.runs_died + 2);
    assert_eq!(index.stats().runs_live, runs - 2);
    assert_eq!(positions_held(&index, v), vec![3]);
    index.apply_removed(v, &[blocks[3].seq_hash], &mut mv);
    assert_eq!(index.stats().runs_died, before.runs_died + runs);
    assert!(index.is_empty());
    assert_eq!(words_in_use(&index), words_before);
}

#[test]
fn forwarded_move_into_same_batch_placement_keeps_both_blocks() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let mut reference = ReferenceIndexer::new();
    let x = content(74, 0);
    let a = StoredBlock {
        seq_hash: SequenceHash(7401),
        content_hash: x,
    };
    let b = StoredBlock {
        seq_hash: SequenceHash(7402),
        content_hash: x,
    };
    let c = StoredBlock {
        seq_hash: SequenceHash(7403),
        content_hash: x,
    };

    index
        .apply_stored(w, &[a, b], None, &mut map)
        .expect("store ab");
    reference.apply_stored(w, &[a, b], None).expect("ref ab");
    index.apply_removed(w, &[a.seq_hash], &mut map);
    reference.apply_removed(w, &[a.seq_hash]);
    index
        .apply_stored(w, &[b, c], None, &mut map)
        .expect("store bc");
    reference.apply_stored(w, &[b, c], None).expect("ref bc");

    assert_eq!(scores(&index, &[x, x]), vec![(w, 2)]);
    assert_eq!(index.worker_block_count(w), 2);
    assert_eq!(index.current_size(), 2);
    assert_eq!(index.entry_count(), 2);
    assert_eq!(map.len(), 2);
    assert_eq!(index.stats().moved_hashes, 1);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn batch_move_filter_handles_offsets_multi_hop_and_duplicate_seq_hash() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let mut reference = ReferenceIndexer::new();
    let x = content(75, 0);
    let blk = |seq| StoredBlock {
        seq_hash: SequenceHash(seq),
        content_hash: x,
    };

    let (a, b, c, d, e) = (blk(7501), blk(7502), blk(7503), blk(7504), blk(7505));
    index
        .apply_stored(w, &[a, b, c, d], None, &mut map)
        .expect("store abcd");
    reference
        .apply_stored(w, &[a, b, c, d], None)
        .expect("ref abcd");
    index
        .apply_stored(w, &[c, e], Some(a.seq_hash), &mut map)
        .expect("store ce under a");
    reference
        .apply_stored(w, &[c, e], Some(a.seq_hash))
        .expect("ref ce under a");
    assert_eq!(scores(&index, &[x, x, x, x]), vec![(w, 4)]);
    assert_eq!(index.worker_block_count(w), 4);
    assert_eq!(index.debug_blocks(), reference.blocks());

    index.apply_cleared(w, &mut map);
    reference.apply_cleared(w);

    let (s0, s1, s2, s3, s4) = (blk(7600), blk(7601), blk(7602), blk(7603), blk(7604));
    index
        .apply_stored(w, &[s0, s1, s2], None, &mut map)
        .expect("store s0..s2");
    reference
        .apply_stored(w, &[s0, s1, s2], None)
        .expect("ref s0..s2");
    index.apply_removed(w, &[s0.seq_hash], &mut map);
    reference.apply_removed(w, &[s0.seq_hash]);
    index
        .apply_stored(w, &[s1, s2, s3], None, &mut map)
        .expect("store s1..s3");
    reference
        .apply_stored(w, &[s1, s2, s3], None)
        .expect("ref s1..s3");
    assert_eq!(scores(&index, &[x, x, x]), vec![(w, 3)]);
    assert_eq!(index.worker_block_count(w), 3);
    assert_eq!(index.debug_blocks(), reference.blocks());

    index.apply_cleared(w, &mut map);
    reference.apply_cleared(w);

    index
        .apply_stored(w, &[s0, s1, s2], None, &mut map)
        .expect("store s0..s2 mixed");
    reference
        .apply_stored(w, &[s0, s1, s2], None)
        .expect("ref s0..s2 mixed");
    index.apply_removed(w, &[s0.seq_hash], &mut map);
    reference.apply_removed(w, &[s0.seq_hash]);
    index
        .apply_stored(w, &[s1, s2], None, &mut map)
        .expect("store s1..s2");
    reference
        .apply_stored(w, &[s1, s2], None)
        .expect("ref s1..s2");
    assert_eq!(scores(&index, &[x, x, x]), vec![(w, 2)]);
    assert_eq!(index.worker_block_count(w), 2);
    assert_eq!(index.debug_blocks(), reference.blocks());

    index.apply_cleared(w, &mut map);
    reference.apply_cleared(w);
    let (m0, m1, m2, m3, m4) = (blk(7700), blk(7701), blk(7702), blk(7703), blk(7704));
    index
        .apply_stored(w, &[m0, m1, m2], None, &mut map)
        .expect("store m0..m2");
    reference
        .apply_stored(w, &[m0, m1, m2], None)
        .expect("ref m0..m2");
    index.apply_removed(w, &[m0.seq_hash], &mut map);
    reference.apply_removed(w, &[m0.seq_hash]);
    index.apply_removed(w, &[m1.seq_hash], &mut map);
    reference.apply_removed(w, &[m1.seq_hash]);
    index
        .apply_stored(w, &[m2, m3, m4], None, &mut map)
        .expect("store m2..m4");
    reference
        .apply_stored(w, &[m2, m3, m4], None)
        .expect("ref m2..m4");
    assert_eq!(scores(&index, &[x, x, x]), vec![(w, 3)]);
    assert_eq!(index.worker_block_count(w), 3);
    assert_eq!(index.debug_blocks(), reference.blocks());

    let y = content(75, 1);
    let moved_out = StoredBlock {
        seq_hash: m4.seq_hash,
        content_hash: y,
    };
    index
        .apply_stored(w, &[moved_out], None, &mut map)
        .expect("move m4");
    reference
        .apply_stored(w, &[moved_out], None)
        .expect("ref move m4");
    assert_eq!(scores(&index, &[x, x, x]), vec![(w, 2)]);
    assert_eq!(scores(&index, &[y]), vec![(w, 1)]);
    assert_eq!(index.debug_blocks(), reference.blocks());

    index.apply_cleared(w, &mut map);
    reference.apply_cleared(w);

    let dup_a = StoredBlock {
        seq_hash: s4.seq_hash,
        content_hash: x,
    };
    let dup_b = StoredBlock {
        seq_hash: s4.seq_hash,
        content_hash: y,
    };
    index
        .apply_stored(w, &[dup_a, dup_b], None, &mut map)
        .expect("store dup");
    reference
        .apply_stored(w, &[dup_a, dup_b], None)
        .expect("ref dup");
    assert_eq!(scores(&index, &[x, y]), vec![]);
    assert_eq!(index.worker_block_count(w), 1);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

/// Another lane's split can land between a store's placement and its lane-map write: a moved
/// hash's old place then reaches the kept place in the middle of its forwarding chain, not at
/// its end, and must not be evicted.
#[test]
fn moved_hash_into_a_kept_place_split_after_placement_is_not_evicted() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let x = content(78, 0);
    let blk = |seq| StoredBlock {
        seq_hash: SequenceHash(seq),
        content_hash: x,
    };
    let (a, b, c, d, e) = (blk(7801), blk(7802), blk(7803), blk(7804), blk(7805));
    index
        .apply_stored(w, &[a, b, c, d], None, &mut mw)
        .expect("w");
    index
        .apply_stored(v, &[a, b, c, d], None, &mut mv)
        .expect("v");
    index.apply_removed(v, &[a.seq_hash], &mut mv);
    let (s, _) = index
        .resolve(mw.get(c.seq_hash).expect("c"))
        .expect("forwarded");
    assert_eq!(s.offset, 1);
    // What the walk records for [c, e] under `a`: S[0..2].
    let pending = vec![Placed {
        run: s.run,
        offset: 0,
        start: 0,
        count: 2,
        held: 2,
        conflicts: 2,
    }];
    index.apply_removed(v, &[b.seq_hash], &mut mv);
    let (t, _) = index.resolve(s).expect("forwarded again");
    assert_ne!(t.run, s.run);
    index.write_placements(w, &[c, e], &pending, &mut mw, false);
    assert_eq!(index.stats().moved_hashes, 1);
    assert_eq!(scores(&index, &[x, x, x, x]), vec![(w, 4)]);
    assert_eq!(index.worker_block_count(w), 4);
}

#[test]
fn concurrent_lookup_sees_worker_promoted_from_partial_to_full() {
    use std::sync::{mpsc, Barrier};

    let index = ChainIndex::with_max_workers(8);
    let full = index.intern_worker("full").expect("full");
    let anchor = index.intern_worker("anchor").expect("anchor");
    let mover = index.intern_worker("mover").expect("mover");
    let mut full_map = ChainBlockMap::default();
    let mut anchor_map = ChainBlockMap::default();
    let mut mover_map = ChainBlockMap::default();

    let chain: Vec<ContentHash> = (0..4).map(|p| content(76, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(full, &blocks, None, &mut full_map)
        .expect("full");
    index
        .apply_stored(anchor, &blocks[..1], None, &mut anchor_map)
        .expect("anchor");
    index
        .apply_stored(mover, &blocks[..2], None, &mut mover_map)
        .expect("mover prefix");

    let run_id = full_map.get(blocks[0].seq_hash).expect("mapped").run;
    let start = Barrier::new(2);
    let (saw_promoted, no_version_bumps) = std::thread::scope(|scope| {
        let (promoted_tx, promoted_rx) = mpsc::channel();
        let (observed_tx, observed_rx) = mpsc::channel();
        let (index, chain, start) = (&index, &chain, &start);
        let reader = scope.spawn(move || {
            start.wait();
            let mut saw_promoted = false;
            if promoted_rx.recv().is_ok() {
                let found = index.find_matches(chain, false);
                let score = found.scores.get(&mover).copied().unwrap_or(0);
                assert_eq!(score, 4, "mover not visible at full score during promotion");
                assert_eq!(found.scores.get(&anchor).copied(), Some(1));
                saw_promoted = true;
                let _ = observed_tx.send(());
            }
            let mut checks = 0usize;
            while !matches!(
                promoted_rx.try_recv(),
                Err(mpsc::TryRecvError::Disconnected)
            ) || checks < 200
            {
                let found = index.find_matches(chain, false);
                let score = found.scores.get(&mover).copied().unwrap_or(0);
                assert!(score == 2 || score == 4, "unexpected mover score: {score}");
                assert_eq!(found.scores.get(&anchor).copied(), Some(1));
                if score == 4 {
                    saw_promoted = true;
                }
                checks += 1;
            }
            saw_promoted
        });

        start.wait();
        let mut no_version_bumps = 0usize;
        let tail_hashes = [blocks[2].seq_hash, blocks[3].seq_hash];
        for round in 0..=400 {
            let before = index.slab.run(run_id).version.load(Ordering::Relaxed);
            index
                .apply_stored(
                    mover,
                    &blocks[2..],
                    Some(blocks[1].seq_hash),
                    &mut mover_map,
                )
                .expect("promote");
            let after = index.slab.run(run_id).version.load(Ordering::Relaxed);
            if before == after {
                no_version_bumps += 1;
            }
            if round == 0 {
                assert_eq!(before, after, "handshake promotion bumped run version");
                let _ = promoted_tx.send(());
                if observed_rx.recv().is_err() {
                    break;
                }
            }
            index.apply_removed(mover, &tail_hashes, &mut mover_map);
        }
        drop(promoted_tx);
        (reader.join().expect("reader"), no_version_bumps)
    });
    assert!(saw_promoted);
    assert!(no_version_bumps > 0);
}

/// No other prefix holder: the entry stands in the run's header, not in a table.
#[test]
fn concurrent_lookups_see_a_lone_holder_move_between_a_prefix_and_the_run() {
    use std::sync::atomic::AtomicBool;

    const OVERLAPS: usize = 300_000;

    struct Gone<'a>(&'a AtomicBool);
    impl Drop for Gone<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let index = ChainIndex::with_max_workers(8);
    let full = index.intern_worker("full").expect("full");
    let mover = index.intern_worker("mover").expect("mover");
    let chain: Vec<ContentHash> = (0..4).map(|p| content(77, p)).collect();
    let blocks = blocks_of(&chain);
    let tail = [blocks[2].seq_hash, blocks[3].seq_hash];
    let (mut full_map, mut map) = (ChainBlockMap::default(), ChainBlockMap::default());
    index
        .apply_stored(full, &blocks, None, &mut full_map)
        .expect("full");
    index
        .apply_stored(mover, &blocks[..2], None, &mut map)
        .expect("prefix");
    let run_id = full_map.get(blocks[0].seq_hash).expect("mapped").run;
    let partials = &index.slab.run(run_id).partials;

    assert_eq!(scores(&index, &chain), vec![(full, 4), (mover, 2)]);
    index
        .apply_stored(mover, &blocks[2..], Some(blocks[1].seq_hash), &mut map)
        .expect("whole run");
    assert_eq!(scores(&index, &chain), vec![(full, 4), (mover, 4)]);
    index.apply_removed(mover, &tail, &mut map);

    // Odd while the mover is on its way to the whole run.
    let step = AtomicUsize::new(0);
    let gone = AtomicBool::new(false);
    std::thread::scope(|scope| {
        // Built before spawning so a panic while starting a reader still stops earlier ones.
        let mover_gone = Gone(&gone);
        let readers = [(); 2].map(|()| {
            let (index, chain, step, gone) = (&index, &chain, &step, &gone);
            scope.spawn(move || {
                let (mut seen, mut overlaps) = ([0usize; 5], 0usize);
                let mut bad = None;
                while overlaps < OVERLAPS && !gone.load(Ordering::Relaxed) {
                    let before = step.load(Ordering::Acquire);
                    let (mut full_hits, mut full_depth) = (0usize, 0u32);
                    let (mut mover_hits, mut mover_depth) = (0usize, 0u32);
                    let mut stray = false;
                    index.score_into(
                        chain,
                        |hash| hash.0,
                        false,
                        |worker, depth| {
                            if worker == mover {
                                mover_hits += 1;
                                mover_depth = depth;
                            } else if worker == full {
                                full_hits += 1;
                                full_depth = depth;
                            } else {
                                stray = true;
                            }
                        },
                    );
                    fence(Ordering::Acquire);
                    let after = step.load(Ordering::Acquire);
                    if stray
                        || full_hits != 1
                        || full_depth != 4
                        || mover_hits != 1
                        || (mover_depth != 2 && mover_depth != 4)
                    {
                        bad = Some((mover_hits, mover_depth, full_hits, full_depth, stray));
                        gone.store(true, Ordering::Relaxed);
                        break;
                    }
                    seen[mover_depth as usize] += 1;
                    // Wait until both states appeared so a stalled writer cannot end the loop early.
                    if seen[2] > 0 && seen[4] > 0 && (before % 2 == 1 || before != after) {
                        overlaps += 1;
                    }
                }
                (bad, overlaps)
            })
        });
        while readers.iter().any(|reader| !reader.is_finished()) {
            assert!(is_inline_partial(partials.load(Ordering::Relaxed)));
            step.fetch_add(1, Ordering::AcqRel);
            index
                .apply_stored(mover, &blocks[2..], Some(blocks[1].seq_hash), &mut map)
                .expect("whole run");
            step.fetch_add(1, Ordering::AcqRel);
            assert_eq!(partials.load(Ordering::Relaxed), NONE);
            index.apply_removed(mover, &tail, &mut map);
        }
        drop(mover_gone);
        let results = readers.map(|reader| reader.join().expect("reader"));
        for (bad, _) in results {
            assert_eq!(
                bad, None,
                "bad lookup (mover_hits, mover_depth, full_hits, full_depth, stray)"
            );
        }
        for (_, overlaps) in results {
            assert_eq!(overlaps, OVERLAPS);
        }
    });
}

fn root_occupancy(index: &ChainIndex) -> [u32; ROOT_NONEMPTY_WORDS] {
    std::array::from_fn(|stripe| index.root_nonempty[stripe].load(Ordering::Acquire) as u32)
}

fn only_root(shard: usize) -> [u32; ROOT_NONEMPTY_WORDS] {
    let mut occupancy = [0; ROOT_NONEMPTY_WORDS];
    occupancy[shard / ROOT_STRIPE_BITS] = 1 << (shard % ROOT_STRIPE_BITS);
    occupancy
}

#[test]
fn root_nonempty_tracks_every_root_shard_and_bit() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();

    let mut per_shard: Vec<Option<StoredBlock>> = vec![None; ROOT_SHARDS as usize];
    let mut found = 0usize;
    for attempt in 0..100_000u64 {
        let hash = content(10_000 + attempt, 0);
        let shard = index.root_for(hash.0) as usize;
        if per_shard[shard].is_none() {
            per_shard[shard] = Some(blocks_of(&[hash])[0]);
            found += 1;
            if found == ROOT_SHARDS as usize {
                break;
            }
        }
    }
    assert_eq!(
        found, ROOT_SHARDS as usize,
        "root sharding did not reach all {ROOT_SHARDS} shards within 100_000 attempts"
    );
    let blocks: Vec<StoredBlock> = per_shard.into_iter().map(Option::unwrap).collect();

    assert!(index.is_empty());
    assert_eq!(root_occupancy(&index), [0; ROOT_NONEMPTY_WORDS]);
    for (shard, &block) in blocks.iter().enumerate() {
        index
            .apply_stored(w, &[block], None, &mut map)
            .expect("store");
        assert!(!index.is_empty());
        assert_eq!(root_occupancy(&index), only_root(shard));
        index.apply_removed(w, &[block.seq_hash], &mut map);
        assert!(index.is_empty());
        assert_eq!(root_occupancy(&index), [0; ROOT_NONEMPTY_WORDS]);
    }

    for &block in &blocks {
        index
            .apply_stored(w, &[block], None, &mut map)
            .expect("store all");
    }
    assert!(!index.is_empty());
    assert_eq!(root_occupancy(&index), [u32::MAX; ROOT_NONEMPTY_WORDS]);
    for (idx, &block) in blocks.iter().enumerate() {
        index.apply_removed(w, &[block.seq_hash], &mut map);
        assert_eq!(index.is_empty(), idx + 1 == blocks.len());
    }

    for &block in &blocks {
        index
            .apply_stored(w, &[block], None, &mut map)
            .expect("store all again");
    }
    for (idx, &block) in blocks.iter().rev().enumerate() {
        index.apply_removed(w, &[block.seq_hash], &mut map);
        assert_eq!(index.is_empty(), idx + 1 == blocks.len());
    }
}

#[test]
fn is_empty_never_observes_true_during_last_root_to_root_0_handoff() {
    use std::sync::{atomic::AtomicBool, Barrier};

    struct SetFlag<'a>(&'a AtomicBool);
    impl Drop for SetFlag<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let index = ChainIndex::with_max_workers(4);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let mut root_0 = None;
    let mut root_last = None;
    for attempt in 0..10_000u64 {
        let hash = content(20_000 + attempt, 0);
        match index.root_for(hash.0) {
            0 if root_0.is_none() => root_0 = Some(blocks_of(&[hash])[0]),
            id if id == ROOT_SHARDS - 1 && root_last.is_none() => {
                root_last = Some(blocks_of(&[hash])[0]);
            }
            _ => {}
        }
        if root_0.is_some() && root_last.is_some() {
            break;
        }
    }
    let block_0 = root_0.expect("root 0 not reached within 10_000 attempts");
    let block_last = root_last.expect("last root not reached within 10_000 attempts");
    let last_only = only_root(ROOT_SHARDS as usize - 1);

    index
        .apply_stored(w, &[block_last], None, &mut map)
        .expect("initial last root store");
    assert_eq!(root_occupancy(&index), last_only);

    let done = AtomicBool::new(false);
    let first_on_root_0 = AtomicBool::new(false);
    let reader_ack = AtomicBool::new(false);
    let reader_done = AtomicBool::new(false);
    let reads = AtomicUsize::new(0);
    let gate = Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _exit = SetFlag(&reader_done);
            gate.wait();
            let mut local = 0usize;
            let mut acked = false;
            while !done.load(Ordering::Acquire) {
                let on_root_0 = !acked && first_on_root_0.load(Ordering::Acquire);
                assert!(!index.is_empty());
                local += 1;
                if on_root_0 {
                    reader_ack.store(true, Ordering::Release);
                    acked = true;
                }
            }
            reads.store(local, Ordering::Release);
        });
        gate.wait();
        let _finish = SetFlag(&done);
        for round in 0..=2_000 {
            index
                .apply_stored(w, &[block_0], None, &mut map)
                .expect("store root 0");
            index.apply_removed(w, &[block_last.seq_hash], &mut map);
            if round == 0 {
                assert_eq!(root_occupancy(&index), only_root(0));
                first_on_root_0.store(true, Ordering::Release);
                while !reader_ack.load(Ordering::Acquire) && !reader_done.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                if reader_done.load(Ordering::Acquire) {
                    break;
                }
            }
            index
                .apply_stored(w, &[block_last], None, &mut map)
                .expect("store last root");
            index.apply_removed(w, &[block_0.seq_hash], &mut map);
        }
    });

    assert!(reader_ack.load(Ordering::Acquire));
    assert!(reads.load(Ordering::Acquire) > 0);
    assert_eq!(root_occupancy(&index), last_only);
    index.apply_removed(w, &[block_last.seq_hash], &mut map);
    assert!(index.is_empty());
}

#[test]
fn per_worker_runs_died_sums_across_workers_clears_and_reuse() {
    let index = ChainIndex::with_max_workers(4);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    assert_eq!([w0, w1, w2], [0, 1, 2]);
    let mut m0 = ChainBlockMap::default();
    let mut m1 = ChainBlockMap::default();
    let mut m2 = ChainBlockMap::default();
    let runs_died_slots = || {
        [
            index.worker_counters[w0 as usize]
                .runs_died
                .load(Ordering::Relaxed),
            index.worker_counters[w1 as usize]
                .runs_died
                .load(Ordering::Relaxed),
            index.worker_counters[w2 as usize]
                .runs_died
                .load(Ordering::Relaxed),
            index.worker_counters[3].runs_died.load(Ordering::Relaxed),
        ]
    };

    let mut distinct = Vec::with_capacity(4);
    let mut shards = FxHashSet::default();
    for attempt in 0..10_000u64 {
        let head = content(200 + attempt, 0);
        if shards.insert(index.root_for(head.0)) {
            distinct.push(blocks_of(&[head, content(200 + attempt, 1)]));
            if distinct.len() == 4 {
                break;
            }
        }
    }
    assert_eq!(
        distinct.len(),
        4,
        "root sharding did not yield 4 distinct shards within 10_000 attempts"
    );
    let [c0, c1, c2, c3]: [Vec<StoredBlock>; 4] = distinct.try_into().expect("4 chains");

    index.apply_stored(w0, &c0, None, &mut m0).expect("s0");
    index.apply_stored(w1, &c1, None, &mut m1).expect("s1");
    index.apply_stored(w2, &c2, None, &mut m2).expect("s2");
    assert_eq!(index.current_size(), 6);
    assert_eq!(index.entry_count(), 6);
    assert_eq!(index.worker_block_count(w1), 2);
    assert_eq!(index.stats().runs_died, 0);
    assert_eq!(runs_died_slots(), [0, 0, 0, 0]);

    let seqs1: Vec<SequenceHash> = c1.iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w1, &seqs1, &mut m1);
    assert_eq!(index.worker_block_count(w1), 0);
    assert_eq!(index.stats().runs_died, 1);
    assert_eq!(runs_died_slots(), [0, 1, 0, 0]);

    index.apply_cleared(w2, &mut m2);
    assert_eq!(index.worker_block_count(w2), 0);
    assert_eq!(index.stats().runs_died, 2);
    assert_eq!(runs_died_slots(), [0, 1, 1, 0]);

    index.remove_worker(w0, m0);
    assert_eq!(index.stats().runs_died, 3);
    assert_eq!(runs_died_slots(), [1, 1, 1, 0]);
    assert!(index.is_empty());

    let reused = index.intern_worker("w3").expect("w3");
    assert_eq!(reused, w0);
    let mut m3 = ChainBlockMap::default();
    index.apply_stored(reused, &c3, None, &mut m3).expect("s3");
    assert_eq!(index.stats().runs_died, 3);
    assert_eq!(runs_died_slots(), [1, 1, 1, 0]);
    index.apply_cleared(reused, &mut m3);
    assert_eq!(index.stats().runs_died, 4);
    assert_eq!(runs_died_slots(), [2, 1, 1, 0]);
    assert_eq!(index.current_size(), 0);
    assert_eq!(index.entry_count(), 0);
    assert!(index.is_empty());
}

#[test]
fn hot_read_and_root_fields_sit_on_separate_cache_lines() {
    let pad = align_of::<CachePadded<u64>>();
    assert!(pad >= 64);
    assert_eq!(align_of::<ChainIndex>() % pad, 0);
    assert_eq!(size_of::<ChainIndex>() % pad, 0);
    assert_eq!(align_of::<WordArena>() % pad, 0);
    assert_eq!(align_of::<RunSlab>() % pad, 0);

    let arena_base = std::mem::offset_of!(ChainIndex, arena);
    let slab_base = std::mem::offset_of!(ChainIndex, slab);
    let registry_base = std::mem::offset_of!(ChainIndex, registry);
    assert_eq!(arena_base % pad, 0);
    assert_eq!(slab_base % pad, 0);
    assert_eq!(registry_base % pad, 0);
    assert!(std::mem::offset_of!(WordArena, cap_words) <= 64);

    let read_blocks = [
        std::mem::offset_of!(ChainIndex, roots) / pad,
        std::mem::offset_of!(ChainIndex, child_key_xor) / pad,
        std::mem::offset_of!(ChainIndex, child_key_mul) / pad,
        std::mem::offset_of!(ChainIndex, words) / pad,
        std::mem::offset_of!(ChainIndex, worker_counters) / pad,
        std::mem::offset_of!(ChainIndex, max_workers) / pad,
        std::mem::offset_of!(ChainIndex, worker_to_id) / pad,
        std::mem::offset_of!(ChainIndex, ids_reused) / pad,
        std::mem::offset_of!(ChainIndex, root_nonempty) / pad,
        std::mem::offset_of!(ChainIndex, shared_nonempty) / pad,
        (arena_base + std::mem::offset_of!(WordArena, dir)) / pad,
        (arena_base + std::mem::offset_of!(WordArena, free_arrays)) / pad,
        (arena_base + std::mem::offset_of!(WordArena, free_tables)) / pad,
        (arena_base + std::mem::offset_of!(WordArena, free_partials)) / pad,
        (arena_base + std::mem::offset_of!(WordArena, cap_words)) / pad,
        (slab_base + std::mem::offset_of!(RunSlab, first)) / pad,
        (slab_base + std::mem::offset_of!(RunSlab, dir)) / pad,
        (slab_base + std::mem::offset_of!(RunSlab, words)) / pad,
        (slab_base + std::mem::offset_of!(RunSlab, live_words)) / pad,
    ];
    let free_off = slab_base + std::mem::offset_of!(RunSlab, free);
    let write_blocks = [
        (arena_base + std::mem::offset_of!(WordArena, next)) / pad,
        (slab_base + std::mem::offset_of!(RunSlab, next)) / pad,
        free_off / pad,
        (free_off + size_of::<SegQueue<u32>>() - 1) / pad,
        registry_base / pad,
        std::mem::offset_of!(ChainIndex, cap_refusals) / pad,
        std::mem::offset_of!(ChainIndex, splits_prefix_holders) / pad,
    ];
    for (r_idx, &r_block) in read_blocks.iter().enumerate() {
        for (w_idx, &w_block) in write_blocks.iter().enumerate() {
            assert_ne!(
                r_block, w_block,
                "read field {r_idx} shares a {pad}-byte block with mutable field {w_idx}"
            );
        }
    }
    assert_ne!(
        (slab_base + std::mem::offset_of!(RunSlab, next)) / pad,
        (slab_base + std::mem::offset_of!(RunSlab, free)) / pad
    );
    assert_eq!(size_of::<CachePadded<WorkerCounters>>(), pad);
    assert_eq!(align_of::<CachePadded<WorkerCounters>>(), pad);
    assert_eq!(size_of::<CachePadded<AtomicU64>>(), pad);
    assert_eq!(align_of::<CachePadded<AtomicU64>>(), pad);
}

#[test]
fn clear_stripe_bit_reports_real_transitions_only() {
    let mask = 1u64 << 3;
    let stripe = AtomicU64::new(mask);
    assert!(ChainIndex::clear_stripe_bit(&stripe, mask));
    assert_eq!(stripe.load(Ordering::SeqCst), 0);
    assert!(!ChainIndex::clear_stripe_bit(&stripe, mask));

    // Bit `mask` clear while sequence counter and a sibling stripe bit are set.
    let sibling = ROOT_NONEMPTY_SEQ | (mask << 1);
    stripe.store(sibling, Ordering::SeqCst);
    assert!(!ChainIndex::clear_stripe_bit(&stripe, mask));
    assert_eq!(stripe.load(Ordering::SeqCst), sibling);

    stripe.store(sibling | mask, Ordering::SeqCst);
    assert!(ChainIndex::clear_stripe_bit(&stripe, mask));
    assert_eq!(stripe.load(Ordering::SeqCst), sibling);
}

#[test]
fn dedicated_root_shards_pad_lines_and_track_all_nonempty_stripes() {
    assert_eq!(size_of::<RootRun>(), 64);
    assert_eq!(size_of::<RootSlot>(), 128);
    assert_eq!(size_of::<CachePadded<RootSlot>>(), 128);
    assert!(align_of::<CachePadded<RootSlot>>() >= 64);
    assert_eq!(ROOT_NONEMPTY_WORDS, 16);
    assert_eq!(ROOT_NONEMPTY_SEQ, 1u64 << 32);

    let index = ChainIndex::with_max_workers(8);
    assert!(index.is_empty());
    let initial = index.stats();
    assert_eq!(initial.runs_allocated, 1);
    assert_eq!(initial.runs_live, 0);
    assert_eq!(initial.slab_bytes, slab_chunk_bytes(1));
    assert_eq!(
        initial.header_bytes,
        size_of::<Run>()
            + size_of::<RunWriter>()
            + size_of::<AtomicU64>()
            + size_of_val(&*index.roots)
            + size_of_val(&*index.root_nonempty)
    );

    assert!(!is_root(ROOT_TAG - 1));
    for idx in 0..ROOT_SHARDS {
        let tagged = root_id(idx);
        assert_eq!(tagged, ROOT_TAG + idx);
        assert!(is_root(tagged));
        assert!(!is_root(idx));
        assert_eq!(root_index(tagged), idx as usize);
        let slot = &index.roots[idx as usize];
        assert_eq!(slot.writer.0.parent.load(Ordering::Relaxed), tagged);
        let run_addr = std::ptr::from_ref(&slot.run) as usize;
        let writer_addr = std::ptr::from_ref(&slot.writer) as usize;
        assert_eq!(writer_addr - run_addr, 64);
    }

    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let mut by_stripe: [Option<(usize, ContentHash, SequenceHash)>; ROOT_NONEMPTY_WORDS] =
        [None; ROOT_NONEMPTY_WORDS];
    for attempt in 0..10_000u64 {
        if by_stripe.iter().all(Option::is_some) {
            break;
        }
        let h = content(10_000 + attempt, 0);
        let shard = index.root_for(h.0) as usize;
        let stripe = shard / ROOT_STRIPE_BITS;
        if !shard.is_multiple_of(ROOT_STRIPE_BITS) && by_stripe[stripe].is_none() {
            let b = blocks_of(&[h]);
            index.apply_stored(w, &b, None, &mut map).expect("store");
            by_stripe[stripe] = Some((shard, h, b[0].seq_hash));
            assert!(!index.is_empty());
            assert_eq!(
                index.root_nonempty[stripe].load(Ordering::Acquire),
                ROOT_NONEMPTY_SEQ + (1u64 << (shard % ROOT_STRIPE_BITS))
            );
        }
    }
    assert!(
        by_stripe.iter().all(Option::is_some),
        "root sharding missed stripes: {:?}",
        by_stripe
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.is_none().then_some(i))
            .collect::<Vec<_>>()
    );
    assert_eq!(index.debug_blocks().len(), ROOT_NONEMPTY_WORDS);

    let entries: Vec<_> = by_stripe.into_iter().flatten().collect();
    for (i, &(shard, h, seq)) in entries.iter().enumerate() {
        assert_eq!(scores(&index, &[h]), vec![(w, 1)]);
        index.apply_removed(w, &[seq], &mut map);
        assert_eq!(
            index.root_nonempty[shard / ROOT_STRIPE_BITS].load(Ordering::Acquire),
            ROOT_NONEMPTY_SEQ
        );
        if i + 1 < entries.len() {
            assert!(!index.is_empty());
        }
    }
    assert!(index.is_empty());
    assert!(index.debug_blocks().is_empty());

    let w2 = index.intern_worker("w2").expect("id");
    let mut map2 = ChainBlockMap::default();
    let merged: Vec<ContentHash> = (0..6).map(|p| content(99_001, p)).collect();
    let merged_blocks = blocks_of(&merged);
    index
        .apply_stored(w, &merged_blocks[..3], None, &mut map)
        .expect("head");
    index
        .apply_stored(w2, &merged_blocks[..3], None, &mut map2)
        .expect("shared head");
    index
        .apply_stored(
            w,
            &merged_blocks[3..],
            Some(merged_blocks[2].seq_hash),
            &mut map,
        )
        .expect("tail");
    index.apply_removed(
        w2,
        &merged_blocks[..3]
            .iter()
            .map(|b| b.seq_hash)
            .collect::<Vec<_>>(),
        &mut map2,
    );
    assert_eq!(index.debug_mergeable(), (1, 3));
}

#[test]
fn inline_root_slot_promotes_and_preserves_recycled_generation() {
    let index = ChainIndex::with_max_workers(8);
    let empty_arena = index.stats().arena_bytes;
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();

    let seed_blocks = blocks_of(&[content(20_000, 0)]);
    index
        .apply_stored(w, &seed_blocks, None, &mut map)
        .expect("seed");
    index.apply_removed(w, &[seed_blocks[0].seq_hash], &mut map);
    assert!(index.is_empty());

    let h1 = content(20_001, 0);
    let shard = index.root_for(h1.0);
    let root_id = ROOT_TAG | shard;
    let mut found_h2 = None;
    for attempt in 0..10_000u64 {
        let stream = 20_002 + attempt;
        let candidate = content(stream, 0);
        if index.root_for(candidate.0) == shard {
            found_h2 = Some((stream + 1, candidate));
            break;
        }
    }
    assert!(
        found_h2.is_some(),
        "root sharding did not find a second head for shard {shard} within 10_000 attempts"
    );
    let (probe, h2) = found_h2.expect("second head in shard");

    let b1 = blocks_of(&[h1, content(20_001, 1)]);
    index.apply_stored(w, &b1, None, &mut map).expect("store 1");
    let run1 = map.get(b1[0].seq_hash).expect("placed").run;
    assert_eq!(run1, 1);
    assert_eq!(index.slab.run(run1).generation(), 1);
    let slot = &index.roots[shard as usize];
    assert_eq!(slot.run.run.children.load(Ordering::Relaxed), NONE);
    assert_ne!(slot.run.single_key.load(Ordering::Relaxed), 0);
    assert_eq!(index.head_entry(h1.0), Some((run1, 1)));
    assert_eq!(index.head_entry(h2.0), None);

    let (root_window, _) = slot.run.run.snapshot_full(&slot.writer.0);
    assert!(matches!(
        index.plan_root_or_child(root_id, &root_window, 0, h1.0),
        Plan::Descend(r, 1) if r == run1
    ));
    assert!(matches!(
        index.plan_root_or_child(root_id, &root_window, 0, h2.0),
        Plan::Lock
    ));
    let (child_run, child_writer) = index.slab.run_and_writer(run1);
    let (child_window, _) = child_run.snapshot_full(child_writer);
    assert!(matches!(
        index.plan_root_or_child(run1, &child_window, 2, h1.0),
        Plan::Lock
    ));

    {
        let meta = slot.writer.0.meta.lock();
        let mut pending = PendingRuns::Empty;
        let before_alloc = index.stats().runs_allocated;
        let Ok(found) = index.store_at(w, root_id, &meta, 0, &b1, 0, None, &mut pending) else {
            panic!("existing inline child");
        };
        assert_eq!(found, Some((run1, 1)));
        assert_eq!(index.stats().runs_allocated, before_alloc);
        assert_eq!(slot.run.run.children.load(Ordering::Relaxed), NONE);
        index.unlink_child(root_id, &slot.run.run, &slot.writer.0, 999);
        assert_eq!(index.head_entry(h1.0), Some((run1, 1)));
    }

    let mut found_other = None;
    for attempt in 0..10_000u64 {
        let stream = probe + 100 + attempt;
        let candidate = content(stream, 0);
        if index.root_for(candidate.0) != shard {
            found_other = Some((stream, candidate));
            break;
        }
    }
    assert!(
        found_other.is_some(),
        "root sharding did not find a head outside shard {shard} within 10_000 attempts"
    );
    let (other_stream, h_other) = found_other.expect("head outside shard");
    let other_blocks = blocks_of(&[h_other, content(other_stream, 1)]);
    index
        .apply_stored(w, &other_blocks, None, &mut map)
        .expect("recycle pair and run");
    index.apply_removed(
        w,
        &[other_blocks[0].seq_hash, other_blocks[1].seq_hash],
        &mut map,
    );

    let b2 = blocks_of(&[h2, content(probe, 1)]);
    let before_ver = slot.run.run.version.load(Ordering::Relaxed);
    let before_free = index.stats().runs_free;
    let saved_next = index.arena.next.load(Ordering::Relaxed);
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    assert!(matches!(
        index.apply_stored(w, &b2, None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 0 })
    ));
    index.arena.next.store(saved_next, Ordering::Relaxed);
    assert_eq!(slot.run.run.version.load(Ordering::Relaxed), before_ver + 2);
    assert_eq!(slot.run.run.children.load(Ordering::Relaxed), NONE);
    assert_eq!(index.head_entry(h1.0), Some((run1, 1)));
    assert_eq!(index.head_entry(h2.0), None);
    let after_cap = index.stats();
    assert_eq!(after_cap.runs_live, 1);
    assert_eq!(after_cap.runs_free, before_free);

    index.apply_stored(w, &b2, None, &mut map).expect("promote");
    let run2 = map.get(b2[0].seq_hash).expect("placed 2").run;
    assert_ne!(slot.run.run.children.load(Ordering::Relaxed), NONE);
    assert_eq!(slot.run.single_key.load(Ordering::Relaxed), 0);
    assert_eq!(slot.run.single_val.load(Ordering::Relaxed), 0);
    assert_eq!(index.head_entry(h1.0), Some((run1, 1)));
    assert_eq!(
        index.head_entry(h2.0),
        Some((run2, index.slab.run(run2).generation()))
    );
    let (promoted_window, _) = slot.run.run.snapshot_full(&slot.writer.0);
    assert!(matches!(
        index.plan_root_or_child(root_id, &promoted_window, 0, h1.0),
        Plan::Descend(r, 1) if r == run1
    ));
    assert!(matches!(
        index.plan_root_or_child(root_id, &promoted_window, 0, content(probe + 1, 0).0),
        Plan::InsertAt(0)
    ));
    assert_eq!(scores(&index, &[h1, b1[1].content_hash]), vec![(w, 2)]);
    assert_eq!(scores(&index, &[h2, b2[1].content_hash]), vec![(w, 2)]);
    assert_eq!(index.debug_blocks().len(), 4);

    index.apply_removed(w, &[b1[0].seq_hash, b1[1].seq_hash], &mut map);
    assert!(!index.is_empty());
    assert_eq!(index.head_entry(h1.0), None);
    assert_eq!(
        index.head_entry(h2.0),
        Some((run2, index.slab.run(run2).generation()))
    );
    index.apply_removed(w, &[b2[0].seq_hash, b2[1].seq_hash], &mut map);
    assert!(index.is_empty());
    assert_eq!(slot.run.run.children.load(Ordering::Relaxed), NONE);
    let after = index.stats();
    assert_eq!(after.arena_bytes - after.arena_free_bytes, empty_arena);

    let mut steady_arena = None;
    for cycle in 0..8u64 {
        let mut c1 = vec![h1];
        let mut c2 = vec![h2];
        for pos in 1..8 {
            c1.push(content(30_000 + cycle * 2, pos));
            c2.push(content(30_001 + cycle * 2, pos));
        }
        let ext1 = blocks_of(&c1);
        let ext2 = blocks_of(&c2);
        index
            .apply_stored(w, &ext1[..4], None, &mut map)
            .expect("cycle store 1");
        index
            .apply_stored(w, &ext2[..4], None, &mut map)
            .expect("cycle store 2");
        assert_ne!(slot.run.run.children.load(Ordering::Relaxed), NONE);
        let before_append = index.stats().arena_bytes;
        index
            .apply_stored(w, &ext1[4..8], Some(ext1[3].seq_hash), &mut map)
            .expect("cycle append 1");
        index
            .apply_stored(w, &ext2[4..8], Some(ext2[3].seq_hash), &mut map)
            .expect("cycle append 2");
        assert_eq!(index.stats().arena_bytes, before_append);
        assert_eq!(scores(&index, &c1), vec![(w, 8)]);
        assert_eq!(scores(&index, &c2), vec![(w, 8)]);

        index.apply_cleared(w, &mut map);
        assert!(index.is_empty());
        assert_eq!(slot.run.run.children.load(Ordering::Relaxed), NONE);
        let cleared = index.stats();
        assert_eq!(cleared.runs_live, 0);
        assert_eq!(cleared.blocks_live, 0);
        assert_eq!(cleared.arena_bytes - cleared.arena_free_bytes, empty_arena);
        if let Some(expected) = steady_arena {
            assert_eq!(cleared.arena_bytes, expected);
        } else {
            steady_arena = Some(cleared.arena_bytes);
        }
    }
}

#[test]
fn is_empty_never_tears_across_stripes_when_nonempty() {
    use std::{
        sync::{atomic::AtomicBool, Barrier},
        thread,
    };

    let index = ChainIndex::with_max_workers(4);
    let w = index.intern_worker("w").expect("id");
    let last_stripe = ROOT_NONEMPTY_WORDS - 1;
    let mut h_first = None;
    let mut h_last = None;
    for attempt in 0..10_000u64 {
        if h_first.is_some() && h_last.is_some() {
            break;
        }
        let h = content(70_000 + attempt, 0);
        let stripe = index.root_for(h.0) as usize / ROOT_STRIPE_BITS;
        if stripe == 0 && h_first.is_none() {
            h_first = Some(h);
        } else if stripe == last_stripe && h_last.is_none() {
            h_last = Some(h);
        }
    }
    assert!(
        h_first.is_some() && h_last.is_some(),
        "root sharding missed stripes: 0={}, {last_stripe}={}",
        h_first.is_some(),
        h_last.is_some()
    );
    let b_first = blocks_of(&[h_first.expect("stripe 0")]);
    let b_last = blocks_of(&[h_last.expect("last stripe")]);

    let mut map = ChainBlockMap::default();
    index
        .apply_stored(w, &b_last, None, &mut map)
        .expect("seed last");
    let rounds = if cfg!(miri) { 32u64 } else { 4_000u64 };
    let start = Barrier::new(2);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            start.wait();
            for _ in 0..rounds {
                index
                    .apply_stored(w, &b_first, None, &mut map)
                    .expect("store first");
                index.apply_removed(w, &[b_last[0].seq_hash], &mut map);
                index
                    .apply_stored(w, &b_last, None, &mut map)
                    .expect("store last");
                index.apply_removed(w, &[b_first[0].seq_hash], &mut map);
            }
            done.store(true, Ordering::Release);
        });
        start.wait();
        loop {
            assert!(!index.is_empty(), "is_empty() tore across stripes");
            if done.load(Ordering::Acquire) || writer.is_finished() {
                break;
            }
        }
        writer.join().expect("writer");
    });

    index.apply_removed(w, &[b_last[0].seq_hash], &mut map);
    assert!(index.is_empty());
    assert_eq!(
        index.root_nonempty[0].load(Ordering::Acquire),
        rounds << ROOT_STRIPE_BITS
    );
    assert_eq!(
        index.root_nonempty[last_stripe].load(Ordering::Acquire),
        (rounds + 1) << ROOT_STRIPE_BITS
    );
}

mod arena_and_slab_invariants;
mod internal_invariants;
mod removal_and_hop_tests;
mod second_names_tests;

#[test]
fn table_find_and_table_take_probe_past_in_flight_claim_slot() {
    let arena = WordArena::new();
    let table = arena.alloc_table(4).expect("4-slot table");
    let words = arena.words(table + 2, 8);
    let k1 = 0x101u64;
    let k2 = 0x201u64;
    words[2].store(k1, Ordering::Release);
    assert!(matches!(
        arena.table_claim(table, k2, 70, 3),
        Claim::Inserted
    ));
    assert_eq!(arena.table_find(table, k2), Some((70, 3)));
    assert_eq!(arena.table_find(table, k1), None);
    assert_eq!(arena.table_find(table, 0x301), None);
    assert_eq!(arena.table_find(table, 0x400), None);

    let probes_before = arena.take_probes.load(Ordering::Relaxed);
    let scans_before = arena.take_scans.load(Ordering::Relaxed);
    assert_eq!(arena.table_take(table, k2, 70), 0);
    assert_eq!(arena.take_scans.load(Ordering::Relaxed) - scans_before, 0);
    assert_eq!(arena.take_probes.load(Ordering::Relaxed) - probes_before, 2);
    assert_eq!(arena.table_find(table, k2), None);

    let probes_before = arena.take_probes.load(Ordering::Relaxed);
    let scans_before = arena.take_scans.load(Ordering::Relaxed);
    assert_eq!(arena.table_take(table, 0x400, 99), 0);
    assert_eq!(arena.take_probes.load(Ordering::Relaxed) - probes_before, 1);
    assert_eq!(arena.take_scans.load(Ordering::Relaxed) - scans_before, 1);

    let wrapped = arena.alloc_table(4).expect("wrapped 4-slot table");
    let wwords = arena.words(wrapped + 2, 8);
    let wk1 = 0x103u64;
    let wk2 = 0x203u64;
    wwords[6].store(wk1, Ordering::Release);
    assert!(matches!(
        arena.table_claim(wrapped, wk2, 80, 5),
        Claim::Inserted
    ));
    assert_eq!(wwords[0].load(Ordering::Acquire), wk2);
    assert_eq!(arena.table_find(wrapped, wk2), Some((80, 5)));
    let probes_before = arena.take_probes.load(Ordering::Relaxed);
    let scans_before = arena.take_scans.load(Ordering::Relaxed);
    assert_eq!(arena.table_take(wrapped, wk2, 80), 0);
    assert_eq!(arena.take_scans.load(Ordering::Relaxed) - scans_before, 0);
    assert_eq!(arena.take_probes.load(Ordering::Relaxed) - probes_before, 2);

    let full = arena.alloc_table(4).expect("full 4-slot table");
    assert!(matches!(
        arena.table_claim(full, 0x100, 90, 1),
        Claim::Inserted
    ));
    assert!(matches!(
        arena.table_claim(full, 0x101, 91, 1),
        Claim::Inserted
    ));
    assert_eq!(arena.table_take(full, 0x100, 90), 1);
    assert_eq!(arena.table_take(full, 0x101, 91), 0);
    let fwords = arena.words(full + 2, 8);
    fwords[4].store(0x102, Ordering::Release);
    fwords[6].store(0x103, Ordering::Release);
    assert_eq!(arena.table_find(full, 0x900), None);
    assert_eq!(arena.table_find(full, 0x902), None);
    assert_eq!(arena.table_take(full, 0x902, 999), 0);
}

#[test]
fn table_take_fallback_scan_removes_live_entry_at_slot_zero() {
    let arena = WordArena::new();
    let table = arena.alloc_table(4).expect("4-slot table");
    let words = arena.words(table + 2, 8);
    let key = 0x100u64;
    assert!(matches!(
        arena.table_claim(table, key, 70, 3),
        Claim::Inserted
    ));
    assert_eq!(words[0].load(Ordering::Acquire), key);
    assert_eq!(words[1].load(Ordering::Acquire), 70 | (3u64 << 32));
    assert_eq!(arena.table_live(table), 1);

    let probes_before = arena.take_probes.load(Ordering::Relaxed);
    let scans_before = arena.take_scans.load(Ordering::Relaxed);
    assert_eq!(arena.table_take(table, 0x201, 70), 0);
    assert_eq!(arena.take_probes.load(Ordering::Relaxed) - probes_before, 1);
    assert_eq!(arena.take_scans.load(Ordering::Relaxed) - scans_before, 1);
    assert_eq!(words[1].load(Ordering::Acquire), TOMB);
    assert_eq!(arena.table_live(table), 0);
    assert_eq!(arena.table_find(table, key), None);
}

#[test]
fn lookups_find_committed_child_past_in_flight_claim_slot() {
    let index = ChainIndex::with_max_workers(8);
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let (mut map1, mut map2) = (ChainBlockMap::default(), ChainBlockMap::default());
    let parent = content(80, 0);
    index
        .apply_stored(w1, &blocks_of(&[parent]), None, &mut map1)
        .expect("parent w1");
    index
        .apply_stored(w2, &blocks_of(&[parent]), None, &mut map2)
        .expect("parent w2");

    let mut next_stream = 1_000u64;
    let mut pick_child = |slot: usize| -> ContentHash {
        loop {
            let candidate = content(next_stream, 0);
            next_stream += 1;
            if (index.child_key(1, candidate.0) as usize & 7) == slot {
                return candidate;
            }
        }
    };
    for slot in 0..5 {
        let child = pick_child(slot);
        index
            .apply_stored(w1, &blocks_of(&[parent, child]), None, &mut map1)
            .expect("seed child");
    }
    let (parent_run, _) = index.head_entry(parent.0).expect("parent run");
    let table = index.slab.run(parent_run).children.load(Ordering::Acquire);
    assert_eq!(index.arena.table_slots(table), 8);

    let in_flight = pick_child(5);
    let target = pick_child(5);
    let in_flight_key = index.child_key(1, in_flight.0);
    let target_key = index.child_key(1, target.0);
    assert_ne!(in_flight_key, target_key);
    let words = index.arena.words(table + 2, 16);
    assert_eq!(words[10].load(Ordering::Acquire), 0);
    assert_eq!(words[12].load(Ordering::Acquire), 0);
    words[10].store(in_flight_key, Ordering::Release);

    index
        .apply_stored(w1, &blocks_of(&[parent, target]), None, &mut map1)
        .expect("store colliding target");
    assert_eq!(words[12].load(Ordering::Acquire), target_key);

    let query = [parent, target];
    assert_eq!(scores(&index, &query), vec![(w1, 2), (w2, 1)]);
    let mut scored = Vec::new();
    index.score_into(&query, |h| h.0, false, |w, s| scored.push((w, s)));
    scored.sort_unstable();
    assert_eq!(scored, vec![(w1, 2), (w2, 1)]);
    let mut kept = Vec::new();
    index.deepest_into(&query, |h| h.0, &[u64::MAX], 1, |_| 0, &mut kept);
    assert_eq!(kept, vec![(w1, 2)]);

    let mut pick_root = |shard: u32, slot: usize| -> ContentHash {
        loop {
            let candidate = content(next_stream, 0);
            next_stream += 1;
            let (root_id, key) = index.root_for_key(candidate.0);
            if root_id == shard && (key as usize & 7) == slot {
                return candidate;
            }
        }
    };
    let target_shard = (index.root_for(parent.0) + 1) % ROOT_SHARDS;
    for slot in 0..5 {
        let root_block = pick_root(target_shard, slot);
        index
            .apply_stored(w1, &blocks_of(&[root_block]), None, &mut map1)
            .expect("seed root");
    }
    let root_run = &index.roots[target_shard as usize].run.run;
    let root_table = root_run.children.load(Ordering::Acquire);
    assert_eq!(index.arena.table_slots(root_table), 8);
    let root_in_flight = pick_root(target_shard, 5);
    let root_target = pick_root(target_shard, 5);
    let root_in_flight_key = index.root_for_key(root_in_flight.0).1;
    let root_target_key = index.root_for_key(root_target.0).1;
    assert_ne!(root_in_flight_key, root_target_key);
    let rwords = index.arena.words(root_table + 2, 16);
    assert_eq!(rwords[10].load(Ordering::Acquire), 0);
    assert_eq!(rwords[12].load(Ordering::Acquire), 0);
    rwords[10].store(root_in_flight_key, Ordering::Release);

    index
        .apply_stored(w1, &blocks_of(&[root_target]), None, &mut map1)
        .expect("store colliding root target");
    assert_eq!(root_run.children.load(Ordering::Acquire), root_table);
    assert_eq!(rwords[12].load(Ordering::Acquire), root_target_key);
    assert_eq!(scores(&index, &[root_target]), vec![(w1, 1)]);
    let mut kept = Vec::new();
    index.deepest_into(&[root_target], |h| h.0, &[u64::MAX], 1, |_| 0, &mut kept);
    assert_eq!(kept, vec![(w1, 1)]);
}

#[test]
fn concurrent_colliding_child_inserts_and_lookups_stay_linearizable() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize},
        Barrier,
    };

    const WRITERS: usize = 4;
    const READERS: usize = 2;
    const PER_WRITER: usize = 64;

    let index = Arc::new(ChainIndex::with_max_workers(8));
    let parent = content(81, 0);
    let mut workers = Vec::with_capacity(WRITERS);
    let mut maps = Vec::with_capacity(WRITERS);
    for t in 0..WRITERS {
        let w = index.intern_worker(&format!("w{t}")).expect("worker");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(w, &blocks_of(&[parent]), None, &mut map)
            .expect("parent");
        workers.push(w);
        maps.push(map);
    }

    let mut next_stream = 50_000u64;
    let mut per_writer_chains: Vec<Vec<[ContentHash; 2]>> = Vec::with_capacity(WRITERS);
    for _ in 0..WRITERS {
        let mut chains = Vec::with_capacity(PER_WRITER);
        while chains.len() < PER_WRITER {
            let candidate = content(next_stream, 0);
            next_stream += 1;
            if (index.child_key(1, candidate.0) as usize & 31) == 0 {
                chains.push([parent, candidate]);
            }
        }
        per_writer_chains.push(chains);
    }

    let chains = Arc::new(per_writer_chains);
    let published: Arc<Vec<AtomicUsize>> =
        Arc::new((0..WRITERS).map(|_| AtomicUsize::new(0)).collect());
    let writers_done = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(WRITERS + READERS));

    let mut handles = Vec::with_capacity(WRITERS);
    for (t, (w, mut map)) in workers.iter().copied().zip(maps).enumerate() {
        let index = Arc::clone(&index);
        let chains = Arc::clone(&chains);
        let published = Arc::clone(&published);
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            let mut kept = Vec::new();
            for (i, chain) in chains[t].iter().enumerate() {
                index
                    .apply_stored(w, &blocks_of(chain), None, &mut map)
                    .expect("store colliding child");
                published[t].store(i + 1, Ordering::Release);
                let mut found = None;
                index.score_into(
                    chain,
                    |h| h.0,
                    false,
                    |worker, score| {
                        if worker == w {
                            found = Some(score);
                        }
                    },
                );
                assert_eq!(found, Some(2), "writer {t} missed committed child {i}");
                index.deepest_into(chain, |h| h.0, &[1u64 << w], 1, |_| 0, &mut kept);
                assert_eq!(kept, vec![(w, 2)], "writer {t} deepest missed child {i}");
            }
        }));
    }

    let mut reader_handles = Vec::with_capacity(READERS);
    for _ in 0..READERS {
        let index = Arc::clone(&index);
        let chains = Arc::clone(&chains);
        let published = Arc::clone(&published);
        let writers_done = Arc::clone(&writers_done);
        let start = Arc::clone(&start);
        let workers = workers.clone();
        reader_handles.push(std::thread::spawn(move || {
            start.wait();
            let mut kept = Vec::new();
            loop {
                let done = writers_done.load(Ordering::Acquire);
                for (t, &w) in workers.iter().enumerate() {
                    let count = published[t].load(Ordering::Acquire);
                    let from = if done { 0 } else { count.saturating_sub(4) };
                    for (offset, chain) in chains[t][from..count].iter().enumerate() {
                        let i = from + offset;
                        let mut found = None;
                        index.score_into(
                            chain,
                            |h| h.0,
                            false,
                            |worker, score| {
                                if worker == w {
                                    found = Some(score);
                                }
                            },
                        );
                        assert_eq!(found, Some(2), "reader missed committed child ({t}, {i})");
                        index.deepest_into(chain, |h| h.0, &[1u64 << w], 1, |_| 0, &mut kept);
                        assert_eq!(
                            kept,
                            vec![(w, 2)],
                            "reader deepest missed committed child ({t}, {i})"
                        );
                    }
                }
                if done {
                    break;
                }
            }
        }));
    }

    let mut results: Vec<std::thread::Result<()>> = handles
        .into_iter()
        .map(std::thread::JoinHandle::join)
        .collect();
    writers_done.store(true, Ordering::Release);
    results.extend(
        reader_handles
            .into_iter()
            .map(std::thread::JoinHandle::join),
    );
    if let Some(Err(panic)) = results.into_iter().find(Result::is_err) {
        std::panic::resume_unwind(panic);
    }
}

#[test]
fn plan_child_does_not_touch_slab_before_confirm_on_recycled_table() {
    let index = ChainIndex::with_max_workers(8);
    let table = index.arena.alloc_table(4).expect("4-slot table");
    index.arena.free_table(table);
    let reused = index.arena.alloc_forwards(4).expect("reused forwards");
    assert_eq!(reused, table);

    let pick_head = |slot: usize| -> (u64, u64) {
        (0u64..)
            .map(|h| (h, index.child_key(1, h)))
            .find(|&(_, k)| (k as usize & 3) == slot)
            .expect("matching slot")
    };
    let (head_oob, key_oob) = pick_head(0);
    let (head_unalloc, key_unalloc) = pick_head(1);
    let (head_miss, _) = pick_head(2);

    let out_of_bounds = (RUN_DIR * RUN_CHUNK) as u32;
    let unallocated = 1u32 << 20;
    assert!(index.arena.forwards_push(
        reused,
        key_oob as u32,
        (key_oob >> 32) as u32,
        out_of_bounds,
    ));
    assert!(index.arena.forwards_push(
        reused,
        key_unalloc as u32,
        (key_unalloc >> 32) as u32,
        unallocated,
    ));

    let window = Window {
        block: NONE,
        base: 0,
        engine: NONE,
        len: 1,
        children: table,
        partials: NONE,
        forwards: NONE,
    };
    let slab_bytes_before = index.slab.chunk_bytes();
    assert!(matches!(
        index.plan_child(&window, 1, head_oob),
        Plan::Descend(child, 0) if child == out_of_bounds
    ));
    assert_eq!(index.slab.chunk_bytes(), slab_bytes_before);

    assert!(matches!(
        index.plan_child(&window, 1, head_unalloc),
        Plan::Descend(child, 0) if child == unallocated
    ));
    assert_eq!(index.slab.chunk_bytes(), slab_bytes_before);

    assert!(matches!(
        index.plan_child(&window, 1, head_miss),
        Plan::InsertAt(1)
    ));
    assert!(matches!(
        index.plan_child(
            &Window {
                children: NONE,
                ..window
            },
            1,
            head_miss,
        ),
        Plan::Lock
    ));
}

mod adversarial_fuzzer_tests;
mod interleaving_tests;
mod link_child_compaction_tests;
