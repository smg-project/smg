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

/// The arena takes memory from the process allocator a whole chunk at a time and keeps it: at a
/// chunk boundary one more small array moves the bytes held by a chunk while the bytes handed
/// out move by the array. An index whose arena sits near a boundary therefore holds one of two
/// amounts a chunk apart for the same blocks, which `arena_chunk_bytes` names beside
/// `arena_bytes`: nothing before the first array (the reserved word 0 is handed out, no chunk is
/// held), then the handed-out words rounded up to whole chunks.
#[test]
fn the_arena_holds_whole_chunks_and_keeps_them() {
    const CHUNK_BYTES: usize = WORD_CHUNK * size_of::<AtomicU64>();
    // Two header words and a 16-word class array: the 18 words of one small hash array.
    const ARRAY_WORDS: usize = 16 + 2;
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
    // A freed array goes to a free list, never back to the allocator: the chunks stay.
    let last = arena.used() as u32 - ARRAY_WORDS as u32 + 2;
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
    // Re-storing the missing block after its parent heals the hole.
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

/// A chain stored as four blocks and grown one block at a time to twelve, the shape of a short
/// prompt with its decode, ends with its hashes in a 12-word class: the one reallocation at the
/// ninth block asks for eleven words and gets twelve, not sixteen.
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
    let run = index.slab.run(at.run);
    assert_eq!(run.len(), 12, "one run");
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        run.engine.load(Ordering::Relaxed),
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
        "the largest class two words short of a chunk"
    );
    assert!(
        !arena.array_fits(917_505),
        "the next class is a whole chunk, with no room for the header"
    );
    assert!(arena.array_fits(capacity_for(815_559)));
    assert!(!arena.array_fits(capacity_for(815_560)));
}

/// A child table of 8 slots or more takes live children only up to the three-quarters load it
/// is built at: a run whose children reach a power of two from 8 up has grown its table first,
/// so a lookup of a child it does not hold ends at an empty slot.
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

/// Removals and stores at a steady child count leave tombstones that a claim never takes
/// back: the table is rebuilt from its live entries before its claimed slots pass seven
/// eighths of it, so a lookup of a child it does not hold still ends at an empty slot.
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

/// Sharding position 0 across `ROOT_SHARDS` roots lets the index hold far more distinct first
/// blocks than fit in a single child table, and `is_empty` tracks transitions across all shards.
#[test]
fn root_shards_hold_beyond_a_single_child_table_cap() {
    let mut index = ChainIndex::with_max_workers(8);
    // 64-word cap -> largest_table_slots() = 16 -> 12 live children per table.
    index.lower_arena_cap(64);
    assert_eq!(index.arena.largest_table_slots(), 16);
    assert!(index.is_empty());

    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    let mut stored = Vec::new();
    let mut per_shard = [0usize; ROOT_SHARDS as usize];
    // 200 distinct roots is >16x a single table's 12-child limit; cap per-shard occupancy at 8
    // so the test stays deterministic under every random `child_key_xor`.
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

/// With the arena's cap lowered to 64 words a run's child table stops at 16 slots and takes
/// twelve live children, three-quarters of it: a chain of two blocks and twelve more sharing
/// its first block fit under it (the first chain's second block is the run's own, the others
/// its children), the next such store is declined and counted, the thirteen still score, and
/// another run takes children as before. Two children gone, two more fit; the refusal after
/// them finds an eighth of the table tombstoned and rebuilds it at its size.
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

/// A store declined at a run's cap keeps what the walk placed before the block that would pass
/// it: a second worker storing a chain under a run at the cap is a holder of the block it
/// matched there, in the index and in its lane map (so its later removal works), and the error
/// says how many leading blocks were placed.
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

/// With the cap at 64 words the longest hash array is 56 words: a chain of 57 blocks is
/// declined whole, a chain of 50 is stored and grows in place to 56, and the block that would
/// move it to a 64-word array is declined, the chain keeping its 56.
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
    // Unlinking every other branch tombstones its slot; the rest stay findable.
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

/// Child hashes that differ only above their low 32 bits share every low bit of the unkeyed
/// mix, so they would share one home slot of a child table and lie in one probe run. Under
/// each of a fixed set of index key words, the keyed mix spreads them over the table, and
/// every one stays findable.
#[test]
fn a_child_home_slot_does_not_follow_from_its_hash_alone() {
    let firsts: Vec<ContentHash> = (1..=512u64)
        .map(|i| ContentHash(0x5EED_0000_1234_5678 ^ (i << 32)))
        .collect();
    // The key words are drawn by splitmix64 from a fixed seed, so every run reads the same.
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
    // Hang the remaining 511 children off one non-root run (`firsts[0]` stays inside the parent
    // run, so the other 511 branch at offset 1) so they land in a single 1,024-slot child table,
    // exercising the full low 10-bit spread of `child_key`.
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

/// Each index draws its own key word when it is made, so two indexes made one after the
/// other hold different words.
#[test]
fn two_new_indexes_hold_different_key_words() {
    let first = ChainIndex::with_max_workers(8);
    let second = ChainIndex::with_max_workers(8);
    assert_ne!(first.child_key_xor, second.child_key_xor);
}

/// A run with thousands of children, every one of them unlinked in turn: each unlink lands on
/// its child's slot by the child's key (its offset under the run and its first hash) in a few
/// probes and never falls back to the scan of the whole table.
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

/// The other derivation of a child's key: a split moves the children past its cut to the suffix,
/// keyed by their offset under it. Unlinking them from the suffix lands by probe as well; a key
/// the split and the unlink derived differently would show here as the scan being taken.
#[test]
fn a_child_moved_to_a_suffix_by_a_split_is_unlinked_by_probe_too() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let prompt: Vec<ContentHash> = (0..4).map(|p| content(7, p)).collect();
    index
        .apply_stored(w, &blocks_of(&prompt), None, &mut map)
        .expect("prompt");
    // Children at offset 3 of the four-block run: chains that leave it after its third block.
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
    // A hole at the second block splits the run at offset 2: the children hang off offset 1 of
    // the suffix now, and the suffix is the prefix's one child.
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
    // v evicts its tail twice: a cutoff, not a split.
    for keep in [30usize, 12] {
        let gone: Vec<SequenceHash> = blocks[keep..].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(v, &gone, &mut mv);
        reference.apply_removed(v, &gone);
        assert_eq!(scores(&index, &held), vec![(w, 40), (v, keep as u32)]);
        assert_eq!(index.stats().runs_live, 1, "tail eviction to {keep}");
        assert_eq!(index.worker_block_count(v), keep);
        assert_eq!(index.entry_count(), 40);
    }
    // A decode extends v back to the end of the run: full holder again, still one run.
    index
        .apply_stored(v, &blocks[12..], Some(blocks[11].seq_hash), &mut mv)
        .expect("regrow");
    reference
        .apply_stored(v, &blocks[12..], Some(blocks[11].seq_hash))
        .expect("ref regrow");
    assert_eq!(scores(&index, &held), vec![(w, 40), (v, 40)]);
    assert_eq!(index.stats().runs_live, 1);
    assert_eq!(index.debug_blocks(), reference.blocks());
    // w evicts everything, v keeps a prefix: the run survives with one partial holder.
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
    // The longest holder stores first (a full prefill); every shorter prefix then joins as a
    // partial holder, the way evictions and cache hits shape a shared prompt.
    for step in (0..64usize).rev() {
        index
            .apply_stored(step as u32, &blocks[..=step], None, &mut maps[step])
            .expect("store");
        reference
            .apply_stored(step as u32, &blocks[..=step], None)
            .expect("ref");
    }
    // A divergence never splits, but more than `PARTIAL_CAP` prefix holders on one run do,
    // at their median cutoff: 64 prefixes of one chain end up in a few runs with the longer
    // holders whole on the prefixes, never in one run per holder.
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
    // A hole in the longest holder's prefix still splits, and only for it.
    index.apply_removed(63, &[blocks[40].seq_hash], &mut maps[63]);
    reference.apply_removed(63, &[blocks[40].seq_hash]);
    assert_eq!(scores(&index, &held)[63], (63, 40));
    assert!(index.stats().runs_live >= runs);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

/// A lock-free reader may still hold a table id whose words were recycled and rewritten by
/// the time it reads them; the version check discards the read, so the read itself must only
/// return garbage, never panic. Rewrites the headers a recycled slot could carry: a child
/// table that became a forwards table of another size, and a partial table whose used count
/// outgrew its slots.
#[test]
fn stale_table_headers_are_read_without_panicking() {
    let arena = WordArena::new();
    let child_table = arena.alloc_table(MIN_TABLE_SLOTS).expect("room");
    arena.table_put(child_table, 0xabcd, 7, 1);
    let partial_table = arena.alloc_partials(MIN_TABLE_SLOTS).expect("room");
    arena.partial_put(partial_table, 3, 5);
    let forwards_table = arena.alloc_forwards(MIN_TABLE_SLOTS).expect("room");
    arena.forwards_push(forwards_table, 4, 9, 2);
    // Garbage of every shape a recycled header might show: zero, not a power of two, huge.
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
    // A whole walk over an index keeps working after the headers it reads are rewritten.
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

/// The gateway's parent-missing fallback: a worker holds b0..b3, evicts b2 and b3, the
/// engine extends after b3 but the parent is unknown, so b4 and b5 are stored without a
/// parent and land at positions 0 and 1 under the hashes of positions 4 and 5; when the
/// engine then announces the whole chain, each hash is held at one place only, the old
/// memberships are released, the counts read six blocks, a query for the mislaid pair
/// scores nothing, and a worker interned later into the freed id inherits nothing.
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
    // The fallback: b4 and b5 with no parent, so at positions 0 and 1.
    index
        .apply_stored(w, &blocks[4..], None, &mut map)
        .expect("fallback");
    reference
        .apply_stored(w, &blocks[4..], None)
        .expect("ref fallback");
    assert_eq!(scores(&index, &chain[4..]), vec![(w, 2)]);
    assert_eq!(index.worker_block_count(w), 4);
    // The engine announces the chain whole.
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
    // The id is freed and reused: nothing is inherited.
    index.remove_worker(w, map);
    assert!(index.is_empty());
    let v = index.intern_worker("v").expect("id");
    assert_eq!(v, w);
    assert_eq!(scores(&index, &chain), vec![]);
    assert_eq!(index.worker_block_count(v), 0);
}

/// A worker that stores its chain again beside another worker's fork off it re-stores every
/// block at the same place: nothing moves, nothing is released.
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
    // a re-stores the whole chain and then a tail after its own parent.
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

/// A split by another lane can land between a store's placement, recorded under the run's
/// lock, and its lane-map write. The write then meets a recorded place that forwards to the
/// suffix, exactly as the map's old entry for the block does: not a move, nothing released.
/// Driven through the write phase directly, with the placement recorded before the split
/// (a hole another holder opens; a divergence hangs a child and splits nothing).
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
    // b drops block 1: a hole, the run is split at 2. a's map keeps its entries in the
    // original run's coordinates, forwarded to the suffix that holds blocks 2..8 now.
    index.apply_removed(b, &[blocks[1].seq_hash], &mut mb);
    let (suffix, _) = index
        .resolve(BlockRef {
            run: first.run,
            offset: 2,
        })
        .expect("forwarded");
    assert_ne!(suffix.run, first.run);
    assert_eq!(suffix.offset, 0);
    // What a's re-store of the chain records at this point: blocks 0..2 in the prefix,
    // blocks 2..8 in the suffix.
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
    // Before the write lands, b drops block 4: the suffix is split at 3.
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
    index.write_placements(a, &blocks, pending, &mut ma);
    assert_eq!(index.stats().moved_hashes, 0);
    assert_eq!(index.worker_block_count(a), 8);
    assert_eq!(ma.len(), 8);
    assert_eq!(scores(&index, &chain), vec![(a, 8), (b, 1)]);
    // The entries resolve to places that credit a: a store under block 6 finds its parent.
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

/// An engine that names one position by two engine hashes (the same content under the same
/// parent: a twin) has the second filed onto the first by content, and the lane map carries
/// both names for one held position. Removing the first name takes the position with it;
/// a store under the second then points past what the worker holds, which cuts the run at
/// the parent and joins what lies beyond. When nothing lies beyond (nobody else holds the
/// tail, no child hangs there) there is nothing to join: the run ends at the cut and the
/// blocks go after it.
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
    let twins: Vec<StoredBlock> = blocks[4..]
        .iter()
        .enumerate()
        .map(|(i, b)| StoredBlock {
            seq_hash: SequenceHash(b.seq_hash.0 ^ (0x5151 << (i + 8))),
            content_hash: b.content_hash,
        })
        .collect();
    index
        .apply_stored(w, &twins, Some(blocks[3].seq_hash), &mut map)
        .expect("twins");
    assert_eq!(index.stats().engine_conflicts, 4);
    assert_eq!(index.worker_block_count(w), 8);
    assert_eq!(map.len(), 12);
    // The first names of positions 4..8 go: the positions go with them.
    let first_names: Vec<SequenceHash> = blocks[4..].iter().map(|b| b.seq_hash).collect();
    index.apply_removed(w, &first_names, &mut map);
    assert_eq!(index.worker_block_count(w), 4);
    assert_eq!(scores(&index, &chain), vec![(w, 4)]);
    // A store under the twin at position 5: the parent entry points past the holding.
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
    // Positions 0..4 and the new block at 6 are held; positions 4 and 5 are not (the
    // documented twin gap: one engine hash per held position).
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
    let run = index.slab.run(run_id);
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        run.engine.load(Ordering::Relaxed),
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
    // Words bumped after the store (behind the root's child table); appending to 200 leaves
    // them untouched.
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

/// On the two-array path, a content array recycled from a larger class gets an engine-hash
/// twin of at least that capacity, so an in-place append (which claims room from the content
/// header and writes both arrays) never runs past the twin into words behind it.
#[test]
fn a_two_array_pairs_engine_twin_is_as_large_as_a_recycled_content_array() {
    let mut index = ChainIndex::with_max_workers(8);
    // 140 blocks ask for a 160-word class: one 224-word array (226 words) fits the 256-word
    // cap while a 160-word pair (322 words) does not, so `alloc_pair` takes the two-array path.
    index.lower_arena_cap(256);
    let w = index.intern_worker("w").expect("id");
    let mut mw = ChainBlockMap::default();
    // One freed 224-word array, two classes above what 140 blocks ask for: the content array
    // takes it, and the independently allocated twin must not come out smaller.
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
    let run = index.slab.run(run_id);
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        run.engine.load(Ordering::Relaxed),
    );
    assert_eq!(block, big, "the recycled content array was taken");
    assert_eq!(
        index.arena.array_capacity(block),
        224,
        "at the class it was freed at"
    );
    assert_eq!(
        engine,
        block + 224 + 2,
        "laid as two arrays, a header of its own ahead of the twin"
    );
    assert!(
        index.arena.array_capacity(engine) >= index.arena.array_capacity(block),
        "twin {} words, content {}",
        index.arena.array_capacity(engine),
        index.arena.array_capacity(block)
    );
    // Words bumped after the store (behind the root's child table): a 160-word twin appended
    // to 200 blocks would run 40 words past its end, across the 6-word table and into these.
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

/// A run is matched by its engine chain: a store that agrees to the end of the window is
/// taken whole on one compare, one that diverges inside is split exactly where the bisection
/// lands, one that stops short is a prefix, one that runs past the end extends; the
/// reference agrees on every block and no counter moves.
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
    // The run of the first 57 blocks is shared by four workers and the walk after the
    // divergence took the fork's own run: a decode extension of the fork appends to it.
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

/// A worker whose engine names the same content by other hashes cannot match by engine
/// hash; the walk sees the content continue past the mismatch, compares block by block and
/// counts the conflicts, and the worker's own hashes key its lane map: lookups, an extension
/// after its own parent hash and removals by its hashes all stay exact.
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

/// A store that carries the engine hashes the index holds for other content (an engine
/// whose hashes do not follow its content, which the relay's hash check refuses) is counted
/// and placed by its content: the match ends where the content does.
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

/// A run's content and engine hashes lie in one allocation behind one header where the pair
/// fits one chunk: a child of two blocks takes 18 words of the arena, two 8-word arrays and
/// two header words, its engine array starting where the content array's eight words end. The
/// fewest words a store takes are those of a store that grows no child table.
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
        let run = index
            .slab
            .run(map.get(child[3].seq_hash).expect("mapped").run);
        let (block, engine) = (
            run.block.load(Ordering::Relaxed),
            run.engine.load(Ordering::Relaxed),
        );
        assert_eq!(
            index.arena.array_capacity(block),
            8,
            "two blocks and their slack take the 8-word floor"
        );
        assert_eq!(engine, block + 8, "no header between the two arrays");
    }
    assert_eq!(fewest, 2 * 8 + 2, "one header for the two arrays");
}

/// A pair that would pass the words one allocation may take is laid as two arrays, each with
/// its header, so the longest run stands where it stood: under a 64-word cap a run of 40
/// blocks takes two 48-word arrays of 50 words each, where the pair would take 98. The content
/// array's header counts the runs that share the two, and the last to go frees both.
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
    let run = index
        .slab
        .run(map.get(blocks[0].seq_hash).expect("mapped").run);
    let (block, engine) = (
        run.block.load(Ordering::Relaxed),
        run.engine.load(Ordering::Relaxed),
    );
    assert_eq!(index.arena.array_capacity(block), 48);
    assert_eq!(index.arena.array_capacity(engine), 48);
    assert_eq!(engine, block + 48 + 2, "a header of its own ahead of it");
    // A hole cuts the run in two, which share the arrays.
    index.apply_removed(w, &[blocks[20].seq_hash], &mut map);
    assert_eq!(scores(&index, &held), vec![(w, 20)]);
    assert_eq!(index.stats().splits_by_hole, 1);
    assert_eq!(
        index.arena.word(block - 1).load(Ordering::Relaxed),
        2,
        "two runs share the content array"
    );
    assert_eq!(
        index.arena.word(engine - 1).load(Ordering::Relaxed),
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

/// The content array of a pair laid as two arrays may be the arena's last words, where its
/// start and its capacity sum to the arena's 2^32 words, one more than a `u32` holds: the
/// release still tells the pair from one behind one header. Under a 64-word cap a run that
/// grows from 40 blocks to 50 moves to two 56-word arrays, here two freed ones, the content
/// array the one that ends the arena; the run's end gives both back as single arrays.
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
    // Two freed 56-word arrays, the first freed the arena's last 58 words: a free list hands
    // its arrays out in the order they came, so the content array takes that one.
    let low = index
        .arena
        .alloc_array([0; 56].into_iter(), 56)
        .expect("room");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 58) as u64, Ordering::Relaxed);
    let last = index
        .arena
        .alloc_array([0; 56].into_iter(), 56)
        .expect("the arena's last 58 words");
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
    let run = index
        .slab
        .run(map.get(blocks[0].seq_hash).expect("mapped").run);
    assert_eq!(
        (
            run.block.load(Ordering::Relaxed),
            run.engine.load(Ordering::Relaxed),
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
    // A divergence inside the run leaves its end where it is (a fork hangs off its offset), and
    // neither does a tail eviction (the cutoff drops, the array stays for regrowth); a hole
    // does: w drops blocks 3 and 4, and the run is cut at 5.
    let hole: Vec<SequenceHash> = blocks[3..5].iter().map(|block| block.seq_hash).collect();
    index.apply_removed(w, &hole, &mut mw);
    assert_eq!(index.slab.run(parent).len(), 5);
    // The child prepared for blocks after the old end must not be linked after the new one.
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
    let mut freed = Vec::new();
    index.discard_run(child, w, &mut freed);
    index.recycle(&mut freed);
    // The real path restarts from the parent block and lands the blocks after block 9, in
    // the suffix the hole split off; the lookup still stops at the hole.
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

/// A split cuts its run under one version step and only then makes the prefix holders that
/// reach the cut whole holders of the prefix. A lookup between the two must follow such a
/// holder past the run's new end, into its child. Replayed deterministically: the cut alone.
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

/// Interning and releasing worker slots from many threads at once: an intern holds a name-map
/// shard and then the registry, a release must not hold the registry while it takes a shard,
/// or the two deadlock (this test hung within seconds before the order was fixed).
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

/// The count of reused ids moves where a freed id is interned for the next name: a fresh id
/// and a removal alone leave it.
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

// ---- the deepest holders under a cap

/// Every worker: a caller that reads the whole fleet.
const EVERY: [u64; MAX_WORDS] = [u64::MAX; MAX_WORDS];

/// The deepest read of `query` under `cap` among `within`, sorted by worker, and how many
/// values its draw was asked for. The draw is a fixed stream from `seed` and is never asked
/// to pick one of one; what the list held before the read goes.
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

/// `count` workers that each hold the first `held(worker)` blocks of one chain of `len`
/// blocks, stored from the last worker to the first.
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

/// Under a cap it never reaches the deepest read is the lookup: every holder with its score.
/// Under a smaller one, over 64 workers each a block deeper than the one before, it keeps the
/// deepest exactly and asks its draw nothing: no score is cut.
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
    // A request that leaves the chain after ten blocks, a miss, no request and no room.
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

/// A head the whole fleet holds: the cap cuts one score, and the workers kept are a draw of
/// it by position, one value a worker kept, each worker as likely as another.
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
    // 2,000 draws of 16 in 600: about 53 a worker.
    let (least, most) = (picked.iter().min(), picked.iter().max());
    assert!(
        least >= Some(&25) && most <= Some(&90),
        "{least:?} to {most:?}"
    );
}

#[test]
fn a_single_word_cut_score_is_drawn_by_position_each_worker_as_likely() {
    let (index, chain) = fleet(64, 8, |_| 8);
    // Deterministic lowest-position check: always drawing index 0 yields the lowest worker ids.
    for cap in [3usize, 16] {
        let mut kept = Vec::new();
        index.deepest_into(&chain, |h| h.0, &EVERY, cap, |_| 0, &mut kept);
        let ids: Vec<u32> = kept.iter().map(|&(w, _)| w).collect();
        assert_eq!(ids, (0..cap as u32).collect::<Vec<_>>());
    }
    // Uniformity across all 64 workers in a single coverage word at both small and large caps.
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

/// The branchless `select` helper matches a naive bit scan across every bit position of
/// edge-case masks and pseudo-random 64-bit words.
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

/// A few workers deeper than a head the fleet holds are kept whole and the head fills what is
/// left by its draw; a cap the deeper ones fill reads nothing of the head, and one they pass
/// cuts them.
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

/// Workers that end alone inside a run tie like any others: twelve prefix holders of one
/// depth under a worker that holds the whole run. The whole holder is kept and the twelve
/// fill the rest, each as likely as another.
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
    // 2,400 draws of 3 in 12: about 600 a worker.
    assert!(
        picked.iter().all(|count| (480..=720).contains(count)),
        "{picked:?}"
    );
    // Without the whole holder among the workers read: four of the twelve.
    let (kept, _) = deepest(&index, &chain, &[0x0fff], 4, 1);
    assert_eq!(kept.len(), 4);
    assert!(kept.iter().all(|kept| kept.0 < 12 && kept.1 == 10));
}

/// The read keeps only the workers its caller names: the cap is filled from them alone, and a
/// word the caller hands none of names nobody.
#[test]
fn the_deepest_read_keeps_only_the_workers_its_caller_names() {
    let (index, chain) = fleet(64, 64, |worker| worker as usize + 1);
    // Without the ten deepest: the sixteen under them.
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

/// What one chunk of the run slab holds with `words` coverage words a run laid, its first
/// block and its further block together.
fn slab_chunk_bytes(words: usize) -> usize {
    RUN_CHUNK * (size_of::<Run>() + words * size_of::<AtomicU64>())
        + size_of::<OnceLock<Box<[AtomicU64]>>>()
}

/// A run's header is its fields with no padding, 48 bytes: the first chunk of the slab, at one
/// coverage word a run, is 1,024 slots of 56 bytes and its 24-byte cell.
#[test]
fn a_run_header_is_48_bytes() {
    assert_eq!(size_of::<Run>(), 48);
    let index = ChainIndex::new();
    let worker = index.intern_worker("w0").expect("id");
    let mut map = ChainBlockMap::default();
    index
        .apply_stored(worker, &blocks_of(&[content(43, 0)]), None, &mut map)
        .expect("stored");
    assert_eq!(index.stats().slab_bytes, 1024 * 56 + 24);
}

/// A fleet that fits the first coverage word holds one word a run, however high the index's
/// ceiling of workers is.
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
    assert_eq!(
        stats.header_bytes,
        stats.runs_allocated * (size_of::<Run>() + size_of::<AtomicU64>())
    );
    let mut holders = scores(&index, &held);
    holders.sort_unstable();
    assert_eq!(holders, (0..8u32).map(|w| (w, 4)).collect::<Vec<_>>());
}

/// The 65th worker of an index is the first of the second coverage word: its store gives the
/// chunk, made at one word a run, its further block, it is read as a holder beside the first
/// 64, and its removal leaves them whole.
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

/// A store and a split read a run's coverage as far as a worker can hold a bit. The 65th
/// worker grows the leaf it alone holds in place, a hole it cuts into that run leaves it on
/// the tail, and a worker of the first word does not grow in place a leaf the 65th holds too.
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
    // A hole splits the run: the tail keeps its only holder, so the healed chain matches whole.
    index.apply_removed(far, &[blocks[2].seq_hash], &mut far_map);
    assert_eq!(scores(&index, &held), vec![(far, 2)]);
    assert_eq!(index.entry_count(), 7, "the hole takes one block");
    index
        .apply_stored(far, &blocks[2..3], Some(blocks[1].seq_hash), &mut far_map)
        .expect("heal");
    assert_eq!(scores(&index, &held), vec![(far, 8)]);
    assert_eq!(index.entry_count(), 8, "the heal gives it back");
    // The near worker holds the tail whole too and stores past it: no leaf of one worker.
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

/// A removal reads a run's coverage as far as a worker can hold a bit: a run the 65th worker
/// holds whole stays in the tree when the last holder of the first word leaves it, by an
/// eviction of its blocks and by the removal of the worker.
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

/// A coverage word no worker reached reads as zero and stays unmade: neither a read nor a
/// clear makes the further block.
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

/// A chunk made while the pool's workers span more than one coverage word lays every word of
/// the ceiling a run, a run's words side by side: an index whose 65 workers are interned
/// before its second chunk lays the ceiling there and makes no further block for a holder of
/// the second word, while the chunk made with the index stays at one word a run.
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
    let laid = slab_chunk_bytes(1) + slab_chunk_bytes(MAX_WORDS);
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

/// A chunk made while the pool spans the whole ceiling lays every word in its first block: no
/// further block is ever made, and the last worker of the last run reads and writes right.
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

/// A worker past the first block of a chunk made while the pool fit one word: its bit lands
/// in the further block of its own run alone, beside the bits of the first block, and its
/// removal leaves every other holder of the run and of the runs beside it.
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

/// Two stores that meet at the first bit of a word: the further block is made once and both
/// bits stand.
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

/// The directory of chunks is made whole with the index, one entry for every chunk it may ever
/// hold: an entry is five pointers, as it is without the further words.
#[test]
fn a_directory_entry_is_no_larger_for_the_further_words() {
    assert_eq!(size_of::<OnceLock<RunChunk>>(), 5 * size_of::<usize>());
}

/// A few words short of the end of the arena no hash array of a new run fits: the store is
/// declined and counted, and what stood answers as before.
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

/// With every run id taken a hole cannot split its tail into a run of its own: the index forgets
/// every block of the worker, as at a clear, so it holds no block the worker let go and the
/// worker's map names no place the index no longer holds for it.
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

/// With every run id taken, a store under a block of a forgotten run finds no parent once the
/// run id is handed out again, where it would otherwise continue the other chain.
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

/// A worker that holds nothing of a run and stores a prefix of it needs a partial entry: with
/// no room left in the arena the store is declined and counted, and the worker holds nothing.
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

/// A worker that holds a whole run and evicts its tail needs a partial entry for what it keeps:
/// with no room left in the arena the index forgets the worker, and its count stays with what
/// the index holds for it.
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

/// A store that moves hashes the worker holds mid-run needs a hole split to release the old
/// places: with every run id taken the index forgets the worker, this store's blocks too, so the
/// store is declined as at a cap with nothing placed, and counted.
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

/// A chain under the run of `content(1, 0..4)`: its first two blocks, then two of `stream`, so
/// each stream is a child of that run at offset 2.
fn child_of_the_first_run(stream: u64) -> Vec<StoredBlock> {
    let chain: Vec<ContentHash> = (0..4)
        .map(|p| content(if p < 2 { 1 } else { stream }, p))
        .collect();
    blocks_of(&chain)
}

/// The hashes of the two blocks a child adds under the first run.
fn tail_of(blocks: &[StoredBlock]) -> Vec<SequenceHash> {
    blocks[2..].iter().map(|block| block.seq_hash).collect()
}

/// A run with no child table takes its first child at the end of the arena, the child's arrays
/// from a free list: with no words and no free table for a first table, the store is declined
/// and the index holds what it held.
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

/// A child table of 16 slots holds 10 live children and 4 tombstones when the arena reaches its
/// end: one more child finds the table at its claim bound, with no words to grow it nor to
/// rebuild it at its size, so the store is declined and the index holds what it held.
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

/// Five of six children leave a table of 8 slots, the fifth at the end of the arena: the table
/// is then more than half tombstones with no words to rebuild it, so it stands as it is and the
/// child left in it is still held.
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

/// Stores and removals of three workers drawn from a fixed stream, with a few thousand words of
/// the arena and a few dozen run ids left: once they run out stores are declined and a removal
/// the index cannot follow forgets the worker, and after every step the index holds no block
/// the plain model does not and each worker's count is what the index holds for it.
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

/// The words of the arena in use: what its bump pointer passed less what its free lists keep,
/// read from the two counters (the totals of `stats` walk every run id the slab handed out).
fn words_in_use(index: &ChainIndex) -> usize {
    index.arena.used() as usize - index.arena.free_words()
}

/// A store declined at the end of the run slab takes no run id and gives back the two arrays
/// it took for the run: the slab counts the ids it had and the words in use stand as they did.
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

/// A hole at the end of the run slab cannot split off its tail: the split gives back the
/// tables it took, so once the worker is forgotten the words in use stand as they did, and the
/// other holder keeps the run.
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

/// One removal reaches two runs of a worker, a hole the slab has no run id left to split off
/// in one and a tail in the other: the worker is forgotten whichever run the removal reads
/// first, so its map names no place the index no longer holds for it.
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
