use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Barrier,
};

use super::*;

fn clear_free_tables(index: &ChainIndex) {
    for list in &*index.arena.free_tables {
        while list.pop().is_some() {}
    }
}

fn free_table_for_class(index: &ChainIndex, slots: usize) -> Option<u32> {
    index.arena.free_tables[table_class(slots)].pop()
}

#[test]
fn compaction_at_end_of_arena_inserts_into_two_slot_table_on_first_call() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("a");
    let b = index.intern_worker("b").expect("b");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(901, p)).collect();
    index
        .apply_stored(a, &blocks_of(&first), None, &mut map_a)
        .expect("store parent");
    let parent_run = map_a
        .get(blocks_of(&first)[0].seq_hash)
        .expect("parent")
        .run;

    let make_child = |stream: u64| {
        let chain: Vec<ContentHash> = (0..4)
            .map(|p| if p < 2 { first[p] } else { content(stream, p) })
            .collect();
        blocks_of(&chain)
    };
    let c1 = make_child(902);
    let c2 = make_child(903);
    let c3 = make_child(904);
    let c4 = make_child(905);
    index.apply_stored(a, &c1, None, &mut map_a).expect("c1");
    index.apply_stored(a, &c2, None, &mut map_a).expect("c2");
    let table_before = index.slab.run(parent_run).children.load(Ordering::Acquire);
    assert_eq!(index.arena.table_slots(table_before), 2);
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (2, 0)
    );

    index.apply_removed(a, &tail_of(&c1), &mut map_a);
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (1, 1)
    );

    // Pre-seed two reusable 2-block array pairs and run slots before capping the arena to 6 words.
    for spare_stream in [950u64, 951] {
        let spare = blocks_of(&[content(spare_stream, 0), content(spare_stream, 1)]);
        index
            .apply_stored(b, &spare, None, &mut map_b)
            .expect("spare");
        let gone: Vec<SequenceHash> = spare.iter().map(|block| block.seq_hash).collect();
        index.apply_removed(b, &gone, &mut map_b);
    }

    clear_free_tables(&index);
    // 6 words fit a 2-slot compacted table (2 + 2*2) but not a 4-slot grown table (2 + 2*4 = 10).
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 6) as u64, Ordering::Relaxed);
    let version_before = index.slab.run(parent_run).version.load(Ordering::Relaxed);

    index
        .apply_stored(a, &c3, None, &mut map_a)
        .expect("compaction frees a slot in the 2-slot table on first call");

    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (2, 0, 0)
    );
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(parent_run).children.load(Ordering::Acquire)),
        2
    );
    assert_eq!(
        index.slab.run(parent_run).version.load(Ordering::Relaxed),
        version_before + 2
    );
    let query_of = |bs: &[StoredBlock]| -> Vec<ContentHash> {
        bs.iter().map(|block| block.content_hash).collect()
    };
    assert_eq!(scores(&index, &query_of(&c1)), vec![(a, 2)]);
    assert_eq!(scores(&index, &query_of(&c2)), vec![(a, 4)]);
    assert_eq!(scores(&index, &query_of(&c3)), vec![(a, 4)]);

    // Now the 2-slot table has 2 live children, 0 tombstones, and 0 arena words left: truly full.
    assert!(matches!(
        index.apply_stored(a, &c4, None, &mut map_a),
        Err(ApplyError::ArenaCapReached { placed: 2 })
    ));
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (2, 0, 1)
    );
    assert_eq!(scores(&index, &query_of(&c2)), vec![(a, 4)]);
    assert_eq!(scores(&index, &query_of(&c3)), vec![(a, 4)]);
    assert_eq!(scores(&index, &query_of(&c4)), vec![(a, 2)]);
}

#[test]
fn compaction_at_cap_inserts_into_four_slot_table_and_refuses_once_full() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(10);
    assert_eq!(index.arena.largest_table_slots(), 4);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent = content(910, 0);
    let chains: Vec<[ContentHash; 2]> = (0..7).map(|i| [parent, content(911, i)]).collect();
    for chain in &chains[..4] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("within 4-slot cap");
    }
    let parent_run = index.head_entry(parent.0).expect("parent").0;
    index.apply_removed(w, &[blocks_of(&chains[1])[1].seq_hash], &mut map);
    index
        .apply_stored(w, &blocks_of(&chains[4]), None, &mut map)
        .expect("fill 4th slot with 3 live and 1 tombstone");
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (3, 1)
    );
    let version_before = index.slab.run(parent_run).version.load(Ordering::Relaxed);

    index
        .apply_stored(w, &blocks_of(&chains[5]), None, &mut map)
        .expect("compaction frees 4th slot and inserts on first call");
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (4, 0, 0)
    );
    assert_eq!(
        index.slab.run(parent_run).version.load(Ordering::Relaxed),
        version_before + 2
    );

    assert!(matches!(
        index.apply_stored(w, &blocks_of(&chains[6]), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (4, 0, 1)
    );
    for idx in [0, 2, 3, 4, 5] {
        assert_eq!(scores(&index, &chains[idx]), vec![(w, 2)]);
    }
    assert_eq!(scores(&index, &chains[1]), vec![(w, 1)]);
    assert_eq!(scores(&index, &chains[6]), vec![(w, 1)]);
}

#[test]
fn compaction_of_full_eight_slot_table_still_returns_at_cap_in_one_version_step() {
    // Case A: capped at 8 slots (cap_words = 18 -> table_can_grow == false).
    let mut capped = ChainIndex::with_max_workers(8);
    capped.lower_arena_cap(18);
    assert_eq!(capped.arena.largest_table_slots(), 8);
    let w = capped.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent = content(920, 0);
    let chains: Vec<[ContentHash; 2]> = (0..9).map(|i| [parent, content(921, i)]).collect();
    for chain in &chains[..7] {
        capped
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("6 live children fill 3/4 of 8 slots");
    }
    assert_eq!(capped.stats().child_entries, 6);
    capped.apply_removed(w, &[blocks_of(&chains[1])[1].seq_hash], &mut map);
    capped
        .apply_stored(w, &blocks_of(&chains[7]), None, &mut map)
        .expect("refill to 6 live, 1 tombstone");
    assert_eq!(
        (
            capped.stats().child_entries,
            capped.stats().child_tombstones
        ),
        (6, 1)
    );
    let parent_run = capped.head_entry(parent.0).expect("parent").0;
    let version_before = capped.slab.run(parent_run).version.load(Ordering::Relaxed);
    assert!(matches!(
        capped.apply_stored(w, &blocks_of(&chains[8]), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    let stats = capped.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (6, 0, 1)
    );
    assert_eq!(
        capped.slab.run(parent_run).version.load(Ordering::Relaxed),
        version_before + 2
    );

    // Case B: table_can_grow == true, arena exhausted, only an 8-slot free table available.
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent_a = content(922, 0);
    let chains_a: Vec<[ContentHash; 2]> = (0..9).map(|i| [parent_a, content(923, i)]).collect();
    for chain in &chains_a[..7] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("parent A 6 live");
    }
    index.apply_removed(w, &[blocks_of(&chains_a[1])[1].seq_hash], &mut map);
    index
        .apply_stored(w, &blocks_of(&chains_a[7]), None, &mut map)
        .expect("parent A 6 live + 1 tombstone");
    let run_a = index.head_entry(parent_a.0).expect("parent A").0;
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        8
    );

    let parent_b = content(924, 0);
    let chains_b: Vec<[ContentHash; 2]> = (0..7).map(|i| [parent_b, content(925, i)]).collect();
    for chain in &chains_b {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("parent B 8-slot table");
    }
    for chain in &chains_b[1..] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    let spare_8 = free_table_for_class(&index, 8).expect("freed 8-slot table");
    clear_free_tables(&index);
    index.arena.free_tables[table_class(8)].push(spare_8);
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);

    let version_before = index.slab.run(run_a).version.load(Ordering::Relaxed);
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&chains_a[8]), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (6, 0, 1)
    );
    assert_eq!(
        index.slab.run(run_a).version.load(Ordering::Relaxed),
        version_before + 2
    );
    for idx in [0, 2, 3, 4, 5, 6, 7] {
        assert_eq!(scores(&index, &chains_a[idx]), vec![(w, 2)]);
    }
    assert_eq!(scores(&index, &chains_a[8]), vec![(w, 1)]);
}

#[test]
fn compaction_at_end_of_arena_inserts_into_sixteen_slot_table_when_smaller_class_missing() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent_a = content(930, 0);
    let chains_a: Vec<[ContentHash; 2]> = (0..16).map(|i| [parent_a, content(931, i)]).collect();
    for chain in &chains_a[..13] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("12 live children in 16-slot table");
    }
    let run_a = index.head_entry(parent_a.0).expect("parent A").0;
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        16
    );
    for chain in &chains_a[1..=8] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    for chain in &chains_a[13..15] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("bring claimed to 14 (6 live, 8 tombstones)");
    }
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (6, 8)
    );

    let parent_b = content(932, 0);
    let chains_b: Vec<[ContentHash; 2]> = (0..13).map(|i| [parent_b, content(933, i)]).collect();
    for chain in &chains_b {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("grow parent B to 16-slot table");
    }
    for chain in &chains_b[1..] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    let spare_16 = free_table_for_class(&index, 16).expect("freed 16-slot table");
    clear_free_tables(&index);
    index.arena.free_tables[table_class(16)].push(spare_16);
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);

    // 9th tombstone leaves 5 live, 9 dead: unlink_child's 8-slot shrink fails with empty 8-slot free list.
    index.apply_removed(w, &[blocks_of(&chains_a[9])[1].seq_hash], &mut map);
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (5, 9)
    );

    index
        .apply_stored(w, &blocks_of(&chains_a[15]), None, &mut map)
        .expect("compacting into freed 16-slot table inserts 6th live child on first call");
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (6, 0, 0)
    );
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        16
    );
    for idx in [0, 10, 11, 12, 13, 14, 15] {
        assert_eq!(scores(&index, &chains_a[idx]), vec![(w, 2)]);
    }
}

#[test]
fn concurrent_capped_compaction_succeeds_for_racing_writers_and_keeps_surviving_children_visible() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(10);
    assert_eq!(index.arena.largest_table_slots(), 4);
    let anchor = index.intern_worker("anchor").expect("anchor");
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut anchor_map = ChainBlockMap::default();
    let parent = content(940, 0);
    let pinned: Vec<[ContentHash; 2]> = (0..5).map(|i| [parent, content(941, i)]).collect();
    for chain in &pinned[..4] {
        index
            .apply_stored(anchor, &blocks_of(chain), None, &mut anchor_map)
            .expect("seed 3 live children in 4-slot table");
    }
    index.apply_removed(
        anchor,
        &[blocks_of(&pinned[1])[1].seq_hash],
        &mut anchor_map,
    );
    index
        .apply_stored(anchor, &blocks_of(&pinned[4]), None, &mut anchor_map)
        .expect("fill 4th slot leaving 3 live and 1 tombstone");
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (3, 1)
    );

    let rounds = 40usize;
    let fresh_chains: Arc<Vec<[ContentHash; 2]>> =
        Arc::new((0..rounds).map(|r| [parent, content(942, r)]).collect());
    let index = Arc::new(index);
    let stop = Arc::new(AtomicBool::new(false));
    let abort = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let go = Arc::new(Barrier::new(3));
    let after_store = Arc::new(Barrier::new(3));
    let before_remove = Arc::new(Barrier::new(3));
    let after_remove = Arc::new(Barrier::new(3));
    let reader_ready = Arc::new(Barrier::new(2));

    let reader = {
        let index = Arc::clone(&index);
        let stop = Arc::clone(&stop);
        let reads = Arc::clone(&reads);
        let reader_ready = Arc::clone(&reader_ready);
        let survivors = [pinned[0], pinned[2], pinned[3], pinned[4]];
        std::thread::spawn(move || {
            reader_ready.wait();
            let mut i = 0usize;
            loop {
                let query = &survivors[i % survivors.len()];
                let found = index.find_matches(query, false);
                assert_eq!(
                    found.scores.get(&anchor).copied(),
                    Some(2),
                    "surviving child {i} disappeared during compaction"
                );
                reads.fetch_add(1, Ordering::Relaxed);
                i += 1;
                if stop.load(Ordering::Acquire) {
                    break;
                }
            }
        })
    };

    let spawn_writer = |wid: u32| {
        let index = Arc::clone(&index);
        let fresh_chains = Arc::clone(&fresh_chains);
        let abort = Arc::clone(&abort);
        let go = Arc::clone(&go);
        let after_store = Arc::clone(&after_store);
        let before_remove = Arc::clone(&before_remove);
        let after_remove = Arc::clone(&after_remove);
        std::thread::spawn(move || {
            let mut map = ChainBlockMap::default();
            let mut refused = Vec::new();
            for r in 0..rounds {
                let blocks = blocks_of(&fresh_chains[r]);
                go.wait();
                let stored = index.apply_stored(wid, &blocks, None, &mut map);
                if let Err(err) = stored {
                    refused.push((r, err));
                    abort.store(true, Ordering::Release);
                }
                after_store.wait();
                before_remove.wait();
                if abort.load(Ordering::Acquire) {
                    break;
                }
                index.apply_removed(wid, &[blocks[1].seq_hash], &mut map);
                after_remove.wait();
            }
            refused
        })
    };

    let t0 = spawn_writer(w0);
    let t1 = spawn_writer(w1);
    reader_ready.wait();

    let mut round_failures = Vec::new();
    for r in 0..rounds {
        let pre = (index.stats().child_entries, index.stats().child_tombstones);
        go.wait();
        after_store.wait();
        if abort.load(Ordering::Acquire) {
            before_remove.wait();
            break;
        }
        let stats = index.stats();
        let got_scores = scores(&index, &fresh_chains[r]);
        if pre != (3, 1)
            || (
                stats.child_entries,
                stats.child_tombstones,
                stats.cap_refusals,
            ) != (4, 0, 0)
            || got_scores != vec![(anchor, 1), (w0, 2), (w1, 2)]
        {
            round_failures.push((r, pre, stats, got_scores));
        }
        before_remove.wait();
        after_remove.wait();
        if r % 8 == 0 {
            std::thread::yield_now();
        }
    }

    let errs0 = t0.join().expect("writer 0");
    let errs1 = t1.join().expect("writer 1");
    stop.store(true, Ordering::Relaxed);
    reader.join().expect("reader");
    assert!(errs0.is_empty(), "writer 0 refused: {errs0:?}");
    assert!(errs1.is_empty(), "writer 1 refused: {errs1:?}");
    assert!(
        round_failures.is_empty(),
        "round failures: {round_failures:?}"
    );
    assert!(reads.load(Ordering::Relaxed) > 0);
    let mut reference = ReferenceIndexer::new();
    for chain in &pinned[..4] {
        reference
            .apply_stored(anchor, &blocks_of(chain), None)
            .expect("ref seed");
    }
    reference.apply_removed(anchor, &[blocks_of(&pinned[1])[1].seq_hash]);
    reference
        .apply_stored(anchor, &blocks_of(&pinned[4]), None)
        .expect("ref refill");
    for wid in [w0, w1] {
        for r in 0..rounds {
            let blocks = blocks_of(&fresh_chains[r]);
            reference
                .apply_stored(wid, &blocks, None)
                .expect("ref store");
            reference.apply_removed(wid, &[blocks[1].seq_hash]);
        }
    }
    for query in pinned.iter().chain(fresh_chains.iter()) {
        let mut expected: Vec<(u32, u32)> = reference.find_matches(query).into_iter().collect();
        expected.sort_unstable();
        assert_eq!(scores(&index, query), expected);
    }
}
