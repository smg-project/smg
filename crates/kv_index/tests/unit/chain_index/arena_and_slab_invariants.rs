use std::sync::atomic::AtomicBool;

use super::{
    super::{arena::*, slab::*, *},
    blocks_of, content, scores,
};

struct ResetInflightOnDrop<'a>(&'a AtomicU16);

impl<'a> ResetInflightOnDrop<'a> {
    fn acquire(inflight: &'a AtomicU16) -> Self {
        inflight.fetch_add(1, Ordering::SeqCst);
        Self(inflight)
    }
}

impl Drop for ResetInflightOnDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct SetDoneOnDrop<'a>(&'a AtomicBool);

impl Drop for SetDoneOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn blank_window() -> Window {
    Window {
        block: NONE,
        base: 0,
        engine: NONE,
        len: 0,
        children: NONE,
        partials: NONE,
        forwards: NONE,
    }
}

// Inverse of ChainIndex::child_key's MurmurHash3 fmix64 finalizer for non-zero target keys.
fn invert_child_key(index: &ChainIndex, offset: usize, target: u64) -> u64 {
    let mut mixed = target;
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0x9CB4_B2F8_1293_37DB);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0x4F74_430C_22A5_4005);
    mixed ^= mixed >> 33;
    let unkeyed = mixed ^ index.child_key_xor;
    unkeyed
        ^ (offset as u64 + 1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(23)
}

#[test]
fn run_confirm_rejects_inflight_completed_and_reincarnated_versions() {
    let run = Run::blank();
    let writer = RunWriter::blank();
    let (_, v0) = run.snapshot();
    assert!(run.confirm(v0));

    run.begin_update();
    assert!(!run.confirm(v0));

    run.end_update();
    assert!(!run.confirm(v0));

    let (_, v2) = run.snapshot();
    assert_eq!(v2, v0 + 2);
    assert!(run.confirm(v2));

    run.reincarnate(&writer, 3, ROOT, blank_window(), || {});
    assert!(!run.confirm(v2));
    assert_eq!(run.generation(), 1);

    let (_, v_reincarnated) = run.snapshot();
    assert!(run.confirm(v_reincarnated));
    assert!(!run.confirm(v_reincarnated ^ (1u64 << 32)));
    assert_eq!((v_reincarnated >> 32) as u32, 1);
    let (_, v_full) = run.snapshot_full(&writer);
    assert_eq!(v_full, v_reincarnated);
}

#[test]
fn apply_stored_child_table_grow_waits_for_inflight_claims() {
    const MAX_WAIT_YIELDS: usize = 10_000_000;

    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("w0");
    let mut map0 = ChainBlockMap::default();
    let base = [content(91, 0), content(91, 1), content(91, 2)];
    let branch1 = [content(91, 0), content(91, 3)];
    let branch2 = [content(91, 0), content(91, 4)];
    let branch3 = [content(91, 0), content(91, 5)];
    index
        .apply_stored(w0, &blocks_of(&base), None, &mut map0)
        .expect("store base");
    index
        .apply_stored(w0, &blocks_of(&branch1), None, &mut map0)
        .expect("store branch1");
    index
        .apply_stored(w0, &blocks_of(&branch2), None, &mut map0)
        .expect("store branch2");

    let (run_id, _) = index.head_entry(base[0].0).expect("head");
    let (parent, parent_writer) = index.slab.run_and_writer(run_id);
    let v0 = parent.version.load(Ordering::Acquire);
    let old_table = parent.children.load(Ordering::Acquire);
    assert_eq!(v0 & 1, 0);
    assert_ne!(old_table, NONE);
    assert_eq!(index.arena.table_slots(old_table), MIN_TABLE_SLOTS);
    assert_eq!(index.arena.table_live(old_table), MIN_TABLE_SLOTS);
    assert_eq!(parent_writer.inflight.load(Ordering::Acquire), 0);

    let branch2_key = index.child_key(1, branch2[1].0);
    let old_words = index.arena.words(old_table + 2, 2 * MIN_TABLE_SLOTS);
    let branch2_slot = (0..MIN_TABLE_SLOTS)
        .find(|&slot| old_words[2 * slot].load(Ordering::Acquire) == branch2_key)
        .expect("branch2 slot");
    let branch2_entry = old_words[2 * branch2_slot + 1].load(Ordering::Acquire);
    assert_ne!(branch2_entry, 0);
    assert_ne!(branch2_entry, TOMB);

    let worker_started = AtomicBool::new(false);
    let done = AtomicBool::new(false);
    let branch3_blocks = blocks_of(&branch3);
    let mut timed_out = false;
    let mut observed_version = v0;
    let mut observed_children = old_table;
    let mut observed_done = false;
    let store_result = std::thread::scope(|scope| {
        let reset_inflight = ResetInflightOnDrop::acquire(&parent_writer.inflight);
        // Simulate an in-flight table_claim: head reserved, run word and counts unpublished.
        old_words[2 * branch2_slot + 1].store(0, Ordering::Release);
        index
            .arena
            .word(old_table)
            .fetch_sub(1 << 32, Ordering::Relaxed);
        index
            .arena
            .word(old_table + 1)
            .fetch_sub(1, Ordering::Relaxed);
        let worker = scope.spawn(|| {
            let _done = SetDoneOnDrop(&done);
            worker_started.store(true, Ordering::Release);
            index.apply_stored(w0, &branch3_blocks, None, &mut map0)
        });
        while !worker_started.load(Ordering::Acquire) && !done.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let mut yields = 0usize;
        while parent.version.load(Ordering::Acquire) == v0 && !done.load(Ordering::Acquire) {
            if yields >= MAX_WAIT_YIELDS {
                timed_out = true;
                break;
            }
            yields += 1;
            std::thread::yield_now();
        }
        if !timed_out {
            for _ in 0..256 {
                observed_version = parent.version.load(Ordering::Acquire);
                observed_children = parent.children.load(Ordering::Acquire);
                observed_done = done.load(Ordering::Acquire);
                if observed_done || observed_version & 1 == 0 || observed_children != old_table {
                    break;
                }
                std::thread::yield_now();
            }
        }
        if !timed_out && !observed_done && observed_children == old_table {
            old_words[2 * branch2_slot + 1].store(branch2_entry, Ordering::Release);
            index
                .arena
                .word(old_table)
                .fetch_add(1 << 32, Ordering::Relaxed);
            index
                .arena
                .word(old_table + 1)
                .fetch_add(1, Ordering::Relaxed);
        }
        drop(reset_inflight);
        worker.join()
    });
    store_result
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
        .expect("store branch3");
    assert!(!timed_out);
    assert_eq!(observed_version, v0 + 1);
    assert_eq!(observed_children, old_table);
    assert!(!observed_done);
    assert!(done.load(Ordering::Acquire));
    assert_eq!(parent_writer.inflight.load(Ordering::Acquire), 0);
    let new_table = parent.children.load(Ordering::Acquire);
    assert_ne!(new_table, old_table);
    assert_eq!(index.arena.table_slots(new_table), 4);
    assert_eq!(index.arena.table_live(new_table), 3);
    assert_eq!(
        index.arena.table_find(new_table, branch2_key),
        Some((branch2_entry as u32, (branch2_entry >> 32) as u32))
    );
    assert_eq!(scores(&index, &branch1), vec![(w0, 2)]);
    assert_eq!(scores(&index, &branch2), vec![(w0, 2)]);
    assert_eq!(scores(&index, &branch3), vec![(w0, 2)]);
}

#[test]
fn run_slab_second_level_directory_chunks_do_not_alias() {
    let slab = RunSlab::new(1);
    let dir_block = slab.first.len();
    assert_eq!(dir_block, 1 << 10);

    let first_second_level = slab.chunk(dir_block);
    let one_chunk_bytes = slab.chunk_bytes();
    assert!(one_chunk_bytes > 0);

    let second_second_level = slab.chunk(dir_block + 1);
    assert!(!std::ptr::eq(first_second_level, second_second_level));
    assert_eq!(slab.chunk_bytes(), 2 * one_chunk_bytes);

    let third_second_level = slab.chunk(2 * dir_block);
    assert!(!std::ptr::eq(first_second_level, third_second_level));
    assert!(!std::ptr::eq(second_second_level, third_second_level));
    assert_eq!(slab.chunk_bytes(), 3 * one_chunk_bytes);
    assert!(slab.dir[0].get().is_none());
    assert!(slab.dir[1].get().is_some());
    assert!(slab.dir[2].get().is_some());

    let id0 = (dir_block * RUN_CHUNK) as u32;
    let id1 = ((dir_block + 1) * RUN_CHUNK) as u32;
    let id2 = (2 * dir_block * RUN_CHUNK) as u32;
    slab.run(id0).len.store(11, Ordering::Relaxed);
    slab.run(id1).len.store(22, Ordering::Relaxed);
    slab.run(id2).len.store(33, Ordering::Relaxed);
    assert_eq!(slab.run(id0).len(), 11);
    assert_eq!(slab.run(id1).len(), 22);
    assert_eq!(slab.run(id2).len(), 33);
}

#[test]
fn run_slab_alloc_reaches_full_directory_capacity_then_stops() {
    let slab = RunSlab::new(1);
    let last = (RUN_DIR * RUN_CHUNK - 1) as u32;
    slab.next.store(last, Ordering::Relaxed);

    assert_eq!(slab.alloc(7, ROOT, blank_window()), Some(last));
    assert_eq!(slab.allocated(), RUN_DIR * RUN_CHUNK);
    assert_eq!(slab.run(last).start(), 7);
    assert_eq!(slab.alloc(8, ROOT, blank_window()), None);
    assert_eq!(slab.allocated(), RUN_DIR * RUN_CHUNK);
}

#[test]
fn recycled_partial_table_clears_live_count_and_avoids_zombie_runs() {
    let arena = WordArena::new();
    let first = arena.alloc_partials(MIN_TABLE_SLOTS).expect("partials");
    assert!(arena.partial_put(first, 1, 2));
    assert!(arena.partial_put(first, 2, 3));
    assert_eq!(arena.table_live(first), 2);
    arena.free_partials(first);

    let recycled = arena.alloc_partials(MIN_TABLE_SLOTS).expect("recycled");
    assert_eq!(recycled, first);
    assert_eq!(arena.table_live(recycled), 0);
    for slot in arena.words(recycled + 2, MIN_TABLE_SLOTS) {
        assert_eq!(slot.load(Ordering::Relaxed), 0);
    }
    assert!(arena.partial_put(recycled, 3, 1));
    assert_eq!(arena.table_live(recycled), 1);
    assert_eq!(arena.partial_remove(recycled, 0), 0);

    let index = ChainIndex::with_max_workers(8);
    let workers: Vec<u32> = (0..4)
        .map(|i| index.intern_worker(&format!("w{i}")).expect("worker"))
        .collect();
    let mut maps: Vec<ChainBlockMap> = (0..4).map(|_| ChainBlockMap::default()).collect();
    let initial = index.stats();
    let empty_live_bytes = initial.arena_bytes - initial.arena_free_bytes;

    let chain_a: Vec<ContentHash> = (0..4).map(|p| content(101, p)).collect();
    let chain_b: Vec<ContentHash> = (0..4).map(|p| content(102, p)).collect();
    let blocks_a = blocks_of(&chain_a);
    let blocks_b = blocks_of(&chain_b);

    index
        .apply_stored(workers[0], &blocks_a, None, &mut maps[0])
        .expect("store a");
    for idx in 1..4 {
        index
            .apply_stored(workers[idx], &blocks_a[..2], None, &mut maps[idx])
            .expect("store partial a");
    }
    index
        .apply_stored(workers[0], &blocks_b, None, &mut maps[0])
        .expect("store b");
    index
        .apply_stored(workers[1], &blocks_b[..2], None, &mut maps[1])
        .expect("store partial b");
    let used = index.arena.used();
    index
        .apply_stored(workers[2], &blocks_b[..2], None, &mut maps[2])
        .expect("store second partial b");
    assert_eq!(index.arena.used(), used, "the table that chain a gave back");

    for idx in 0..4 {
        index.apply_cleared(workers[idx], &mut maps[idx]);
    }

    let after = index.stats();
    assert!(index.is_empty());
    assert_eq!(after.runs_live, 0);
    assert_eq!(after.blocks_live, 0);
    assert_eq!(after.partial_entries, 0);
    assert_eq!(after.arena_bytes - after.arena_free_bytes, empty_live_bytes);
}

#[test]
fn table_for_preserves_load_factor_headroom_after_split_and_compaction() {
    let arena = WordArena::new();
    for (entries, expected_slots) in [
        (1usize, 4usize),
        (2, 4),
        (3, 8),
        (4, 8),
        (6, 16),
        (7, 16),
        (12, 32),
        (13, 32),
    ] {
        let table = arena.table_for(entries).expect("table");
        let slots = arena.table_slots(table);
        assert_eq!(slots, expected_slots, "entries={entries}");
        for idx in 0..entries {
            arena.table_put(table, 0x100 + idx as u64, 64 + idx as u32, 1);
        }
        assert!(entries * 4 <= slots * 3);
        let claimed = (arena.word(table).load(Ordering::Relaxed) >> 32) as usize;
        assert!(claimed * 8 <= slots * 7);
        assert!(matches!(
            arena.table_claim(table, 0x9000 + entries as u64, 500, 1),
            Claim::Inserted
        ));
    }

    let compacted_entries = [
        (0x2001, 70, 1),
        (0x2002, 71, 1),
        (0x2003, 72, 1),
        (0x2004, 73, 1),
    ];
    let (compacted, _) = arena.table_from(&compacted_entries).expect("compacted");
    let slots = arena.table_slots(compacted);
    assert_eq!(slots, 8);
    assert_eq!(arena.table_live(compacted), 4);
    assert!(arena.table_live(compacted) * 4 <= slots * 3);
    let claimed = (arena.word(compacted).load(Ordering::Relaxed) >> 32) as usize;
    assert!(claimed * 8 <= slots * 7);
    assert!(matches!(
        arena.table_claim(compacted, 0x2005, 74, 1),
        Claim::Inserted
    ));

    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut map0 = ChainBlockMap::default();
    let mut map1 = ChainBlockMap::default();
    let parent_chain: Vec<ContentHash> = (0..5).map(|p| content(111, p)).collect();
    let parent_blocks = blocks_of(&parent_chain);
    index
        .apply_stored(w0, &parent_blocks, None, &mut map0)
        .expect("w0 parent");
    index
        .apply_stored(w1, &parent_blocks, None, &mut map1)
        .expect("w1 parent");

    for branch_id in 0..5u64 {
        let branch = [parent_chain[0], content(120 + branch_id, 1)];
        index
            .apply_stored(w0, &blocks_of(&branch), None, &mut map0)
            .expect("branch");
    }

    index.apply_removed(w0, &[parent_blocks[2].seq_hash], &mut map0);

    let (parent_id, _) = index.head_entry(parent_chain[0].0).expect("parent head");
    let parent = index.slab.run(parent_id);
    let table_after_split = parent.children.load(Ordering::Acquire);
    let split_slots = index.arena.table_slots(table_after_split);
    let split_live = index.arena.table_live(table_after_split);
    let split_claimed =
        (index.arena.word(table_after_split).load(Ordering::Relaxed) >> 32) as usize;
    assert_eq!(split_live, 6);
    assert_eq!(split_slots, 16);
    assert!(split_live * 4 <= split_slots * 3);
    assert!(split_claimed * 8 <= split_slots * 7);

    let extra_branch = [parent_chain[0], content(125, 1)];
    index
        .apply_stored(w0, &blocks_of(&extra_branch), None, &mut map0)
        .expect("seventh child");
    assert_eq!(parent.children.load(Ordering::Acquire), table_after_split);
    assert_eq!(index.arena.table_live(table_after_split), 7);
}

#[test]
fn table_claim_collision_returns_existing_run_and_generation() {
    let arena = WordArena::new();
    let table = arena.alloc_table(MIN_TABLE_SLOTS).expect("table");
    assert!(matches!(
        arena.table_claim(table, 0x1234, 42, 7),
        Claim::Inserted
    ));
    assert!(matches!(
        arena.table_claim(table, 0x1234, 99, 8),
        Claim::Exists(42, 7)
    ));
    assert_eq!(arena.table_live(table), 1);
    assert_eq!(arena.table_find(table, 0x1234), Some((42, 7)));
}

#[test]
fn table_put_preserves_tomb_keyed_child_and_reuses_tombstones() {
    let arena = WordArena::new();
    let table = arena.alloc_table(4).expect("table");
    arena.table_put(table, TOMB, 10, 1);
    arena.table_put(table, 0x1003, 11, 2);
    assert_eq!(arena.table_live(table), 2);
    assert_eq!(arena.table_find(table, TOMB), Some((10, 1)));
    assert_eq!(arena.table_find(table, 0x1003), Some((11, 2)));

    let reuse = arena.alloc_table(4).expect("reuse");
    arena.table_put(reuse, 0x2001, 20, 1);
    assert_eq!(arena.table_take(reuse, 0x2001, 20), 0);
    assert_eq!(arena.table_dead(reuse), 1);
    arena.table_put(reuse, 0x3001, 21, 3);
    assert_eq!(arena.table_dead(reuse), 0);
    assert_eq!(arena.table_live(reuse), 1);
    assert_eq!(arena.table_find(reuse, 0x3001), Some((21, 3)));

    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let root_block = content(131, 0);
    let h_tomb = ContentHash(invert_child_key(&index, 1, TOMB));
    let h_collide = ContentHash(invert_child_key(&index, 1, TOMB - 4));
    let h_third = ContentHash(invert_child_key(&index, 1, 0x4440));
    assert_eq!(index.child_key(1, h_tomb.0), TOMB);
    assert_eq!(index.child_key(1, h_collide.0), TOMB - 4);

    let trunk = [root_block, content(131, 1)];
    index
        .apply_stored(w, &blocks_of(&trunk), None, &mut map)
        .expect("trunk");
    // Place h_collide at slot 1 first so h_tomb lands at slot 0 and is re-inserted first on growth.
    index
        .apply_stored(w, &blocks_of(&[root_block, h_collide]), None, &mut map)
        .expect("collide");
    index
        .apply_stored(w, &blocks_of(&[root_block, h_tomb]), None, &mut map)
        .expect("tomb");
    index
        .apply_stored(w, &blocks_of(&[root_block, h_third]), None, &mut map)
        .expect("grow");

    assert_eq!(scores(&index, &[root_block, h_tomb]), vec![(w, 2)]);
    assert_eq!(scores(&index, &[root_block, h_collide]), vec![(w, 2)]);
    assert_eq!(scores(&index, &[root_block, h_third]), vec![(w, 2)]);
}

#[test]
fn table_take_fallback_scan_removes_only_target_past_empty_home_slot() {
    let arena = WordArena::new();

    let table_at_two = arena.alloc_table(4).expect("table_at_two");
    let words = arena.words(table_at_two + 2, 8);
    let sibling_key = 0x1000u64;
    let target_key = 0x2001u64;
    words[0].store(sibling_key, Ordering::Relaxed);
    words[1].store(u64::from(70u32) | (3u64 << 32), Ordering::Relaxed);
    words[4].store(target_key, Ordering::Relaxed);
    words[5].store(u64::from(72u32) | (5u64 << 32), Ordering::Relaxed);
    words[6].store(0x3003, Ordering::Relaxed);
    words[7].store(TOMB, Ordering::Relaxed);
    arena
        .word(table_at_two)
        .store(4u64 | (3u64 << 32), Ordering::Relaxed);
    arena.word(table_at_two + 1).store(2, Ordering::Relaxed);

    let scans_before = arena.take_scans.load(Ordering::Relaxed);
    assert_eq!(arena.table_take(table_at_two, target_key, 72), 1);
    assert_eq!(arena.take_scans.load(Ordering::Relaxed), scans_before + 1);
    assert_eq!(arena.table_live(table_at_two), 1);
    assert_eq!(words[4].load(Ordering::Relaxed), target_key);
    assert_eq!(words[5].load(Ordering::Relaxed), TOMB);
    assert_eq!(
        arena.table_entries(table_at_two),
        vec![(sibling_key, 70, 3)]
    );

    let table_at_zero = arena.alloc_table(4).expect("table_at_zero");
    let words = arena.words(table_at_zero + 2, 8);
    let wrapped_key = 0x4003u64;
    let sibling_one_key = 0x5001u64;
    words[0].store(wrapped_key, Ordering::Relaxed);
    words[1].store(u64::from(80u32) | (4u64 << 32), Ordering::Relaxed);
    words[2].store(sibling_one_key, Ordering::Relaxed);
    words[3].store(u64::from(81u32) | (6u64 << 32), Ordering::Relaxed);
    arena
        .word(table_at_zero)
        .store(4u64 | (2u64 << 32), Ordering::Relaxed);
    arena.word(table_at_zero + 1).store(2, Ordering::Relaxed);

    let scans_before = arena.take_scans.load(Ordering::Relaxed);
    assert_eq!(arena.table_take(table_at_zero, wrapped_key, 80), 1);
    assert_eq!(arena.take_scans.load(Ordering::Relaxed), scans_before + 1);
    assert_eq!(arena.table_live(table_at_zero), 1);
    assert_eq!(words[0].load(Ordering::Relaxed), wrapped_key);
    assert_eq!(words[1].load(Ordering::Relaxed), TOMB);
    assert_eq!(
        arena.table_entries(table_at_zero),
        vec![(sibling_one_key, 81, 6)]
    );
}

#[test]
fn forwards_grown_doubles_headroom_at_two_three_and_eight_records() {
    let arena = WordArena::new();

    let two = arena.alloc_forwards(2).expect("forwards 2");
    assert!(arena.forwards_push(two, 20, 100, 1));
    assert!(arena.forwards_push(two, 10, 101, 2));
    let grown_two = arena.forwards_grown(two).expect("grown 2");
    assert_eq!(arena.forwards_shape(grown_two), (8, 2));
    assert_eq!(
        arena.forward_records(grown_two),
        vec![(20, 100, 1), (10, 101, 2)]
    );

    let three = arena.alloc_forwards(4).expect("forwards 4");
    assert!(arena.forwards_push(three, 30, 150, 1));
    assert!(arena.forwards_push(three, 20, 151, 2));
    assert!(arena.forwards_push(three, 10, 152, 3));
    let grown_three = arena.forwards_grown(three).expect("grown 3");
    assert_eq!(arena.forwards_shape(grown_three), (8, 3));
    assert_eq!(
        arena.forward_records(grown_three),
        vec![(30, 150, 1), (20, 151, 2), (10, 152, 3)]
    );

    let eight = arena.alloc_forwards(8).expect("forwards 8");
    let expected: Vec<(u32, u32, u32)> = (0..8u32).map(|i| (80 - i * 10, 200 + i, 1 + i)).collect();
    for &(at, suffix, generation) in &expected {
        assert!(arena.forwards_push(eight, at, suffix, generation));
    }
    let grown_eight = arena.forwards_grown(eight).expect("grown 8");
    assert_eq!(arena.forwards_shape(grown_eight), (32, 8));
    assert_eq!(arena.forward_records(grown_eight), expected);
    assert_eq!(
        arena.forwards_find(grown_eight, 45),
        Some((
            BlockRef {
                run: 204,
                offset: 5
            },
            5
        ))
    );
}

#[test]
fn partials_from_sizes_tables_with_exact_double_headroom() {
    let arena = WordArena::new();
    assert_eq!(arena.partials_from(&[]), Some(NONE));
    let one = arena.partials_from(&[(0, 1)]).expect("inline partial");
    assert!(is_inline_partial(one));
    assert_eq!(arena.partial_live(one), 1);
    assert_eq!(arena.partial_entries(one), vec![(0, 1)]);

    for (count, expected_slots) in [(2usize, 4usize), (4, 8), (5, 16), (6, 16), (8, 16)] {
        let entries: Vec<(u32, u32)> = (0..count as u32).map(|i| (i, i + 1)).collect();
        let table = arena.partials_from(&entries).expect("partials");
        assert_eq!(
            arena.partials_shape(table),
            (expected_slots, count),
            "count={count}"
        );
        assert_eq!(arena.table_live(table), count);
        assert_eq!(arena.partial_entries(table), entries);
    }
}

#[test]
fn word_arena_bump_fits_exact_chunk_and_directory_boundaries() {
    const CHUNK_BYTES: usize = WORD_CHUNK * size_of::<AtomicU64>();

    let chunk_edge = WordArena::new();
    chunk_edge
        .next
        .store((WORD_CHUNK - 10) as u64, Ordering::Relaxed);
    assert_eq!(chunk_edge.bump(10), Some((WORD_CHUNK - 10) as u32));
    assert_eq!(chunk_edge.used(), WORD_CHUNK as u64);
    assert_eq!(chunk_edge.chunk_bytes(), CHUNK_BYTES);

    let dir_edge = WordArena::new();
    let cap = WORD_DIR * WORD_CHUNK;
    dir_edge.next.store((cap - 10) as u64, Ordering::Relaxed);
    assert_eq!(dir_edge.bump(10), Some((cap - 10) as u32));
    assert_eq!(dir_edge.used(), cap as u64);
    assert_eq!(dir_edge.chunk_bytes(), CHUNK_BYTES);
    assert_eq!(dir_edge.bump(1), None);
    assert_eq!(dir_edge.used(), cap as u64);
}

#[test]
fn walk_from_caps_oversized_partial_table_without_panicking() {
    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let w2 = index.intern_worker("w2").expect("w2");
    let mut map = ChainBlockMap::default();
    let chain = [content(141, 0), content(141, 1)];
    index
        .apply_stored(w0, &blocks_of(&chain), None, &mut map)
        .expect("store");

    let (run_id, _) = index.head_entry(chain[0].0).expect("head");
    let oversized = index
        .arena
        .alloc_partials(2 * MAX_PARTIAL)
        .expect("oversized partials");
    for _ in 0..MAX_PARTIAL - 1 {
        assert!(index.arena.partial_put(oversized, w0, 1));
    }
    assert!(index.arena.partial_put(oversized, w1, 1));
    assert!(index.arena.partial_put(oversized, w2, 1));

    let run = index.slab.run(run_id);
    run.begin_update();
    run.partials.store(oversized, Ordering::Relaxed);
    run.end_update();

    assert_eq!(scores(&index, &chain), vec![(w0, 2), (w1, 1)]);
    let early = index.find_matches(&chain, true);
    let mut early_scores: Vec<(u32, u32)> = early.scores.into_iter().collect();
    early_scores.sort_unstable();
    assert_eq!(early_scores, vec![(w0, 1), (w1, 1)]);
}

#[test]
fn store_walk_locked_restarts_on_stale_child_to_reincarnated_run() {
    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut map0 = ChainBlockMap::default();
    let mut map1 = ChainBlockMap::default();

    let prefix = [content(151, 0), content(151, 1)];
    let child_chain = [prefix[0], prefix[1], content(151, 2)];
    let reincarnated_chain = [content(152, 0), content(152, 1)];
    let prefix_blocks = blocks_of(&prefix);
    let child_blocks = blocks_of(&child_chain);
    let reincarnated_blocks = blocks_of(&reincarnated_chain);

    index
        .apply_stored(w0, &prefix_blocks, None, &mut map0)
        .expect("w0 prefix");
    index
        .apply_stored(w1, &prefix_blocks, None, &mut map1)
        .expect("w1 prefix");
    index
        .apply_stored(w0, &child_blocks, None, &mut map0)
        .expect("w0 child");

    let (r1, _) = index.head_entry(prefix[0].0).expect("r1");
    let r1_run = index.slab.run(r1);
    let (r2, r2_gen) = index
        .arena
        .table_find(
            r1_run.children.load(Ordering::Acquire),
            index.child_key(2, child_chain[2].0),
        )
        .expect("r2");
    assert_eq!(r2_gen, 0);

    index.apply_removed(w0, &[child_blocks[2].seq_hash], &mut map0);
    assert_eq!(index.stats().runs_free, 1);

    index
        .apply_stored(w1, &reincarnated_blocks, None, &mut map1)
        .expect("reincarnate");
    let (reused_id, reused_gen) = index.head_entry(reincarnated_chain[0].0).expect("reused");
    assert_eq!(reused_id, r2);
    assert_eq!(reused_gen, 1);
    assert_eq!(index.slab.run(r2).len(), 2);

    let stale_table = index.arena.alloc_table(MIN_TABLE_SLOTS).expect("stale");
    index.arena.table_put(
        stale_table,
        index.child_key(2, reincarnated_chain[0].0),
        r2,
        0,
    );
    r1_run.begin_update();
    r1_run.children.store(stale_table, Ordering::Relaxed);
    r1_run.end_update();

    let mut pending = PendingRuns::Empty;
    let outcome = index.store_walk_locked(
        w1,
        &reincarnated_blocks,
        Some((
            prefix_blocks[1].seq_hash,
            BlockRef { run: r1, offset: 1 },
            None,
        )),
        &mut map1,
        &mut pending,
        Mismatches::default(),
    );
    assert!(matches!(outcome, Walk::Restart(_)));
    assert!(pending.as_slice().is_empty());
}
