use std::num::NonZeroU64;

use rand::{rngs::StdRng, RngExt, SeedableRng};

use super::*;

pub(super) fn blk(h: u64, c: ContentHash) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: c,
    }
}

pub(super) fn leave_words(index: &ChainIndex, words: usize) {
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - words) as u64, Ordering::Relaxed);
}

pub(super) fn holds(index: &ChainIndex, worker: u32, content: ContentHash) -> bool {
    index
        .debug_blocks()
        .iter()
        .any(|&(holder, _, held, _)| holder == worker && held == content)
}

fn hashes<const N: usize>(blocks: [StoredBlock; N]) -> [SequenceHash; N] {
    blocks.map(|block| block.seq_hash)
}

fn drain_arena(index: &ChainIndex) {
    leave_words(index, 0);
    for list in index
        .arena
        .free_tables
        .iter()
        .chain(&index.arena.free_partials)
    {
        while list.pop().is_some() {}
    }
}

fn leave_run_ids(index: &ChainIndex, ids: u32) {
    let end = (RUN_DIR * RUN_CHUNK) as u32;
    index.slab.next.store(end - ids, Ordering::Relaxed);
    while index.slab.free.pop().is_some() {}
}

/// `v` cuts the run of `blocks` at `at`, and then forgets them all.
fn cut_run(index: &ChainIndex, v: u32, blocks: &[StoredBlock], at: usize) {
    let mut theirs = ChainBlockMap::default();
    let named = |block: &StoredBlock| blk(100 + block.seq_hash.0, block.content_hash);
    let blocks: Vec<StoredBlock> = blocks[..=at].iter().map(named).collect();
    index
        .apply_stored(v, &blocks, None, &mut theirs)
        .expect("v");
    index.apply_removed(v, &[blocks[at - 1].seq_hash], &mut theirs);
    index.apply_cleared(v, &mut theirs);
}

fn hold_prefix(index: &ChainIndex, name: &str, blocks: &[StoredBlock]) -> (u32, ChainBlockMap) {
    let id = index.intern_worker(name).expect("peer");
    let mut map = ChainBlockMap::default();
    index
        .apply_stored(id, blocks, None, &mut map)
        .expect("peer");
    (id, map)
}

#[test]
fn multi_run_removal_does_not_evict_unrelated_block_from_self_recycled_run() {
    let ca = content(701, 0);
    let cb = content(701, 1);
    let cp = content(701, 2);
    let cu = content(701, 3);
    let cv = content(701, 4);
    let cq = content(701, 5);
    let cz = content(701, 6);
    let cx = content(701, 7);
    let cy = content(701, 8);

    // `apply_stored` moves the stale twin `t` with `X`, `P`, `Q` while `[Y]` holds R4.
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    index
        .apply_stored(w, &[blk(1, ca), blk(2, cb)], None, &mut map)
        .expect("AB");
    index
        .apply_stored(
            w,
            &[
                blk(10, cp),
                blk(11, cu),
                blk(12, cv),
                blk(13, cq),
                blk(14, cz),
            ],
            None,
            &mut map,
        )
        .expect("PUVQZ");
    index
        .apply_stored(w, &[blk(20, cx)], Some(SequenceHash(1)), &mut map)
        .expect("X under A");
    index
        .apply_stored(w, &[blk(99, cb)], Some(SequenceHash(1)), &mut map)
        .expect("twin t");
    index.apply_removed(w, &[SequenceHash(1)], &mut map);
    index.apply_removed(w, &[SequenceHash(2)], &mut map);
    index
        .apply_stored(w, &[blk(77, cy)], None, &mut map)
        .expect("Y takes freed R4");
    index
        .apply_stored(
            w,
            &[blk(99, cb), blk(20, cx), blk(10, cp), blk(13, cq)],
            None,
            &mut map,
        )
        .expect("move batch");
    assert_eq!(index.worker_block_count(w), 8);
    assert!(index.debug_blocks().iter().any(|&(_, _, c, _)| c == cv));
    assert!(index.debug_blocks().iter().any(|&(_, _, c, _)| c == cu));
    assert!(index.debug_blocks().iter().any(|&(_, _, c, _)| c == cz));

    let rm = ChainIndex::with_max_workers(8);
    let wr = rm.intern_worker("wr").expect("wr");
    let mut rm_map = ChainBlockMap::default();
    rm.apply_stored(wr, &[blk(1, ca), blk(2, cb)], None, &mut rm_map)
        .expect("AB");
    rm.apply_stored(
        wr,
        &[
            blk(10, cp),
            blk(11, cu),
            blk(12, cv),
            blk(13, cq),
            blk(14, cz),
        ],
        None,
        &mut rm_map,
    )
    .expect("PUVQZ");
    rm.apply_stored(wr, &[blk(20, cx)], Some(SequenceHash(1)), &mut rm_map)
        .expect("X");
    rm.apply_stored(wr, &[blk(99, cb)], Some(SequenceHash(1)), &mut rm_map)
        .expect("t");
    rm.apply_removed(wr, &[SequenceHash(1)], &mut rm_map);
    rm.apply_removed(wr, &[SequenceHash(2)], &mut rm_map);
    rm.apply_stored(wr, &[blk(77, cy)], None, &mut rm_map)
        .expect("Y takes freed R4");
    rm.apply_removed(
        wr,
        &[
            SequenceHash(99),
            SequenceHash(20),
            SequenceHash(10),
            SequenceHash(13),
        ],
        &mut rm_map,
    );
    assert_eq!(rm.worker_block_count(wr), 4);
    assert!(rm.debug_blocks().iter().any(|&(_, _, c, _)| c == cv));
    assert!(rm.debug_blocks().iter().any(|&(_, _, c, _)| c == cu));
    assert!(rm.debug_blocks().iter().any(|&(_, _, c, _)| c == cz));
    assert!(rm.debug_blocks().iter().any(|&(_, _, c, _)| c == cy));

    let live_y = rm_map.get(SequenceHash(77)).expect("Y ref");
    assert!(!rm.apply_removals(
        wr,
        vec![
            packed(BlockRef {
                run: GONE,
                offset: 0,
            }),
            packed(live_y),
        ],
    ));
    assert_eq!(rm.worker_block_count(wr), 3);
}

#[test]
fn a_stale_reference_does_not_reach_the_run_its_batch_puts_under_the_same_id() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let (a, twin) = (blk(1, content(711, 0)), blk(2, content(711, 0)));
    let child = blk(3, content(711, 1));
    let chain = [0, 1, 2, 3, 4].map(|i| blk(10 + i as u64, content(712, i)));
    index.apply_stored(w, &[a], None, &mut map).expect("A");
    index
        .apply_stored(w, &chain, None, &mut map)
        .expect("chain");
    let v = index.intern_worker("v").expect("v");
    let mut theirs = ChainBlockMap::default();
    index.apply_stored(v, &[a], None, &mut theirs).expect("v");
    index
        .apply_stored(w, &[child], Some(a.seq_hash), &mut map)
        .expect("child");
    index.apply_cleared(v, &mut theirs);
    index
        .apply_stored(w, &[twin], None, &mut map)
        .expect("twin");
    index.apply_removed(w, &[a.seq_hash], &mut map);
    // The child takes its parent along, and the splits reuse both ids before `twin` comes.
    let removed = [&twin, &child, &chain[0], &chain[3]].map(|block| block.seq_hash);
    index.apply_removed(w, &removed, &mut map);
    assert_eq!(index.worker_block_count(w), 3);
    for kept in [&chain[1], &chain[2], &chain[4]] {
        assert!(holds(&index, w, kept.content_hash));
    }
}

#[test]
fn hop_returns_here_for_live_prefix_offsets_without_scanning_forwards() {
    let n = 64usize;
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let mut reference = ReferenceIndexer::new();

    let chain: Vec<StoredBlock> = (0..3 * n)
        .map(|i| blk(1_000 + i as u64, content(704, i)))
        .collect();
    index.apply_stored(w, &chain, None, &mut map).expect("init");
    reference.apply_stored(w, &chain, None).expect("ref init");

    let r1 = map.get(chain[0].seq_hash).expect("r1").run;
    let r1_gen = index.slab.run(r1).generation();
    let to_remove: Vec<SequenceHash> = (0..n).map(|k| chain[n + 2 * k].seq_hash).collect();
    index.apply_removed(w, &to_remove, &mut map);
    reference.apply_removed(w, &to_remove);

    let prefix_len = index.slab.run(r1).len();
    assert_eq!(prefix_len, n + 1);
    for offset in 0..prefix_len as u32 {
        assert!(
            matches!(index.hop(BlockRef { run: r1, offset }, None), Hop::Here(g) if g == r1_gen),
            "offset={offset}"
        );
    }
    assert_eq!(index.arena.record_reads.swap(0, Ordering::Relaxed), 0);
    assert!(matches!(
        index.hop(
            BlockRef {
                run: r1,
                offset: prefix_len as u32,
            },
            None,
        ),
        Hop::Next(_, _)
    ));

    index.arena.record_reads.store(0, Ordering::Relaxed);
    let front = [chain[0].seq_hash, chain[1].seq_hash];
    index.apply_removed(w, &front, &mut map);
    reference.apply_removed(w, &front);
    assert_eq!(index.arena.record_reads.load(Ordering::Relaxed), 0);

    let moved: Vec<StoredBlock> = (0..n)
        .map(|i| blk(chain[i].seq_hash.0, content(705, i)))
        .collect();
    index.apply_stored(w, &moved, None, &mut map).expect("move");
    reference.apply_stored(w, &moved, None).expect("ref move");
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn removals_along_linked_runs_search_each_run_once() {
    for (full_arena, held) in [(false, 256), (true, 0)] {
        let left = held_after_removals_along_linked_runs(256, full_arena);
        assert_eq!(left, held, "full_arena={full_arena}");
    }
}

fn held_after_removals_along_linked_runs(n: usize, full_arena: bool) -> usize {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<StoredBlock> = (0..2 * n)
        .map(|i| blk(1_000 + i as u64, content(706, i)))
        .collect();
    index.apply_stored(w, &chain, None, &mut mw).expect("w");
    let v_blk = |i: usize| blk(5_000 + i as u64, content(706, i));
    index
        .apply_stored(v, &[v_blk(0)], None, &mut mv)
        .expect("v head");
    for at in (0..2 * n - 2).step_by(2) {
        let parent = Some(v_blk(at).seq_hash);
        index
            .apply_stored(v, &[v_blk(at + 1), v_blk(at + 2)], parent, &mut mv)
            .expect("v next");
        let passed = [v_blk(at).seq_hash, v_blk(at + 1).seq_hash];
        index.apply_removed(v, &passed, &mut mv);
    }
    assert_eq!(index.stats().runs_live, n);
    index.arena.record_reads.store(0, Ordering::Relaxed);
    if full_arena {
        drain_arena(&index);
    }
    let every_other: Vec<SequenceHash> = chain.iter().step_by(2).map(|b| b.seq_hash).collect();
    index.apply_removed(w, &every_other, &mut mw);
    assert_eq!(index.arena.record_reads.load(Ordering::Relaxed), n - 1);
    index.worker_block_count(w)
}

#[test]
fn removals_behind_many_splits_of_one_run_search_its_records() {
    let n = 256usize;
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let chain: Vec<StoredBlock> = (0..2 * n)
        .map(|i| blk(1_000 + i as u64, content(717, 10 + i)))
        .collect();
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    let every_other = |from: usize| -> Vec<SequenceHash> {
        let blocks = chain.iter().skip(from).step_by(2);
        blocks.map(|block| block.seq_hash).collect()
    };
    index.apply_removed(w, &every_other(1), &mut map);
    index.arena.record_reads.store(0, Ordering::Relaxed);
    index.apply_removed(w, &every_other(0), &mut map);
    assert_eq!(index.worker_block_count(w), 0);
    let reads = index.arena.record_reads.load(Ordering::Relaxed);
    assert!(reads <= n * (n.ilog2() as usize + 1), "reads={reads}");
}

#[test]
fn the_ranges_of_a_removal_come_off_its_end_whole() {
    let blocks = [1, 2, 2, 3, 5].map(|place| {
        packed(BlockRef {
            run: 7,
            offset: 10 + place,
        })
    });
    assert_eq!(last_range(&blocks, 10), Some((5, 5, &blocks[..4])));
    assert_eq!(last_range(&blocks[..4], 10), Some((1, 3, &[][..])));
    assert_eq!(last_range(&[], 10), None);
}

/// `w` holds three blocks of a run of five and still has a second name for one of the others.
#[test]
fn a_name_past_what_is_held_neither_gives_nor_takes_a_block() {
    for (first, past, left) in [(1, 4, [true, false, true]), (2, 3, [true, true, false])] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let chain = [0, 1, 2, 3, 4].map(|i| blk(1 + i as u64, content(726, i)));
        index.apply_stored(v, &chain, None, &mut theirs).expect("v");
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        let second = blk(15, chain[past].content_hash);
        index
            .apply_stored(w, &[second], Some(chain[past - 1].seq_hash), &mut map)
            .expect("second name");
        index.apply_removed(w, &hashes([chain[3], chain[4]]), &mut map);
        index.apply_removed(w, &hashes([chain[first], second]), &mut map);
        let held = [0, 1, 2, 3, 4].map(|i| holds(&index, w, chain[i].content_hash));
        assert_eq!(held[..3], left);
        assert_eq!(held[3..], [false, false]);
        assert_eq!(index.worker_block_count(w), 2);
    }
}

/// A run cuts its own blocks before draining the removals it forwards to its children.
#[test]
fn a_run_cuts_its_own_blocks_before_draining_its_forwarded_children() {
    let index = ChainIndex::with_max_workers(16);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(750, i)));
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    for at in [2, 1, 4] {
        cut_run(&index, v, &chain, at);
    }
    for name in ["u1", "u2"] {
        let _ = hold_prefix(&index, name, &chain[..5]);
    }
    leave_run_ids(&index, 2);
    drain_arena(&index);
    leave_words(&index, 26);
    index.apply_removed(w, &hashes([chain[1], chain[2], chain[4]]), &mut map);
    assert_eq!(index.worker_block_count(w), 3);
    for kept in [0, 3, 5] {
        assert!(holds(&index, w, chain[kept].content_hash));
    }
}

/// Multi-target forwarded removals follow `FxHashMap` bucket order.
#[test]
fn forwarded_targets_follow_hash_bucket_order() {
    // Two splits (`A | BC | DE`, 32 words): `BC` runs before `DE` and frees its child table for `DE`.
    {
        let index = ChainIndex::with_max_workers(16);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let mut map = ChainBlockMap::default();
        let chain = [0, 1, 2, 3, 4].map(|i| blk(1 + i as u64, content(751, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        cut_run(&index, v, &chain, 3);
        cut_run(&index, v, &chain, 1);
        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, 32);
        index.apply_removed(w, &hashes([chain[1], chain[3]]), &mut map);
        assert_eq!(index.worker_block_count(w), 3);
        for kept in [0, 2, 4] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }

    // Table reuse (`AB | CD | EF`, drained arena): `CD` runs before `EF` and frees its 2-slot table
    // for `EF`'s second partial entry.
    {
        let index = ChainIndex::with_max_workers(16);
        let w = index.intern_worker("w").expect("w");
        let mut map = ChainBlockMap::default();
        let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(755, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index.apply_removed(w, &hashes([chain[1], chain[3]]), &mut map);
        let (p, mut pm) = hold_prefix(&index, "p", &chain[..3]);
        index.apply_removed(p, &[chain[2].seq_hash], &mut pm);
        let _ = hold_prefix(&index, "q", &chain[..5]);
        drain_arena(&index);
        index.apply_removed(w, &hashes([chain[2], chain[5]]), &mut map);
        assert_eq!(index.worker_block_count(w), 2);
        for kept in [0, 4] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }

    // Compaction avoidance (`A | BC | D`, 26 words): `BC` splits before `D` unlinks and compacts `BC`'s table.
    {
        let index = ChainIndex::with_max_workers(16);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let chain = [0, 1, 2, 3].map(|i| blk(1 + i as u64, content(756, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        cut_run(&index, v, &chain, 3);
        cut_run(&index, v, &chain, 1);
        index
            .apply_stored(v, &chain[..3], None, &mut theirs)
            .expect("v");
        for k in 0..5u64 {
            let child = blk(300 + k, content(757 + k, 0));
            index
                .apply_stored(v, &[child], Some(chain[2].seq_hash), &mut theirs)
                .expect("alt");
        }
        for k in 0..4u64 {
            index.apply_removed(v, &[SequenceHash(300 + k)], &mut theirs);
        }
        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, 26);
        index.apply_removed(w, &hashes([chain[1], chain[3]]), &mut map);
        assert_eq!(index.worker_block_count(w), 2);
        for kept in [0, 2] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }

    // Lower-id leaf (`A | BCDE | F`, 0 free ids): `F` has a lower run id than `BCDE` yet pops first
    // in bucket order, unlinking to free its run id before `BCDE` splits.
    {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        index
            .apply_stored(v, &[blk(50, content(50, 0))], None, &mut theirs)
            .expect("spare");
        let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(758, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        cut_run(&index, v, &chain, 5);
        cut_run(&index, v, &chain, 1);
        let run = |i: usize| {
            index
                .resolve(map.get(chain[i].seq_hash).expect("named"))
                .expect("held")
                .0
                .run
        };
        assert!(run(5) < run(1));
        leave_run_ids(&index, 0);
        drain_arena(&index);
        leave_words(&index, 16);
        index.apply_removed(w, &hashes([chain[2], chain[3], chain[5]]), &mut map);
        assert_eq!(index.worker_block_count(w), 3);
        for kept in [0, 1, 4] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }
}

/// Parent `CD` takes the last slab slot before child `EF`'s optional `cap_prefix_holders` runs.
#[test]
fn parent_split_takes_the_last_run_id_before_child_prefix_cap() {
    let index = ChainIndex::with_max_workers(32);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(752, i)));
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    for at in [2, 1, 4] {
        cut_run(&index, v, &chain, at);
    }
    let _ = hold_prefix(&index, "fh", &chain);
    for k in 0..16 {
        let _ = hold_prefix(&index, &format!("p{k}"), &chain[..5]);
    }
    leave_run_ids(&index, 1);
    index.apply_removed(w, &hashes([chain[1], chain[2], chain[5]]), &mut map);
    assert_eq!(index.worker_block_count(w), 3);
    for kept in [0, 3, 4] {
        assert!(holds(&index, w, chain[kept].content_hash));
    }
}

/// Removing a stale alias (unheld run or offset past `held`) never spends a slab slot on balancing.
#[test]
fn a_stale_alias_does_not_trigger_prefix_holder_balancing() {
    for keep_a in [false, true] {
        let index = ChainIndex::with_max_workers(32);
        let w = index.intern_worker("w").expect("w");
        let mut map = ChainBlockMap::default();
        let xyz = [0, 1, 2].map(|i| blk(10 + i as u64, content(753, i)));
        let ab = [0, 1].map(|i| blk(20 + i as u64, content(754, i)));
        index.apply_stored(w, &xyz, None, &mut map).expect("xyz");
        index.apply_stored(w, &ab, None, &mut map).expect("ab");
        let alias = if keep_a {
            let b2 = blk(99, ab[1].content_hash);
            index
                .apply_stored(w, &[b2], Some(ab[0].seq_hash), &mut map)
                .expect("b alias");
            b2
        } else {
            let a2 = blk(99, ab[0].content_hash);
            index
                .apply_stored(w, &[a2], None, &mut map)
                .expect("a alias");
            a2
        };
        let _ = hold_prefix(&index, "v", &ab);
        if keep_a {
            index.apply_removed(w, &[ab[1].seq_hash], &mut map);
        } else {
            index.apply_removed(w, &hashes(ab), &mut map);
        }
        leave_run_ids(&index, 0);
        for k in 0..17 {
            let _ = hold_prefix(&index, &format!("p{k}"), &ab[..1]);
        }
        index
            .slab
            .next
            .store((RUN_DIR * RUN_CHUNK) as u32 - 1, Ordering::Relaxed);
        index.apply_removed(w, &[alias.seq_hash, xyz[1].seq_hash], &mut map);
        assert_eq!(index.worker_block_count(w), 2 + usize::from(keep_a));
        assert!(holds(&index, w, xyz[0].content_hash));
        assert!(holds(&index, w, xyz[2].content_hash));
    }
}

/// Chains three workers store and remove at random, then one batch of the first worker at a slab
/// and an arena with little left. A batch either leaves what the reference has or clears its worker.
/// With `KV_INDEX_CAP_PROGRAMS=<count>` it prints the seeds of cleared workers, to compare builds.
#[test]
#[expect(clippy::print_stderr)]
fn a_batch_near_the_caps_matches_the_reference_or_clears_its_worker() {
    let programs = std::env::var("KV_INDEX_CAP_PROGRAMS")
        .ok()
        .and_then(|count| count.parse::<NonZeroU64>().ok());
    for seed in 0..programs.map_or(200, NonZeroU64::get) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut index = ChainIndex::with_max_workers(8);
        index.child_key_xor = rng.random();
        let mut reference = ReferenceIndexer::new();
        let ids = [0, 1, 2].map(|w| index.intern_worker(&format!("w{w}")).expect("w"));
        let mut maps = [(); 3].map(|()| ChainBlockMap::default());
        let chains: Vec<Vec<ContentHash>> = (0..rng.random_range(1..5u64))
            .map(|c| {
                (0..rng.random_range(1..8))
                    .map(|i| content(900 + c, i))
                    .collect()
            })
            .collect();
        let key = |w: usize, c: usize, i: usize| SequenceHash((1_000 * w + 100 * c + i + 1) as u64);
        let named = |rng: &mut StdRng, map: &ChainBlockMap, w: usize, c: usize| {
            let held = (0..chains[c].len()).map(|i| key(w, c, i));
            let held: Vec<SequenceHash> = held.filter(|&key| map.contains_key(key)).collect();
            held.into_iter()
                .filter(|_| rng.random_bool(0.5))
                .collect::<Vec<_>>()
        };
        for _ in 0..rng.random_range(4..28) {
            let (w, c) = (rng.random_range(0..3), rng.random_range(0..chains.len()));
            if rng.random_bool(0.4) {
                let removed = named(&mut rng, &maps[w], w, c);
                index.apply_removed(ids[w], &removed, &mut maps[w]);
                reference.apply_removed(ids[w], &removed);
                continue;
            }
            let starts =
                (0..chains[c].len()).filter(|&i| i == 0 || maps[w].contains_key(key(w, c, i - 1)));
            let starts: Vec<usize> = starts.collect();
            let from = starts[rng.random_range(0..starts.len())];
            let to = rng.random_range(from + 1..=chains[c].len());
            let blocks: Vec<StoredBlock> = (from..to)
                .map(|i| blk(key(w, c, i).0, chains[c][i]))
                .collect();
            let parent = from.checked_sub(1).map(|i| key(w, c, i));
            index
                .apply_stored(ids[w], &blocks, parent, &mut maps[w])
                .expect("room");
            reference
                .apply_stored(ids[w], &blocks, parent)
                .expect("reference");
        }
        let mut removed = Vec::new();
        for c in 0..chains.len() {
            removed.extend(named(&mut rng, &maps[0], 0, c));
        }
        if rng.random_bool(0.5) {
            while index.slab.free.pop().is_some() {}
        }
        index.slab.next.store(
            (RUN_DIR * RUN_CHUNK) as u32 - rng.random_range(0..4),
            Ordering::Relaxed,
        );
        leave_words(&index, rng.random_range(0..64));

        let left = maps[0].len() - removed.len();
        index.apply_removed(ids[0], &removed, &mut maps[0]);
        reference.apply_removed(ids[0], &removed);
        if maps[0].len() != left {
            assert!(maps[0].is_empty(), "seed={seed}");
            reference.apply_cleared(ids[0]);
            if programs.is_some() {
                eprintln!("cleared {seed}");
            }
        }
        let blocks = reference.blocks();
        assert_eq!(index.debug_blocks(), blocks, "seed={seed}");
        for w in ids {
            let held = blocks.iter().filter(|block| block.0 == w).count();
            assert_eq!(index.worker_block_count(w), held, "seed={seed}");
        }
        for chain in &chains {
            let prefix = |w: u32| {
                let holds =
                    |i: &usize| blocks.iter().any(|b| (b.0, b.1, b.2) == (w, *i, chain[*i]));
                (0..chain.len()).take_while(holds).count() as u32
            };
            let expected: Vec<(u32, u32)> = ids
                .iter()
                .map(|&w| (w, prefix(w)))
                .filter(|&(_, n)| n > 0)
                .collect();
            assert_eq!(scores(&index, chain), expected, "seed={seed}");
        }
    }
}

#[test]
fn a_queued_forwarded_removal_follows_a_later_split_into_its_new_suffix() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain_w: Vec<StoredBlock> = (0..9).map(|i| blk(1 + i as u64, content(759, i))).collect();
    let chain_v: Vec<StoredBlock> = (0..9)
        .map(|i| blk(101 + i as u64, content(759, i)))
        .collect();
    let mut reference = ReferenceIndexer::new();
    index.apply_stored(w, &chain_w, None, &mut mw).expect("w");
    index.apply_stored(v, &chain_v, None, &mut mv).expect("v");
    reference.apply_stored(w, &chain_w, None).expect("ref w");
    reference.apply_stored(v, &chain_v, None).expect("ref v");
    let cuts = [chain_v[0].seq_hash, chain_v[4].seq_hash];
    index.apply_removed(v, &cuts, &mut mv);
    reference.apply_removed(v, &cuts);
    for p in [1usize, 5] {
        index
            .apply_stored(
                v,
                &chain_v[p + 1..p + 2],
                Some(chain_v[p].seq_hash),
                &mut mv,
            )
            .expect("direct");
    }

    let w_gone = [chain_w[3].seq_hash, chain_w[7].seq_hash];
    let mut refs = Vec::new();
    mw.remove_all(&w_gone, |at| refs.push(packed(at)));
    refs.sort_unstable();
    let run0 = unpacked(refs[0]).run;
    let removal = Removal {
        run: run0,
        generation: index.slab.run(run0).generation(),
        base: 0,
        blocks: &refs,
    };
    let (mut todo, mut freed) = (InlineTwo::Empty, FreedRuns::Empty);
    assert!(!index.remove_from_run(w, removal, &mut todo, &mut freed));
    assert_eq!(todo.as_slice().len(), 2);

    let v_gone = [chain_v[2].seq_hash, chain_v[6].seq_hash];
    let splits_before = index.stats().splits_by_hole;
    index.apply_removed(v, &v_gone, &mut mv);
    reference.apply_removed(v, &v_gone);
    assert_eq!(index.stats().splits_by_hole - splits_before, 2);

    while let Some(item) = todo.pop() {
        assert!(!index.remove_from_run(w, item, &mut todo, &mut freed));
        index.recycle(&mut freed);
    }
    reference.apply_removed(w, &w_gone);
    assert_eq!(index.stats().splits_by_hole - splits_before, 4);
    assert_eq!(index.debug_blocks(), reference.blocks());
    assert_eq!(index.worker_block_count(w), 7);
    assert_eq!(index.worker_block_count(v), 5);
    let rest: Vec<SequenceHash> = mw.iter().map(|(h, _)| h).collect();
    index.apply_removed(w, &rest, &mut mw);
    assert_eq!(index.worker_block_count(w), 0);
}
