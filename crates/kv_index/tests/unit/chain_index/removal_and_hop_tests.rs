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

#[test]
fn a_trim_takes_the_table_its_batch_frees_in_either_order_of_the_ids() {
    for swapped in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let spare = [50, 51].map(|h| blk(h, content(h, 0)));
        for block in spare {
            index
                .apply_stored(v, &[block], None, &mut theirs)
                .expect("v");
        }
        let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(721, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        if swapped {
            index.apply_removed(v, &[spare[1].seq_hash], &mut theirs);
            index.apply_removed(v, &[spare[0].seq_hash], &mut theirs);
        }
        index.apply_removed(w, &hashes([chain[1], chain[3]]), &mut map);
        let (p, mut pm) = hold_prefix(&index, "p", &chain[..3]);
        index.apply_removed(p, &[chain[2].seq_hash], &mut pm);
        let _ = hold_prefix(&index, "q", &chain[..5]);
        let run = |i: usize| {
            let at = map.get(chain[i].seq_hash).expect("named");
            index.resolve(at).expect("held").0.run
        };
        assert_eq!(run(2) < run(4), swapped);

        drain_arena(&index);
        index.apply_removed(w, &hashes([chain[2], chain[5]]), &mut map);
        assert_eq!(index.worker_block_count(w), 2, "swapped={swapped}");
        assert!(holds(&index, w, chain[0].content_hash));
        assert!(holds(&index, w, chain[4].content_hash));
        assert_eq!(map.len(), 2);
    }
}

/// `[A, B] -> [C, D] -> [E, F]`, each named in its own run: the last has the highest id and goes first.
#[test]
fn a_trim_waits_for_the_table_that_a_run_behind_it_frees() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(727, i)));
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    cut_run(&index, v, &chain, 2);
    cut_run(&index, v, &chain, 4);
    index
        .apply_stored(w, &chain, None, &mut map)
        .expect("again");
    index.apply_removed(w, &hashes([chain[1], chain[3]]), &mut map);
    let (p, mut pm) = hold_prefix(&index, "p", &chain[..3]);
    index.apply_removed(p, &[chain[2].seq_hash], &mut pm);
    let _ = hold_prefix(&index, "q", &chain[..5]);
    let run = |i: usize| map.get(chain[i].seq_hash).expect("named").run;
    assert!(run(2) < run(4) && run(4) == run(5));

    drain_arena(&index);
    index.apply_removed(w, &hashes([chain[2], chain[5]]), &mut map);
    assert_eq!(index.worker_block_count(w), 2);
    assert!(holds(&index, w, chain[0].content_hash));
    assert!(holds(&index, w, chain[4].content_hash));
}

#[test]
fn a_split_without_a_run_id_waits_for_the_id_its_batch_frees_in_either_order_of_the_ids() {
    for leaf_first in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let mut map = ChainBlockMap::default();
        let leaf = [blk(20, content(722, 9))];
        let chain = [0, 1, 2].map(|i| blk(1 + i as u64, content(722, i)));
        let mut stores = [&chain[..], &leaf[..]];
        if leaf_first {
            stores.reverse();
        }
        for blocks in stores {
            index.apply_stored(w, blocks, None, &mut map).expect("w");
        }
        index
            .slab
            .next
            .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
        index.apply_removed(w, &hashes([chain[1], leaf[0]]), &mut map);
        assert_eq!(index.worker_block_count(w), 2, "leaf_first={leaf_first}");
        assert!(holds(&index, w, chain[0].content_hash));
        assert!(holds(&index, w, chain[2].content_hash));
        assert_eq!(map.len(), 2);
    }
}

/// `w` holds a leaf and `[A] -> [B, C, D]`, `C` named in its own run and `B` through the first.
#[test]
fn the_cuts_of_one_run_wait_together_for_the_one_run_id_their_batch_frees() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let mut map = ChainBlockMap::default();
    let leaf = blk(20, content(731, 9));
    let chain = [0, 1, 2, 3].map(|i| blk(1 + i as u64, content(731, i)));
    for blocks in [&[leaf][..], &chain] {
        index.apply_stored(w, blocks, None, &mut map).expect("w");
    }
    cut_run(&index, v, &chain, 1);
    index
        .apply_stored(w, &chain[3..], Some(chain[2].seq_hash), &mut map)
        .expect("D again");
    let [b, c] = [chain[1], chain[2]].map(|block| map.get(block.seq_hash).expect("named"));
    assert!(b.run != c.run && index.resolve(b).expect("held").0.run == c.run);

    leave_run_ids(&index, 0);
    index.apply_removed(w, &hashes([chain[2], chain[1], leaf]), &mut map);
    assert_eq!(index.worker_block_count(w), 2);
    assert!(holds(&index, w, chain[0].content_hash));
    assert!(holds(&index, w, chain[3].content_hash));
}

/// `[Z, A] -> [B, C]` and `[X, Y]`: `C` has to go before `B` can, and that frees the id for `Y`.
#[test]
fn a_cut_waits_for_the_run_id_that_another_waiting_cut_frees() {
    for with_a in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let mut map = ChainBlockMap::default();
        let chain = [0, 1, 2, 3].map(|i| blk(1 + i as u64, content(732, i)));
        let pair = [0, 1].map(|i| blk(20 + i as u64, content(733, i)));
        for blocks in [&chain[..], &pair] {
            index.apply_stored(w, blocks, None, &mut map).expect("w");
        }
        cut_run(&index, v, &chain, 2);
        index
            .apply_stored(w, &chain[2..3], Some(chain[1].seq_hash), &mut map)
            .expect("B again");
        let [a, b, c, x] = [chain[1], chain[2], chain[3], pair[0]]
            .map(|block| map.get(block.seq_hash).expect("named").run);
        assert!(c == a && a < x && x < b);

        leave_run_ids(&index, 0);
        let mut removed = hashes([chain[2], chain[3], pair[0], chain[1]]).to_vec();
        removed.truncate(3 + usize::from(with_a));
        index.apply_removed(w, &removed, &mut map);
        assert_eq!(index.worker_block_count(w), 6 - removed.len());
        assert!(holds(&index, w, chain[0].content_hash));
        assert!(holds(&index, w, pair[1].content_hash));
    }
}

/// The batch frees one entry table. To split `A` from `B` gives it back; the last run keeps it.
#[test]
fn a_waiting_split_goes_before_the_waiting_trim_that_keeps_the_table_both_need() {
    let index = ChainIndex::with_max_workers(16);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2, 3, 4].map(|i| blk(1 + i as u64, content(735, i)));
    let last = [0, 1, 2, 3, 4].map(|i| blk(20 + i as u64, content(736, i)));
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    index.apply_removed(w, &[chain[2].seq_hash], &mut map);
    let _ = hold_prefix(&index, "q1", &chain[..2]);
    let _ = hold_prefix(&index, "q2", &chain[..2]);
    index.apply_stored(w, &last, None, &mut map).expect("w");
    index.apply_removed(w, &[chain[4].seq_hash], &mut map);
    let (p1, mut pm1) = hold_prefix(&index, "p1", &chain[..4]);
    let (p2, mut pm2) = hold_prefix(&index, "p2", &chain[..4]);
    index.apply_removed(p1, &[chain[3].seq_hash], &mut pm1);
    index.apply_removed(p2, &[chain[3].seq_hash], &mut pm2);
    let _ = hold_prefix(&index, "r1", &last[..3]);
    let _ = hold_prefix(&index, "r2", &last[..3]);

    leave_run_ids(&index, 0);
    drain_arena(&index);
    index.apply_removed(w, &hashes([chain[0], chain[3], last[3], last[4]]), &mut map);
    assert_eq!(index.worker_block_count(w), 4);
    for kept in [&chain[1], &last[0], &last[1], &last[2]] {
        assert!(holds(&index, w, kept.content_hash));
    }
}

/// To split the last run takes a record table of two slots: the third split of the other frees one.
#[test]
fn a_waiting_split_takes_the_record_table_that_another_split_outgrew() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2, 3, 4, 5, 6].map(|i| blk(1 + i as u64, content(737, i)));
    let last = [0, 1].map(|i| blk(20 + i as u64, content(738, i)));
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    for block in [chain[5], chain[3]] {
        index.apply_removed(w, &[block.seq_hash], &mut map);
    }
    index.apply_stored(w, &last, None, &mut map).expect("w");

    let tables = [8, 4, 4].map(|slots| index.arena.alloc_table(slots).expect("room"));
    let entries = index.arena.alloc_partials(2).expect("room");
    drain_arena(&index);
    for table in tables {
        index.arena.free_table(table);
    }
    index.arena.free_partials(entries);
    index.apply_removed(w, &hashes([chain[1], last[0]]), &mut map);
    assert_eq!(index.worker_block_count(w), 5);
    assert!(holds(&index, w, last[1].content_hash));
}

/// The last run needs an entry table of two slots: the third entry of the other run frees one.
#[test]
fn a_waiting_trim_takes_the_entry_table_that_another_trim_outgrew() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2].map(|i| blk(1 + i as u64, content(739, i)));
    let last = [0, 1].map(|i| blk(20 + i as u64, content(740, i)));
    for blocks in [&chain[..], &last] {
        index.apply_stored(w, blocks, None, &mut map).expect("w");
    }
    for name in ["u", "v"] {
        let other = index.intern_worker(name).expect("other");
        let mut theirs = ChainBlockMap::default();
        index
            .apply_stored(other, &chain, None, &mut theirs)
            .expect("other");
        index.apply_removed(other, &[chain[2].seq_hash], &mut theirs);
    }

    let _ = hold_prefix(&index, "p", &last[..1]);
    let entries = index.arena.alloc_partials(8).expect("room");
    drain_arena(&index);
    index.arena.free_partials(entries);
    index.apply_removed(w, &hashes([chain[2], last[1]]), &mut map);
    assert_eq!(index.worker_block_count(w), 3);
    assert!(holds(&index, w, last[0].content_hash));
}

/// Two run kinds trade one table: pass 2 reverses pass 1, so `n` pairs need `n + 1` passes.
#[test]
fn a_batch_whose_cuts_hand_a_table_back_and_forth_gives_up_after_eight_passes() {
    for (pairs, kept) in [(7, true), (8, false)] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let mut map = ChainBlockMap::default();
        let mut others = ["a", "b", "c", "d"].map(|name| {
            let id = index.intern_worker(name).expect("other");
            (id, ChainBlockMap::default())
        });
        let mut last = Vec::new();
        for run in 0..2 * pairs {
            let chain = [0, 1, 2].map(|i| blk((10 * run + i) as u64, content(800 + run as u64, i)));
            index.apply_stored(w, &chain, None, &mut map).expect("w");
            last.push(chain[2].seq_hash);
            let mut turn = |other: usize| {
                let (id, theirs) = &mut others[other];
                if theirs.contains_key(chain[0].seq_hash) {
                    index.apply_removed(*id, &[chain[0].seq_hash], theirs);
                } else {
                    let stored = index.apply_stored(*id, &chain[..1], None, theirs);
                    stored.expect("other");
                }
            };
            if run < pairs {
                // Eight slots, all used, and one entry.
                [0, 1, 2].into_iter().for_each(&mut turn);
                (0..10).for_each(|_| turn(2));
                [2, 1].into_iter().for_each(&mut turn);
            } else {
                // Four slots, all used, and three entries.
                [0, 1, 1, 1, 2, 3, 3].into_iter().for_each(&mut turn);
            }
        }
        let table = index.arena.alloc_partials(8).expect("room");
        drain_arena(&index);
        index.arena.free_partials(table);
        index.apply_removed(w, &last, &mut map);
        let held = if kept { 4 * pairs } else { 0 };
        assert_eq!(index.worker_block_count(w), held);
    }
}

/// What `w` holds of a chain that `v` cut and has `kept` of, after a batch through its first run.
fn held_after_forwarded_cuts(
    (len, cuts, kept, peers): (usize, [usize; 2], &[usize], &[usize]),
    removed: &[usize],
    (ids, words): (u32, usize),
    swapped: bool,
) -> usize {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
    let spare = [50, 51].map(|h| blk(h, content(h, 0)));
    for block in spare {
        index
            .apply_stored(v, &[block], None, &mut theirs)
            .expect("v");
    }
    let chain: Vec<StoredBlock> = (0..len)
        .map(|i| blk(1 + i as u64, content(734, i)))
        .collect();
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    index.apply_stored(v, &chain, None, &mut theirs).expect("v");
    if swapped {
        index.apply_removed(v, &[spare[1].seq_hash], &mut theirs);
        index.apply_removed(v, &[spare[0].seq_hash], &mut theirs);
    }
    let before = cuts.map(|at| chain[at - 1].seq_hash);
    index.apply_removed(v, &before, &mut theirs);
    let let_go = (0..len).filter(|i| !kept.contains(i));
    let let_go: Vec<SequenceHash> = let_go.map(|i| chain[i].seq_hash).collect();
    index.apply_removed(v, &let_go, &mut theirs);
    for (k, &prefix) in peers.iter().enumerate() {
        let _ = hold_prefix(&index, &format!("p{k}"), &chain[..prefix]);
    }
    let run = |i: usize| {
        let at = map.get(chain[i].seq_hash).expect("named");
        index.resolve(at).expect("held").0.run
    };
    assert_eq!(run(cuts[0]) < run(cuts[1]), swapped);

    leave_run_ids(&index, ids);
    drain_arena(&index);
    leave_words(&index, words);
    let removed: Vec<SequenceHash> = removed.iter().map(|&i| chain[i].seq_hash).collect();
    index.apply_removed(w, &removed, &mut map);
    index.worker_block_count(w)
}

#[test]
fn forwarded_runs_go_in_the_order_that_leaves_most_room_in_either_order_of_the_ids() {
    let (records, children, entries) = (2 + 2 * 2, 2 + 2 * 4, 2 + 2);
    let one_split = records + children;
    let cases: [(_, &[usize], _); 6] = [
        // `[A] -> [B, C] -> [D, E]`: to split the second frees the entry table that `D` needs,
        (
            (5, [1, 3], &[1, 3, 4][..], &[2, 4][..]),
            &[1, 4],
            (2, one_split + children),
        ),
        // and to split the third the one that `B` needs.
        ((5, [1, 3], &[3], &[4, 2]), &[2, 3], (1, one_split)),
        // To split the second frees the child table that names the third, which the third can use.
        ((5, [1, 3], &[], &[]), &[1, 3], (2, 2 * one_split)),
        (
            (6, [1, 4], &[], &[2]),
            &[2, 4],
            (2, 2 * one_split + entries),
        ),
        // `[A] -> [B, C] -> [D, E, F]`: `F` is the end of its run, but `D` splits it.
        (
            (6, [1, 3], &[1, 3, 4, 5], &[]),
            &[1, 3, 5],
            (2, 2 * one_split + children),
        ),
        // `[A] -> [B, C, D, E] -> [F]`: the end of the last frees the id that splits the second.
        (
            (6, [1, 5], &[], &[2]),
            &[2, 3, 5],
            (0, 2 * records + entries + 2),
        ),
    ];
    for (chain, removed, room) in cases {
        for swapped in [false, true] {
            let held = held_after_forwarded_cuts(chain, removed, room, swapped);
            assert_eq!(
                held,
                chain.0 - removed.len(),
                "{chain:?} {removed:?} {swapped}"
            );
        }
    }
}

#[test]
fn duplicate_names_do_not_hide_a_forwarded_split_in_either_order_of_the_ids() {
    let (records, children) = (2 + 2 * 2, 2 + 2 * 4);
    for swapped in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let spare = [50, 51].map(|h| blk(h, content(h, 0)));
        for block in spare {
            index
                .apply_stored(v, &[block], None, &mut theirs)
                .expect("v");
        }
        let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(741, i)));
        let twin = blk(99, chain[3].content_hash);
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index
            .apply_stored(w, &[twin], Some(chain[2].seq_hash), &mut map)
            .expect("twin");
        index.apply_stored(v, &chain, None, &mut theirs).expect("v");
        if swapped {
            index.apply_removed(v, &[spare[1].seq_hash], &mut theirs);
            index.apply_removed(v, &[spare[0].seq_hash], &mut theirs);
        }
        index.apply_removed(v, &hashes([chain[0], chain[2]]), &mut theirs);
        let run = |i: usize| {
            index
                .resolve(map.get(chain[i].seq_hash).expect("named"))
                .expect("held")
                .0
                .run
        };
        assert_eq!(run(1) < run(3), swapped);

        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, 2 * (records + children) + children);
        index.apply_removed(w, &hashes([chain[1], chain[3], twin, chain[5]]), &mut map);
        assert_eq!(index.worker_block_count(w), 3, "swapped={swapped}");
        for kept in [0, 2, 4] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }
}

#[test]
fn a_second_forwarding_hop_still_ranks_its_split_ahead_of_a_trim_in_either_order_of_the_ids() {
    let (records, children) = (2 + 2 * 2, 2 + 2 * 4);
    for swapped in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let spare = [50, 51, 52].map(|h| blk(h, content(h, 0)));
        for block in spare {
            index
                .apply_stored(v, &[block], None, &mut theirs)
                .expect("v");
        }
        let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(742, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index.apply_stored(v, &chain, None, &mut theirs).expect("v");
        if swapped {
            for block in spare.iter().rev() {
                index.apply_removed(v, &[block.seq_hash], &mut theirs);
            }
        }
        index.apply_removed(v, &hashes([chain[0], chain[2]]), &mut theirs);
        index.apply_removed(v, &[chain[3].seq_hash], &mut theirs);
        index.apply_removed(v, &hashes([chain[1], chain[5]]), &mut theirs);
        let _ = hold_prefix(&index, "p1", &chain[..2]);
        let _ = hold_prefix(&index, "p2", &chain[..5]);
        let run = |i: usize| {
            index
                .resolve(map.get(chain[i].seq_hash).expect("named"))
                .expect("held")
                .0
                .run
        };
        assert!(run(1) != run(3) && run(3) != run(4));
        assert_eq!(run(1) > run(4), swapped);

        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, records + children);
        index.apply_removed(w, &hashes([chain[2], chain[4]]), &mut map);
        assert_eq!(index.worker_block_count(w), 4, "swapped={swapped}");
        for kept in [0, 1, 3, 5] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }
}

#[test]
fn a_forwarded_trim_that_grows_an_entry_table_runs_ahead_of_a_first_entry_in_either_order_of_the_ids(
) {
    for swapped in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let spare = [50, 51].map(|h| blk(h, content(h, 0)));
        for block in spare {
            index
                .apply_stored(v, &[block], None, &mut theirs)
                .expect("v");
        }
        let chain = [0, 1, 2, 3, 4].map(|i| blk(1 + i as u64, content(743, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index.apply_stored(v, &chain, None, &mut theirs).expect("v");
        if swapped {
            index.apply_removed(v, &[spare[1].seq_hash], &mut theirs);
            index.apply_removed(v, &[spare[0].seq_hash], &mut theirs);
        }
        index.apply_removed(v, &hashes([chain[0], chain[2]]), &mut theirs);
        index.apply_cleared(v, &mut theirs);
        let _ = hold_prefix(&index, "p", &chain[..2]);
        for name in ["u1", "u2"] {
            let _ = hold_prefix(&index, name, &chain[..4]);
        }
        let run = |i: usize| {
            index
                .resolve(map.get(chain[i].seq_hash).expect("named"))
                .expect("held")
                .0
                .run
        };
        assert_eq!(run(1) < run(3), swapped);

        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, 2 + 8);
        index.apply_removed(w, &hashes([chain[2], chain[4]]), &mut map);
        assert_eq!(index.worker_block_count(w), 3, "swapped={swapped}");
        for kept in [0, 1, 3] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }
}

#[test]
fn a_forwarded_trim_that_grows_an_entry_table_runs_ahead_of_a_plain_split() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let mut map = ChainBlockMap::default();
    let chain = [0, 1, 2, 3, 4, 5, 6].map(|i| blk(1 + i as u64, content(746, i)));
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    for at in [2, 1, 4] {
        cut_run(&index, v, &chain, at);
    }
    let _ = hold_prefix(&index, "p", &chain[..5]);
    for name in ["u1", "u2"] {
        let _ = hold_prefix(&index, name, &chain[..3]);
    }
    leave_run_ids(&index, 2);
    drain_arena(&index);
    leave_words(&index, 26);
    index.apply_removed(w, &hashes([chain[1], chain[3], chain[5]]), &mut map);
    assert_eq!(index.worker_block_count(w), 4);
    for kept in [0, 2, 4, 6] {
        assert!(holds(&index, w, chain[kept].content_hash));
    }

    for swapped in [false, true] {
        let index = ChainIndex::with_max_workers(8);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let spare = [50, 51].map(|h| blk(h, content(h, 0)));
        for block in spare {
            index
                .apply_stored(v, &[block], None, &mut theirs)
                .expect("v");
        }
        let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(747, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index.apply_stored(v, &chain, None, &mut theirs).expect("v");
        if swapped {
            index.apply_removed(v, &[spare[1].seq_hash], &mut theirs);
            index.apply_removed(v, &[spare[0].seq_hash], &mut theirs);
        }
        index.apply_removed(v, &hashes([chain[0], chain[3]]), &mut theirs);
        index.apply_cleared(v, &mut theirs);
        let _ = hold_prefix(&index, "p", &chain[..2]);
        for name in ["u1", "u2"] {
            let _ = hold_prefix(&index, name, &chain[..5]);
        }
        let run = |i: usize| {
            index
                .resolve(map.get(chain[i].seq_hash).expect("named"))
                .expect("held")
                .0
                .run
        };
        assert_eq!(run(1) < run(4), swapped);

        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, 36);
        index.apply_removed(w, &hashes([chain[2], chain[5]]), &mut map);
        assert_eq!(index.worker_block_count(w), 4, "swapped={swapped}");
        for kept in [0, 1, 3, 4] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }

    for swapped in [false, true] {
        let index = ChainIndex::with_max_workers(16);
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
        let spare = [50, 51].map(|h| blk(h, content(h, 0)));
        for block in spare {
            index
                .apply_stored(v, &[block], None, &mut theirs)
                .expect("v");
        }
        let chain = [0, 1, 2, 3, 4].map(|i| blk(1 + i as u64, content(749, i)));
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index.apply_stored(v, &chain, None, &mut theirs).expect("v");
        if swapped {
            index.apply_removed(v, &[spare[1].seq_hash], &mut theirs);
            index.apply_removed(v, &[spare[0].seq_hash], &mut theirs);
        }
        index.apply_removed(v, &hashes([chain[0], chain[2]]), &mut theirs);
        index.apply_cleared(v, &mut theirs);
        for name in ["u1", "u2"] {
            let _ = hold_prefix(&index, name, &chain[..2]);
        }
        for name in ["q1", "q2", "q3"] {
            let _ = hold_prefix(&index, name, &chain[..4]);
        }
        leave_run_ids(&index, 2);
        drain_arena(&index);
        leave_words(&index, 16);
        index.apply_removed(w, &hashes([chain[2], chain[3]]), &mut map);
        assert_eq!(index.worker_block_count(w), 3, "swapped={swapped}");
        for kept in [0, 1, 4] {
            assert!(holds(&index, w, chain[kept].content_hash));
        }
    }
}

#[test]
fn multi_target_forwarding_skips_a_recycled_run_before_following_its_records() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain = [0, 1, 2, 3, 4, 5].map(|i| blk(1 + i as u64, content(744, i)));
    let stale = blk(90, chain[4].content_hash);
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    index
        .apply_stored(w, &[stale], Some(chain[3].seq_hash), &mut map)
        .expect("stale");
    index.apply_stored(v, &chain, None, &mut theirs).expect("v");
    index.apply_removed(v, &hashes([chain[0], chain[2]]), &mut theirs);
    index.apply_cleared(v, &mut theirs);
    let tail_id = index
        .resolve(map.get(chain[3].seq_hash).expect("tail"))
        .expect("held")
        .0
        .run;
    index.apply_removed(w, &hashes([chain[3], chain[4], chain[5]]), &mut map);
    let fresh = [0, 1, 2].map(|i| blk(20 + i as u64, content(745, i)));
    index
        .apply_stored(w, &fresh, None, &mut map)
        .expect("fresh");
    assert_eq!(map.get(fresh[0].seq_hash).expect("reused").run, tail_id);
    cut_run(&index, v, &fresh, 1);

    index.apply_removed(w, &hashes([chain[2], stale]), &mut map);
    assert!(holds(&index, w, fresh[1].content_hash));
    assert_eq!(index.worker_block_count(w), 5);
}

/// `w` holds `[A, B] -> [C, D]`, `C` named in its own run and `D` through the first, and `[K, L]`.
/// The batch names every block, so no name leads a clear to one that a refused cut leaves behind.
fn held_after_cuts_that_wait(frees_partials: bool) -> usize {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut map, mut theirs) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain = [0, 1, 2, 3].map(|i| blk(1 + i as u64, content(723, i)));
    let last = [4, 5].map(|i| blk(1 + i as u64, content(724, i)));

    // `[K]` has the lowest id and goes last: what it frees is for the second try alone.
    index.apply_stored(w, &last, None, &mut map).expect("K, L");
    if frees_partials {
        // `[C, D]` is cut off into a freed id, a lower one than `[A, B]` has: `D` is refused first.
        index
            .apply_stored(v, &[blk(50, content(725, 0))], None, &mut theirs)
            .expect("spare");
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        index.apply_cleared(v, &mut theirs);
        cut_run(&index, v, &chain, 2);
        let (p, mut pm) = hold_prefix(&index, "p", &last[..1]);
        index.apply_removed(w, &[last[1].seq_hash], &mut map);
        index.apply_removed(p, &[last[0].seq_hash], &mut pm);
    } else {
        index.apply_stored(w, &chain, None, &mut map).expect("w");
        cut_run(&index, v, &chain, 2);
        cut_run(&index, v, &last, 1);
    }
    let _ = hold_prefix(&index, "q", &chain[..3]);
    index
        .apply_stored(w, &chain[2..3], Some(chain[1].seq_hash), &mut map)
        .expect("C in its own run");
    let [a, c, d, k] = [chain[0], chain[2], chain[3], last[0]]
        .map(|block| map.get(block.seq_hash).expect("named").run);
    assert!(d == a && c != a && k < a.min(c));
    assert_eq!(c < a, frees_partials);

    drain_arena(&index);
    let all: Vec<SequenceHash> = map.iter().map(|(name, _)| name).collect();
    index.apply_removed(w, &all, &mut map);
    assert!(map.is_empty());
    let held = index.debug_blocks().iter().filter(|b| b.0 == w).count();
    assert_eq!(index.worker_block_count(w), held);
    held
}

#[test]
fn a_waiting_trim_leaves_nothing_that_no_name_leads_to() {
    assert_eq!(held_after_cuts_that_wait(false), 0);
}

#[test]
fn a_waiting_split_leaves_nothing_that_no_name_leads_to() {
    assert_eq!(held_after_cuts_that_wait(true), 0);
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
fn concurrent_split_of_forwarded_run_never_drops_its_removal() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let runs = 64usize;
    let len = 1 + 4 * runs;
    for round in 0..200u64 {
        let base = 10_000 + round * 1024;
        let chain_w: Vec<StoredBlock> = (0..len)
            .map(|i| blk(base + i as u64, content(base + i as u64, 0)))
            .collect();
        let chain_v: Vec<StoredBlock> = (0..len)
            .map(|i| blk(base + 512 + i as u64, content(base + i as u64, 0)))
            .collect();
        let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
        index.apply_stored(w, &chain_w, None, &mut mw).expect("w");
        index.apply_stored(v, &chain_v, None, &mut mv).expect("v");
        let cuts: Vec<SequenceHash> = (0..runs).map(|j| chain_v[4 * j].seq_hash).collect();
        index.apply_removed(v, &cuts, &mut mv);
        let run0 = mw.get(chain_w[0].seq_hash).expect("root").run;
        let (mut w_mids, mut v_mids) = (Vec::with_capacity(runs), Vec::with_capacity(runs));
        for j in 0..runs {
            let p = 4 * j + 1;
            index
                .apply_stored(
                    v,
                    &chain_v[p + 1..p + 2],
                    Some(chain_v[p].seq_hash),
                    &mut mv,
                )
                .expect("direct");
            let w_off = 1 + (round as usize & 1);
            let w_ref = mw.get(chain_w[p + w_off].seq_hash).expect("w target");
            let v_ref = mv.get(chain_v[p + 1].seq_hash).expect("v mid");
            assert_eq!(w_ref.run, run0);
            assert_ne!(v_ref.run, run0);
            w_mids.push(chain_w[p + w_off].seq_hash);
            v_mids.push(chain_v[p + 1].seq_hash);
        }
        let splits_before = index.stats().splits_by_hole;
        let ready = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let peer = scope.spawn(|| {
                ready.fetch_add(1, Ordering::Release);
                while ready.load(Ordering::Acquire) < 2 {
                    std::thread::yield_now();
                }
                index.apply_removed(v, &v_mids, &mut mv);
            });
            ready.fetch_add(1, Ordering::Release);
            while ready.load(Ordering::Acquire) < 2 {
                std::thread::yield_now();
            }
            index.apply_removed(w, &w_mids, &mut mw);
            peer.join().expect("peer");
        });
        let want_splits = runs * (1 + (round as usize & 1));
        assert_eq!(index.stats().splits_by_hole - splits_before, want_splits);
        assert_eq!(index.worker_block_count(w), len - runs, "round={round}");
        assert_eq!(index.worker_block_count(v), len - 2 * runs, "round={round}");
        let query: Vec<ContentHash> = chain_w[..4].iter().map(|b| b.content_hash).collect();
        let want_score = 2 + (round as u32 & 1);
        assert_eq!(
            scores(&index, &query),
            vec![(w, want_score)],
            "round={round}"
        );
        let rest: Vec<SequenceHash> = mw.iter().map(|(h, _)| h).collect();
        index.apply_removed(w, &rest, &mut mw);
        assert_eq!(index.worker_block_count(w), 0, "leaked on round={round}");
        index.apply_cleared(v, &mut mv);
    }
}

#[test]
fn queued_forwarded_slice_follows_a_split_made_after_ranking() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain_w: Vec<StoredBlock> = (0..9).map(|i| blk(1 + i as u64, content(748, i))).collect();
    let chain_v: Vec<StoredBlock> = (0..9)
        .map(|i| blk(101 + i as u64, content(748, i)))
        .collect();
    index.apply_stored(w, &chain_w, None, &mut mw).expect("w");
    index.apply_stored(v, &chain_v, None, &mut mv).expect("v");
    index.apply_removed(v, &[chain_v[0].seq_hash, chain_v[4].seq_hash], &mut mv);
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

    let mut refs = Vec::new();
    mw.remove_all(&[chain_w[3].seq_hash, chain_w[7].seq_hash], |at| {
        refs.push(packed(at));
    });
    refs.sort_unstable();
    let run0 = unpacked(refs[0]).run;
    let removal = Removal {
        run: (run0, index.slab.run(run0).generation()),
        base: 0,
        blocks: &refs,
    };
    let (mut todo, mut freed, mut later) = (InlineTwo::Empty, FreedRuns::Empty, Vec::new());
    let (_, moved) = index.remove_from_run(w, removal, &mut todo, &mut freed, &mut later);
    assert!(moved && todo.as_slice().len() == 2 && later.is_empty());

    let splits_before = index.stats().splits_by_hole;
    index.apply_removed(v, &[chain_v[2].seq_hash, chain_v[6].seq_hash], &mut mv);
    assert_eq!(index.stats().splits_by_hole - splits_before, 2);

    while let Some(item) = todo.pop() {
        index.remove_from_run(w, item, &mut todo, &mut freed, &mut later);
        index.recycle(&mut freed);
    }
    assert!(later.is_empty());
    assert_eq!(index.worker_block_count(w), 7);
    assert_eq!(index.worker_block_count(v), 5);
    for i in 0..9 {
        assert_eq!(holds(&index, w, chain_w[i].content_hash), i != 3 && i != 7);
        assert_eq!(
            holds(&index, v, chain_v[i].content_hash),
            !matches!(i, 0 | 2 | 4 | 6)
        );
    }
    let rest: Vec<SequenceHash> = mw.iter().map(|(h, _)| h).collect();
    index.apply_removed(w, &rest, &mut mw);
    assert_eq!(index.worker_block_count(w), 0);
}
