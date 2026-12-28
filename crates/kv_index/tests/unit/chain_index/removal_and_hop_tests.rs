use std::{
    sync::{Arc, Barrier},
    thread,
};

use super::*;

fn blk(h: u64, c: ContentHash) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: c,
    }
}

/// Leave exactly `slots` run ids to take.
fn leave_slots(index: &ChainIndex, slots: u32) {
    assert_eq!(index.stats().runs_free, 0);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32 - slots, Ordering::Relaxed);
}

fn holds(index: &ChainIndex, worker: u32, content: ContentHash) -> bool {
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

    // Path 1: `apply_stored` moving stale twin `t` alongside `X`, `P`, `Q` while `[Y]` holds R4.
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

    // Path 2: direct `apply_removed` of `[t, X, P, Q]` under the same setup.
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

    // Multi-run removal ignores `GONE` entries alongside live runs.
    let live_y = rm_map.get(SequenceHash(77)).expect("Y ref");
    assert!(!rm.apply_removals(
        wr,
        vec![
            BlockRef {
                run: GONE,
                offset: 0,
            },
            live_y,
        ],
    ));
    assert_eq!(rm.worker_block_count(wr), 3);
}

#[test]
fn multi_run_removal_reclaims_vacated_leaf_before_split_at_full_slab() {
    let ca = content(702, 0);
    let cb = content(702, 1);
    let cc = content(702, 2);
    let cd = content(702, 3);

    // Direct `apply_removed` of leaf `R1` ([B:2]) and hole in `R2` ([C:3, D:4]) at full slab.
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    index
        .apply_stored(w, &[blk(2, cb)], None, &mut map)
        .expect("R1");
    index
        .apply_stored(w, &[blk(3, cc), blk(4, cd)], None, &mut map)
        .expect("R2");
    leave_slots(&index, 0);
    index.apply_removed(w, &[SequenceHash(2), SequenceHash(3)], &mut map);
    assert_eq!(index.worker_block_count(w), 1);
    assert_eq!(map.len(), 1);
    assert!(index.debug_blocks().iter().any(|&(_, _, c, _)| c == cd));

    // Full-slab multi-run removal with NO vacated leaf still reports `forgot = true` and clears.
    let no_leaf = ChainIndex::with_max_workers(8);
    let wn = no_leaf.intern_worker("wn").expect("wn");
    let mut mn = ChainBlockMap::default();
    no_leaf
        .apply_stored(wn, &[blk(1, ca), blk(2, cb)], None, &mut mn)
        .expect("AB");
    no_leaf
        .apply_stored(wn, &[blk(3, cc), blk(4, cd)], None, &mut mn)
        .expect("CD");
    leave_slots(&no_leaf, 0);
    no_leaf.apply_removed(wn, &[SequenceHash(1), SequenceHash(3)], &mut mn);
    assert_eq!(no_leaf.worker_block_count(wn), 0);
    assert!(mn.is_empty());

    // Single-run removal forwarded to a split-needing run and a vacated leaf at a full slab.
    let fwd = ChainIndex::with_max_workers(8);
    let wf = fwd.intern_worker("wf").expect("wf");
    let vf = fwd.intern_worker("vf").expect("vf");
    let (mut mwf, mut mvf) = (ChainBlockMap::default(), ChainBlockMap::default());
    let ce = content(702, 4);
    let five = [
        blk(10, ca),
        blk(11, cb),
        blk(12, cc),
        blk(13, cd),
        blk(14, ce),
    ];
    let v_five = [
        blk(20, ca),
        blk(21, cb),
        blk(22, cc),
        blk(23, cd),
        blk(24, ce),
    ];
    fwd.apply_stored(wf, &five, None, &mut mwf).expect("wf");
    fwd.apply_stored(vf, &v_five, None, &mut mvf).expect("vf");
    // v splits `five` into R1=[ca], R2=[cb, cc], R3=[cd, ce] (leaf), then drops R3.
    fwd.apply_removed(vf, &[SequenceHash(20)], &mut mvf);
    fwd.apply_removed(vf, &[SequenceHash(22)], &mut mvf);
    fwd.apply_removed(vf, &[SequenceHash(23), SequenceHash(24)], &mut mvf);
    leave_slots(&fwd, 0);
    // wf removes cb (hole in R2 -> needs split) and cd,ce (vacates leaf R3) via stale R1 refs.
    fwd.apply_removed(
        wf,
        &[SequenceHash(11), SequenceHash(13), SequenceHash(14)],
        &mut mwf,
    );
    assert_eq!(fwd.worker_block_count(wf), 2);
    assert!(fwd
        .debug_blocks()
        .iter()
        .any(|&(wk, _, c, _)| wk == wf && c == ca));
    assert!(fwd
        .debug_blocks()
        .iter()
        .any(|&(wk, _, c, _)| wk == wf && c == cc));
}

#[test]
fn four_thread_full_slab_move_with_concurrent_split_never_clears_worker() {
    let ca = content(703, 0);
    let cb = content(703, 1);
    let cc = content(703, 2);
    let cd = content(703, 3);

    for trial in 0..250usize {
        let index = Arc::new(ChainIndex::with_max_workers(8));
        let w = index.intern_worker("w").expect("w");
        let v = index.intern_worker("v").expect("v");
        let u = index.intern_worker("u").expect("u");
        let (mut mw, mut mv, mut mu) = (
            ChainBlockMap::default(),
            ChainBlockMap::default(),
            ChainBlockMap::default(),
        );
        index
            .apply_stored(w, &[blk(2, cb)], None, &mut mw)
            .expect("B:2");
        index
            .apply_stored(w, &[blk(3, cc), blk(4, cd)], None, &mut mw)
            .expect("CD");
        index
            .apply_stored(w, &[blk(1, ca), blk(5, cb)], None, &mut mw)
            .expect("AB");
        index
            .apply_stored(
                v,
                &[blk(101, ca), blk(102, cb), blk(103, cc)],
                None,
                &mut mv,
            )
            .expect("V ABC");
        index
            .apply_stored(u, &[blk(201, ca), blk(202, cb)], None, &mut mu)
            .expect("U AB");
        leave_slots(&index, 1);

        let barrier = Arc::new(Barrier::new(4));
        let spin = (trial % 32) * 8;

        let (idx_v, bar_v) = (Arc::clone(&index), Arc::clone(&barrier));
        let tv = thread::spawn(move || {
            bar_v.wait();
            for _ in 0..spin {
                std::hint::spin_loop();
            }
            idx_v.apply_removed(v, &[SequenceHash(101)], &mut mv);
        });

        let (idx_r, bar_r) = (Arc::clone(&index), Arc::clone(&barrier));
        let tr = thread::spawn(move || {
            bar_r.wait();
            for _ in 0..8 {
                let _ = idx_r.find_matches(&[ca, cb, cc], false);
                let _ = idx_r.find_matches(&[cc, cd], false);
            }
        });

        let (idx_u, bar_u) = (Arc::clone(&index), Arc::clone(&barrier));
        let tu = thread::spawn(move || {
            bar_u.wait();
            for _ in 0..4 {
                idx_u
                    .apply_stored(u, &[blk(201, ca), blk(202, cb)], None, &mut mu)
                    .expect("U replay");
            }
        });

        barrier.wait();
        let res = index.apply_stored(w, &[blk(1, ca), blk(2, cb), blk(3, cc)], None, &mut mw);
        tv.join().expect("tv");
        tr.join().expect("tr");
        tu.join().expect("tu");

        assert!(res.is_ok(), "trial={trial} res={res:?}");
        assert_eq!(index.worker_block_count(w), 4, "trial={trial}");
        assert!(
            index
                .debug_blocks()
                .iter()
                .any(|&(wk, _, c, _)| wk == w && c == cd),
            "trial={trial} lost D"
        );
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
    // Every offset `< len` returns `Hop::Here(r1_gen)`; offset `== len` follows the forward record.
    for offset in 0..prefix_len as u32 {
        assert!(
            matches!(index.hop(BlockRef { run: r1, offset }, None), Hop::Here(g) if g == r1_gen),
            "offset={offset}"
        );
    }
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

    // Moving all `n` prefix keys onto a fresh chain matches `ReferenceIndexer`.
    let moved: Vec<StoredBlock> = (0..n)
        .map(|i| blk(chain[i].seq_hash.0, content(705, i)))
        .collect();
    index.apply_stored(w, &moved, None, &mut map).expect("move");
    reference.apply_stored(w, &moved, None).expect("ref move");
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn deferral_along_a_forwarding_chain_retains_linear_memory() {
    let n = 256usize;
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<StoredBlock> = (0..2 * n)
        .map(|i| blk(1_000 + i as u64, content(706, i)))
        .collect();
    index.apply_stored(w, &chain, None, &mut mw).expect("w");
    // `v` cuts the chain into `n` runs of two, each reached from the one before it.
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
    leave_slots(&index, 0);

    let head = mw.get(chain[0].seq_hash).expect("head").run;
    let generation = index.slab.run(head).generation();
    let mut offsets: Vec<u32> = (0..2 * n as u32).step_by(2).collect();
    let (mut work, mut freed) = (RemovalWork::default(), FreedRuns::Empty);
    assert!(!index.remove_from_run(
        w,
        head,
        Some(generation),
        &mut offsets,
        &mut work,
        &mut freed
    ));
    assert!(!index.drain_forwarded(w, &mut work, &mut freed));
    assert!(work.holes == Holes::Defer);
    assert_eq!(work.deferred.len(), n);
    assert!(work.deferred.iter().all(|removal| removal.offsets == [0]));
    let retained: usize = work
        .deferred
        .iter()
        .map(|removal| removal.offsets.capacity())
        .sum();
    assert_eq!(retained, n);
}

#[test]
fn deferral_after_an_applied_higher_range_does_not_reapply_it() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let mut reference = ReferenceIndexer::new();
    let leaf = [blk(2, content(707, 0))];
    let chain: Vec<StoredBlock> = (0..5)
        .map(|i| blk(30 + i as u64, content(707, 1 + i)))
        .collect();
    for blocks in [&leaf[..], &chain] {
        index.apply_stored(w, blocks, None, &mut map).expect("w");
        reference.apply_stored(w, blocks, None).expect("ref");
    }
    // The split after offset 3 takes the one slot; the split after offset 1 waits for the leaf.
    leave_slots(&index, 1);
    let removed = [2, 31, 33].map(SequenceHash);
    index.apply_removed(w, &removed, &mut map);
    reference.apply_removed(w, &removed);
    assert_eq!(index.worker_block_count(w), 3);
    assert_eq!(index.debug_blocks(), reference.blocks());
}

#[test]
fn deferral_after_an_applied_higher_range_keeps_only_the_offsets_below_it() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let chain: Vec<StoredBlock> = (0..6).map(|i| blk(1 + i as u64, content(717, i))).collect();
    index.apply_stored(w, &chain, None, &mut map).expect("w");
    let run = map.get(chain[0].seq_hash).expect("run").run;
    let generation = Some(index.slab.run(run).generation());
    // Offset 4 takes the one slot; the split after offset 2 is refused.
    leave_slots(&index, 1);
    let (mut work, mut freed) = (RemovalWork::default(), FreedRuns::Empty);
    let mut offsets = vec![1, 2, 4];
    assert!(!index.remove_from_run(w, run, generation, &mut offsets, &mut work, &mut freed));
    assert_eq!(index.worker_block_count(w), 5);
    assert_eq!(work.deferred.len(), 1);
    assert_eq!(work.deferred[0].offsets, [1, 2]);
}

/// `w` holds `[A, B, C, D]` and a one-block leaf. It maps one of B and C straight to `[B, C, D]`,
/// and the other still forwards there through `[A]`.
fn split_chain_and_leaf(
    index: &ChainIndex,
    leaf_first: bool,
    maps_c: bool,
    [ca, cb, cc, cd, leaf]: [ContentHash; 5],
) -> (u32, ChainBlockMap) {
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain = [blk(1, ca), blk(2, cb), blk(3, cc), blk(4, cd)];
    let leaf = [blk(90, leaf)];
    let order = if leaf_first {
        [&leaf[..], &chain]
    } else {
        [&chain[..], &leaf]
    };
    for blocks in order {
        index.apply_stored(w, blocks, None, &mut mw).expect("w");
    }
    let v_chain = [blk(11, ca), blk(12, cb), blk(13, cc), blk(14, cd)];
    index.apply_stored(v, &v_chain, None, &mut mv).expect("v");
    index.apply_removed(v, &[SequenceHash(11)], &mut mv);
    let (replayed, parent) = if maps_c {
        (blk(4, cd), SequenceHash(3))
    } else {
        (blk(2, cb), SequenceHash(1))
    };
    index
        .apply_stored(w, &[replayed], Some(parent), &mut mw)
        .expect("replay");
    (w, mw)
}

#[test]
fn deferred_removals_of_one_range_share_one_slot() {
    let contents = [0, 1, 2, 3, 4].map(|i| content(708, i));
    // The leaf is reclaimed after both removals are deferred, or between them; either block of the
    // range is deferred first.
    for (leaf_first, maps_c) in [(true, true), (true, false), (false, true), (false, false)] {
        let index = ChainIndex::with_max_workers(8);
        let (w, mut map) = split_chain_and_leaf(&index, leaf_first, maps_c, contents);
        leave_slots(&index, 0);
        index.apply_removed(w, &[3, 2, 90].map(SequenceHash), &mut map);
        let case = format!("leaf_first={leaf_first} maps_c={maps_c}");
        assert_eq!(index.worker_block_count(w), 2, "{case}");
        assert!(holds(&index, w, contents[0]) && holds(&index, w, contents[3]));

        // The same range takes no more than the last free slot where the batch reclaims none.
        let index = ChainIndex::with_max_workers(8);
        let (w, mut map) = split_chain_and_leaf(&index, leaf_first, maps_c, contents);
        leave_slots(&index, 1);
        index.apply_removed(w, &[3, 2].map(SequenceHash), &mut map);
        assert_eq!(index.worker_block_count(w), 3, "{case}");
    }
}

#[test]
fn a_batch_merges_its_ranges_before_any_split_only_in_the_last_chunk_of_runs() {
    let contents = [0, 1, 2, 3, 4].map(|i| content(716, i));
    let chunk = RUN_CHUNK as u32;
    for (slots, splits) in [(chunk + 1, 2), (chunk, 1)] {
        let index = ChainIndex::with_max_workers(8);
        let (w, mut map) = split_chain_and_leaf(&index, true, false, contents);
        leave_slots(&index, slots);
        let before = index.splits_hole.load(Ordering::Relaxed);
        index.apply_removed(w, &[3, 2].map(SequenceHash), &mut map);
        assert_eq!(index.worker_block_count(w), 3);
        assert_eq!(index.splits_hole.load(Ordering::Relaxed) - before, splits);
    }
}

#[test]
fn deferred_removals_reclaim_a_run_they_vacate_together_before_any_split() {
    let [ca, cb, cc, cx, cy] = [0, 1, 2, 3, 4].map(|i| content(709, i));
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let v = index.intern_worker("v").expect("v");
    let (mut mw, mut mv) = (ChainBlockMap::default(), ChainBlockMap::default());
    index
        .apply_stored(w, &[blk(1, ca), blk(2, cb), blk(3, cc)], None, &mut mw)
        .expect("ABC");
    index
        .apply_stored(v, &[blk(11, ca)], None, &mut mv)
        .expect("v A");
    index
        .apply_stored(v, &[blk(12, cb)], Some(SequenceHash(11)), &mut mv)
        .expect("v B");
    index.apply_removed(v, &[SequenceHash(11)], &mut mv);
    index.apply_removed(v, &[SequenceHash(12)], &mut mv);
    // B maps straight to `[B, C]`, C forwards there: B is deferred before C leaves it alone.
    index
        .apply_stored(w, &[blk(2, cb)], Some(SequenceHash(1)), &mut mw)
        .expect("replay B under A");
    index
        .apply_stored(w, &[blk(20, cx), blk(21, cy)], None, &mut mw)
        .expect("XY");
    leave_slots(&index, 0);
    index.apply_removed(w, &[2, 3, 20].map(SequenceHash), &mut mw);
    assert_eq!(index.worker_block_count(w), 2);
    assert!(holds(&index, w, ca) && holds(&index, w, cy));
}

#[test]
fn drain_deferred_keeps_forwarded_removals_already_pending() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let one = [blk(1, content(718, 0)), blk(2, content(718, 1))];
    let two = [blk(3, content(719, 0)), blk(4, content(719, 1))];
    for run in [&one, &two] {
        index.apply_stored(w, run, None, &mut map).expect("w");
    }
    let removal = |block: &StoredBlock| {
        let at = map.get(block.seq_hash).expect("mapped");
        Removal {
            run: at.run,
            generation: Some(index.slab.run(at.run).generation()),
            offsets: vec![at.offset],
        }
    };
    let mut work = RemovalWork {
        forwarded: vec![removal(&one[1])],
        deferred: vec![removal(&two[1])],
        ..RemovalWork::default()
    };
    assert!(!index.drain_deferred(w, &mut work, &mut FreedRuns::Empty));
    assert_eq!(index.worker_block_count(w), 2);
    assert!(holds(&index, w, one[0].content_hash) && holds(&index, w, two[0].content_hash));
}

#[test]
fn prefix_holder_splits_leave_the_reclaimed_slots_to_deferred_removals() {
    let part = |stream: u64, i: usize| blk(10 * stream + i as u64, content(stream, i));
    let index = ChainIndex::with_max_workers(32);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    // `low`, two leaves, `middle` and `high`: a batch visits them from the last to the first.
    let low = [part(711, 0), part(711, 1)];
    let leaves = [[part(712, 0)], [part(713, 0)]];
    let middle = [part(714, 0), part(714, 1)];
    let high = [part(715, 0), part(715, 1), part(715, 2)];
    for run in [&low[..], &leaves[0], &leaves[1], &middle, &high] {
        index.apply_stored(w, run, None, &mut map).expect("w");
    }
    for holder in 0..PARTIAL_CAP {
        let holder = index.intern_worker(&format!("h{holder}")).expect("h");
        let mut held = ChainBlockMap::default();
        for run in [&low[..1], &high[..1]] {
            index.apply_stored(holder, run, None, &mut held).expect("h");
        }
    }
    // Every block of `low` stays held, so cutting it takes a slot.
    let whole = index.intern_worker("whole").expect("whole");
    index
        .apply_stored(whole, &low, None, &mut ChainBlockMap::default())
        .expect("whole");
    leave_slots(&index, 0);
    // `w` becomes one prefix holder too many of `low` while the holes in `high` and `middle` wait,
    // and of `high` before the hole in `middle` is cut.
    let removed = [&low[1], &leaves[0][0], &leaves[1][0], &middle[0], &high[1]];
    index.apply_removed(w, &removed.map(|block| block.seq_hash), &mut map);
    assert_eq!(index.worker_block_count(w), 4);
    for kept in [&low[0], &middle[1], &high[0], &high[2]] {
        assert!(holds(&index, w, kept.content_hash));
    }
}

#[test]
fn four_thread_deferred_removals_of_one_range_share_one_slot() {
    let contents = [0, 1, 2, 3, 4].map(|i| content(710, i));
    let [ca, cb, cc, cd, leaf] = contents;
    let (ce, cf) = (content(710, 5), content(710, 6));
    for trial in 0..300usize {
        let index = ChainIndex::with_max_workers(8);
        let (w, mut mw) = split_chain_and_leaf(&index, trial % 2 == 0, trial % 4 < 2, contents);
        let u = index.intern_worker("u").expect("u");
        let x = index.intern_worker("x").expect("x");
        let (mut mu, mut mx) = (ChainBlockMap::default(), ChainBlockMap::default());
        let u_chain = [blk(21, ca), blk(22, cb), blk(23, cc)];
        let x_chain = [blk(31, ce), blk(32, cf)];
        index.apply_stored(u, &u_chain, None, &mut mu).expect("u");
        index.apply_stored(x, &x_chain, None, &mut mx).expect("x");
        // In every third trial `x` races `w` for a slot; in the others only the leaf's is left.
        let races = trial % 3 == 0;
        leave_slots(&index, u32::from(races));

        let barrier = Barrier::new(4);
        thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..(trial % 32) * 8 {
                    std::hint::spin_loop();
                }
                if races {
                    index.apply_removed(x, &[SequenceHash(31)], &mut mx);
                } else {
                    index.apply_stored(x, &x_chain, None, &mut mx).expect("x");
                }
            });
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..8 {
                    let _ = index.find_matches(&[ca, cb, cc, cd], false);
                    let _ = index.find_matches(&[leaf], false);
                }
            });
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..4 {
                    index.apply_stored(u, &u_chain, None, &mut mu).expect("u");
                }
            });
            barrier.wait();
            index.apply_removed(w, &[3, 2, 90].map(SequenceHash), &mut mw);
        });
        assert_eq!(index.worker_block_count(w), 2, "trial={trial}");
        assert!(
            holds(&index, w, ca) && holds(&index, w, cd),
            "trial={trial}"
        );
    }
}
