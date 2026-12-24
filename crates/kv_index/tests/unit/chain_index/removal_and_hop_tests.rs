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
    assert_eq!(index.stats().runs_free, 0);
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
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
    no_leaf
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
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
    assert_eq!(fwd.stats().runs_free, 0);
    fwd.slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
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
        assert_eq!(index.stats().runs_free, 0);
        index
            .slab
            .next
            .store((RUN_DIR * RUN_CHUNK) as u32 - 1, Ordering::Relaxed);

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
